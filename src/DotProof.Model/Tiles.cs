using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace DotProof.Model;

/// <summary>What a stored tensor holds.</summary>
public enum TensorKind : byte
{
    /// <summary>An int8 matrix [rows, cols] with one int64 scale per row.</summary>
    Matrix = 1,

    /// <summary>RMSNorm gains: <c>rows</c> int32 values in Q16.16 (<c>cols</c> is 1).</summary>
    Gains = 2,
}

/// <summary>What part of a tensor a tile holds.</summary>
public enum TileContent : byte
{
    /// <summary>Whole rows of a matrix's int8 values.</summary>
    Values,

    /// <summary>A run of a matrix's row scales, int64 little-endian.</summary>
    Scales,

    /// <summary>A run of gains, int32 little-endian.</summary>
    Gains,
}

/// <summary>One tile's place in its tensor: <paramref name="Count"/> rows (or values) from <paramref name="Start"/>, <paramref name="Bytes"/> bytes long.</summary>
public readonly record struct TileSpan(TileContent Content, int Start, int Count, int Bytes);

/// <summary>One tensor in a manifest: its name and shape, and the SHA-256 of each of its tiles in order.</summary>
public sealed record TensorTiles(string Name, TensorKind Kind, int Rows, int Cols, IReadOnlyList<byte[]> Tiles);

/// <summary>
/// How a model's integers are cut into tiles. Everything here follows from the model's config and the tile size, so
/// a verifier recomputes the layout instead of trusting one.
/// </summary>
/// <remarks>
/// <para>
/// Tensors come in the order <see cref="QuantizedModel.Sha256"/> hashes them: the embedding; for each layer its
/// attention gains, wq, wk, wv, wo, the query and key gains if it has them, FFN gains, w1, w2 and w3; the final gains; the classifier (listed even when it is
/// the embedding, with the same tiles). A matrix is cut into tiles of whole rows of int8 values (as many rows as fit
/// in the tile size, at least one), followed by tiles of its int64 row scales; gains are cut into runs of int32 values.
/// </para>
/// <para>
/// A tile's payload is exactly those bytes, little-endian, and its id is the SHA-256 of the payload. So the config
/// (as <see cref="QuantizedModel.Sha256"/> starts with it) followed by every tile's payload in order is the byte string <see cref="QuantizedModel.Sha256"/>
/// hashes: reading every tile once proves the integer model's hash.
/// </para>
/// </remarks>
public static class TileLayout
{
    /// <summary>The tile size used unless another is asked for.</summary>
    public const int DefaultTileBytes = 1 << 18;

    public const int MinTileBytes = 64;
    public const int MaxTileBytes = 1 << 26;

    /// <summary>Every tensor's name, kind and shape, in order.</summary>
    public static IReadOnlyList<(string Name, TensorKind Kind, int Rows, int Cols)> Tensors(ModelConfig c)
    {
        int dim = c.Dim, kv = c.KvDim, hid = c.HiddenDim, qd = c.QueryDim;
        var list = new List<(string, TensorKind, int, int)> { ("embedding", TensorKind.Matrix, c.VocabSize, dim) };
        for (int l = 0; l < c.Layers; l++)
        {
            string p = $"layers.{l}.";
            list.Add((p + "attention_norm", TensorKind.Gains, dim, 1));
            list.Add((p + "wq", TensorKind.Matrix, qd, dim));
            list.Add((p + "wk", TensorKind.Matrix, kv, dim));
            list.Add((p + "wv", TensorKind.Matrix, kv, dim));
            list.Add((p + "wo", TensorKind.Matrix, dim, qd));
            if (c.Settings.QkNorm)
            {
                list.Add((p + "q_norm", TensorKind.Gains, c.HeadSize, 1));
                list.Add((p + "k_norm", TensorKind.Gains, c.HeadSize, 1));
            }
            list.Add((p + "ffn_norm", TensorKind.Gains, dim, 1));
            list.Add((p + "w1", TensorKind.Matrix, hid, dim));
            list.Add((p + "w2", TensorKind.Matrix, dim, hid));
            list.Add((p + "w3", TensorKind.Matrix, hid, dim));
        }
        list.Add(("final_norm", TensorKind.Gains, dim, 1));
        list.Add(("classifier", TensorKind.Matrix, c.VocabSize, dim));
        return list;
    }

    /// <summary>Index of layer <paramref name="layer"/>'s first tensor in <see cref="Tensors"/>.</summary>
    public static int FirstTensorOfLayer(ModelConfig c, int layer) => 1 + TensorsPerLayer(c) * layer;

    /// <summary>Tensors in each layer: 9, or 11 with query and key norms.</summary>
    public static int TensorsPerLayer(ModelConfig c) => c.Settings.QkNorm ? 11 : 9;

    /// <summary>Why a manifest can't have this tile size, or null.</summary>
    internal static string? TileBytesProblem(int tileBytes) =>
        tileBytes is < MinTileBytes or > MaxTileBytes ? $"tile_bytes must be {MinTileBytes} to {MaxTileBytes}" : null;

    /// <summary>
    /// How many tiles <see cref="Spans"/> gives and the largest one's bytes, without listing them: a manifest that isn't
    /// trusted yet can claim a model of any size.
    /// </summary>
    internal static (long Tiles, int Largest) Count(TensorKind kind, int rows, int cols, int tileBytes)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(tileBytes, MinTileBytes);
        static long Parts(int count, int perTile) => ((long)count + perTile - 1) / perTile;
        if (kind != TensorKind.Matrix) return (Parts(rows, tileBytes / 4), 4 * Math.Min(rows, tileBytes / 4));
        int rowsPerTile = Math.Max(1, tileBytes / cols), scalesPerTile = tileBytes / 8;
        return (Parts(rows, rowsPerTile) + Parts(rows, scalesPerTile), Math.Max(cols * Math.Min(rows, rowsPerTile), 8 * Math.Min(rows, scalesPerTile)));
    }

    /// <summary>The tiles of one tensor, in order.</summary>
    public static TileSpan[] Spans(TensorKind kind, int rows, int cols, int tileBytes)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(tileBytes, MinTileBytes); // too small a tile would hold nothing, and the loops wouldn't end
        var spans = new List<TileSpan>();
        if (kind == TensorKind.Matrix)
        {
            int perTile = Math.Max(1, tileBytes / cols);
            for (int r = 0; r < rows; r += perTile)
            {
                int n = Math.Min(perTile, rows - r);
                spans.Add(new TileSpan(TileContent.Values, r, n, n * cols));
            }
            int scalesPerTile = tileBytes / 8;
            for (int r = 0; r < rows; r += scalesPerTile)
            {
                int n = Math.Min(scalesPerTile, rows - r);
                spans.Add(new TileSpan(TileContent.Scales, r, n, 8 * n));
            }
        }
        else
        {
            int perTile = tileBytes / 4;
            for (int i = 0; i < rows; i += perTile)
            {
                int n = Math.Min(perTile, rows - i);
                spans.Add(new TileSpan(TileContent.Gains, i, n, 4 * n));
            }
        }
        return [.. spans];
    }

    /// <summary>The largest tile in this layout: the size of the buffer a reader needs.</summary>
    public static int LargestTile(ModelConfig c, int tileBytes) =>
        Tensors(c).Max(t => Count(t.Kind, t.Rows, t.Cols, tileBytes).Largest);

    /// <summary>Bytes one tensor holds in memory (and in its tiles).</summary>
    public static long TensorBytes(TensorKind kind, int rows, int cols) =>
        kind == TensorKind.Matrix ? (long)rows * cols + 8L * rows : 4L * rows;

    /// <summary>Bytes one transformer layer holds in memory.</summary>
    public static long LayerBytes(ModelConfig c) =>
        Tensors(c).Skip(FirstTensorOfLayer(c, 0)).Take(TensorsPerLayer(c)).Sum(t => TensorBytes(t.Kind, t.Rows, t.Cols));

    /// <summary>The config's eight sizes as int32, in the order <see cref="QuantizedModel.Sha256"/> and manifests list them.</summary>
    public static int[] ConfigInts(ModelConfig c) =>
        [c.Dim, c.HiddenDim, c.Layers, c.Heads, c.KvHeads, c.VocabSize, c.SeqLen, c.SharedClassifier ? 1 : 0];

    /// <summary>A tile's payload, read from a matrix.</summary>
    internal static byte[] Payload(QuantMatrix m, TileSpan s)
    {
        if (s.Content == TileContent.Values)
            return MemoryMarshal.AsBytes(m.Values.AsSpan(s.Start * m.Cols, s.Count * m.Cols)).ToArray();
        var buf = new byte[s.Bytes];
        for (int i = 0; i < s.Count; i++) BinaryPrimitives.WriteInt64LittleEndian(buf.AsSpan(8 * i), m.Scales[s.Start + i]);
        return buf;
    }

    /// <summary>A tile's payload, read from gains.</summary>
    internal static byte[] Payload(int[] gains, TileSpan s)
    {
        var buf = new byte[s.Bytes];
        for (int i = 0; i < s.Count; i++) BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(4 * i), gains[s.Start + i]);
        return buf;
    }

    /// <summary>Writes a tile's payload into a matrix.</summary>
    internal static void Decode(ReadOnlySpan<byte> payload, TileSpan s, QuantMatrix m)
    {
        if (s.Content == TileContent.Values)
        {
            payload.CopyTo(MemoryMarshal.AsBytes(m.Values.AsSpan(s.Start * m.Cols, s.Count * m.Cols)));
            return;
        }
        for (int i = 0; i < s.Count; i++) m.Scales[s.Start + i] = BinaryPrimitives.ReadInt64LittleEndian(payload[(8 * i)..]);
    }

    /// <summary>Writes a tile's payload into gains.</summary>
    internal static void Decode(ReadOnlySpan<byte> payload, TileSpan s, int[] gains)
    {
        for (int i = 0; i < s.Count; i++) gains[s.Start + i] = BinaryPrimitives.ReadInt32LittleEndian(payload[(4 * i)..]);
    }
}

/// <summary>
/// What a signed manifest says about a model: where it came from, its config, its integer hash, and the id of every
/// tile in <see cref="TileLayout"/> order. DotProof.Receipts hashes, signs and verifies it.
/// </summary>
/// <param name="Arithmetic">The integer arithmetic the tiles are for, as a receipt names it.</param>
/// <param name="ModelSha256">SHA-256 of the checkpoint file the model was quantized from, or <see cref="ShardedSafetensors.Sha256"/> for several.</param>
/// <param name="TokenizerSha256">SHA-256 of the tokenizer file.</param>
/// <param name="QuantizedSha256">SHA-256 of the integer model (<see cref="QuantizedModel.Sha256"/>); reading every tile recomputes it.</param>
/// <param name="TileBytes">The tile size the layout was cut with.</param>
public sealed record ModelManifest(string Arithmetic, byte[] ModelSha256, byte[] TokenizerSha256, byte[] QuantizedSha256,
    ModelConfig Config, int TileBytes, IReadOnlyList<TensorTiles> Tensors)
{
    /// <summary>
    /// The tokens this model ends its text with, for a run that isn't told otherwise. They don't change the arithmetic,
    /// so the integer model's hash leaves them out; a receipt records the ones its run used.
    /// </summary>
    public IReadOnlyList<int> StopTokens { get; init; } = Model.StopTokens.Llama2C;

    /// <summary>
    /// Why this manifest can't describe a runnable model, or null: the config must be valid, the tile size in range,
    /// and the tensors exactly <see cref="TileLayout.Tensors"/> with as many tiles as <see cref="TileLayout.Spans"/>
    /// gives; a shared classifier must list the embedding's tiles.
    /// </summary>
    public string? CheckLayout()
    {
        if (Config.Problem() is string configProblem) return $"config: {configProblem}";
        if (TileLayout.TileBytesProblem(TileBytes) is string tileProblem) return tileProblem;
        if (Model.StopTokens.Problem(StopTokens) is string stopProblem) return stopProblem;
        if (StopTokens.Any(t => t >= Config.VocabSize)) return $"a stop token is outside the vocabulary of {Config.VocabSize}";
        if (ModelSha256.Length != 32 || TokenizerSha256.Length != 32 || QuantizedSha256.Length != 32) return "a file hash is not 32 bytes";
        var expected = TileLayout.Tensors(Config);
        if (Tensors.Count != expected.Count) return $"{Tensors.Count} tensors; this config has {expected.Count}";
        for (int i = 0; i < expected.Count; i++)
        {
            (string name, TensorKind kind, int rows, int cols) = expected[i];
            TensorTiles t = Tensors[i];
            if (t.Name != name) return $"tensor {i} is {t.Name}; it must be {name}";
            if (t.Kind != kind || t.Rows != rows || t.Cols != cols) return $"{name} is {t.Kind} [{t.Rows}, {t.Cols}]; this config needs {kind} [{rows}, {cols}]";
            long count = TileLayout.Count(kind, rows, cols, TileBytes).Tiles;
            if (t.Tiles.Count != count) return $"{name} has {t.Tiles.Count} tiles; at {TileBytes} bytes a tile it needs {count}";
            if (t.Tiles.Any(id => id.Length != 32)) return $"{name} has a tile id that is not 32 bytes";
        }
        if (Config.SharedClassifier && !Tensors[^1].Tiles.Zip(Tensors[0].Tiles).All(p => p.First.AsSpan().SequenceEqual(p.Second)))
            return "the classifier is shared, but its tiles differ from the embedding's";
        return null;
    }

    /// <summary>Every tile, with its tensor, place and id, in order.</summary>
    public IEnumerable<(TensorTiles Tensor, TileSpan Span, byte[] Id)> AllTiles()
    {
        foreach (TensorTiles t in Tensors)
        {
            TileSpan[] spans = TileLayout.Spans(t.Kind, t.Rows, t.Cols, TileBytes);
            for (int i = 0; i < spans.Length; i++) yield return (t, spans[i], t.Tiles[i]);
        }
    }

    /// <summary>
    /// Reads every tile once through <paramref name="reader"/>, which checks each against its id, and returns the
    /// SHA-256 of the integer model they make (<see cref="QuantizedModel.Sha256"/>), computed from the tiles alone.
    /// Throws <see cref="TileException"/> for a missing or damaged tile. Needs only the reader's one tile buffer.
    /// </summary>
    public string HashTiles(TileReader reader)
    {
        ArgumentNullException.ThrowIfNull(reader);
        using var h = System.Security.Cryptography.IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        ModelSettings.AppendConfig(h, Config);
        foreach ((TensorTiles t, TileSpan s, byte[] id) in AllTiles()) h.AppendData(reader.Read(id, s.Bytes, t.Name));
        return Convert.ToHexStringLower(h.GetHashAndReset());
    }

    /// <summary>A reader with a buffer big enough for this manifest's largest tile.</summary>
    public TileReader Reader(ITileStore store) => new(store, TileLayout.LargestTile(Config, TileBytes));

    /// <summary>
    /// Cuts <paramref name="model"/> into tiles, writes each to <paramref name="store"/> and returns the manifest.
    /// The same model and tile size give the same tiles and manifest on every machine.
    /// </summary>
    /// <param name="stopTokens">
    /// The tokens the model ends its text with; null means BOS, as in llama2.c, and is refused for a model with other settings.
    /// </param>
    public static ModelManifest Build(QuantizedModel model, byte[] modelSha256, byte[] tokenizerSha256, ITileStore store,
        int tileBytes = TileLayout.DefaultTileBytes, IEnumerable<int>? stopTokens = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(store);
        ArgumentOutOfRangeException.ThrowIfLessThan(tileBytes, TileLayout.MinTileBytes);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(tileBytes, TileLayout.MaxTileBytes);
        ModelConfig c = model.Config;
        int[] stops = Model.StopTokens.Normalize(stopTokens ?? Generator.StopsFor(c, stopAtBos: true));
        var tensors = new List<TensorTiles>();
        foreach ((string name, TensorKind kind, int rows, int cols) in TileLayout.Tensors(c))
        {
            var ids = new List<byte[]>();
            foreach (TileSpan s in TileLayout.Spans(kind, rows, cols, tileBytes))
            {
                byte[] payload = kind == TensorKind.Matrix ? TileLayout.Payload(MatrixOf(model, name), s) : TileLayout.Payload(GainsOf(model, name), s);
                byte[] id = SHA256.HashData(payload);
                store.Write(id, payload);
                ids.Add(id);
            }
            tensors.Add(new TensorTiles(name, kind, rows, cols, ids));
        }
        return new ModelManifest(c.Settings.Arithmetic, [.. modelSha256], [.. tokenizerSha256], Convert.FromHexString(model.Sha256()), c, tileBytes, tensors)
        {
            StopTokens = stops,
        };
    }

    private static QuantMatrix MatrixOf(QuantizedModel m, string name) => name switch
    {
        "embedding" => m.Embedding,
        "classifier" => m.Classifier,
        _ => LayerPart(m, name) switch
        {
            (QuantLayer l, "wq") => l.Wq,
            (QuantLayer l, "wk") => l.Wk,
            (QuantLayer l, "wv") => l.Wv,
            (QuantLayer l, "wo") => l.Wo,
            (QuantLayer l, "w1") => l.W1,
            (QuantLayer l, "w2") => l.W2,
            (QuantLayer l, "w3") => l.W3,
            _ => throw new ArgumentException($"No matrix {name}."),
        },
    };

    private static int[] GainsOf(QuantizedModel m, string name) => name == "final_norm" ? m.FinalNorm : LayerPart(m, name) switch
    {
        (QuantLayer l, "attention_norm") => l.AttNorm,
        (QuantLayer l, "ffn_norm") => l.FfnNorm,
        (QuantLayer { QNorm: int[] g }, "q_norm") => g,
        (QuantLayer { KNorm: int[] g }, "k_norm") => g,
        _ => throw new ArgumentException($"No gains {name}."),
    };

    private static (QuantLayer, string) LayerPart(QuantizedModel m, string name)
    {
        string[] parts = name.Split('.');
        return (m.Layers[int.Parse(parts[1], System.Globalization.CultureInfo.InvariantCulture)], parts[2]);
    }
}
