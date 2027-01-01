using System.Buffers.Binary;
using System.Security.Cryptography;

namespace DotProof.Model;

/// <summary>An int8 weight matrix [rows, cols] with one scale per row (round(s × 2^48), s = max|row| / 127).</summary>
public sealed class QuantMatrix
{
    public int Rows { get; }
    public int Cols { get; }

    /// <summary>Row-major int8 values; this is the transposed-B operand of <see cref="Kernels.Int8MatMul"/>.</summary>
    public sbyte[] Values { get; }

    /// <summary>Per-row scale, raw / 2^<see cref="ExactQuant.ScaleBits"/>.</summary>
    public long[] Scales { get; }

    public QuantMatrix(int rows, int cols, sbyte[] values, long[] scales)
    {
        if (values.Length != (long)rows * cols || scales.Length != rows) throw new ArgumentException("Sizes do not match.");
        (Rows, Cols, Values, Scales) = (rows, cols, values, scales);
    }

    /// <summary>Quantizes one [rows, cols] slice of float32 bits.</summary>
    public static QuantMatrix FromFloatBits(ReadOnlySpan<uint> bits, int rows, int cols)
    {
        var values = new sbyte[rows * cols];
        var scales = new long[rows];
        for (int r = 0; r < rows; r++)
        {
            scales[r] = ExactQuant.QuantizeRow(bits.Slice(r * cols, cols), values.AsSpan(r * cols, cols));
        }
        return new QuantMatrix(rows, cols, values, scales);
    }

    /// <summary>Quantizes a two-dimensional BF16 or F32 tensor, reading as many rows at a time as fit in 1 MiB of float32 (at least one).</summary>
    public static QuantMatrix FromSafetensors(ISafetensors file, SafetensorsTensor tensor)
    {
        ArgumentNullException.ThrowIfNull(file);
        ArgumentNullException.ThrowIfNull(tensor);
        if (tensor.Shape.Count != 2 || tensor.Shape.Any(d => d is < 1 or > int.MaxValue) || tensor.Shape[0] * tensor.Shape[1] > Array.MaxLength)
            throw new InvalidDataException($"{tensor.Name} is not a matrix that fits in one array.");
        int rows = (int)tensor.Shape[0], cols = (int)tensor.Shape[1], batch = Math.Clamp((1 << 18) / cols, 1, rows);
        var values = new sbyte[rows * cols];
        var scales = new long[rows];
        var bits = new uint[batch * cols];
        return QuantizedModel.Named(tensor, () =>
        {
            for (int first = 0; first < rows; first += batch)
            {
                int n = Math.Min(batch, rows - first);
                file.ReadFloatBits(tensor, (long)first * cols, bits.AsSpan(0, n * cols));
                for (int r = first; r < first + n; r++)
                    scales[r] = ExactQuant.QuantizeRow(bits.AsSpan((r - first) * cols, cols), values.AsSpan(r * cols, cols));
            }
            return new QuantMatrix(rows, cols, values, scales);
        });
    }
}

/// <summary>One transformer block's weights.</summary>
public sealed record QuantLayer(int[] AttNorm, QuantMatrix Wq, QuantMatrix Wk, QuantMatrix Wv, QuantMatrix Wo,
    int[] FfnNorm, QuantMatrix W1, QuantMatrix W2, QuantMatrix W3)
{
    /// <summary>Gains of the norm each head's queries go through, one head long, or null in a model without <see cref="ModelSettings.QkNorm"/>.</summary>
    public int[]? QNorm { get; init; }

    /// <summary>The same for the keys.</summary>
    public int[]? KNorm { get; init; }
}

/// <summary>
/// A Llama 2 style model with int8 weight matrices and Q16.16 norm gains, built from a float32 checkpoint
/// with integer-only rounding (<see cref="ExactQuant"/>), so it is the same on every machine.
/// </summary>
public sealed class QuantizedModel : IModelWeights
{
    public ModelConfig Config { get; }

    /// <summary>Token embedding [vocab, dim]; looked up and scaled to Q16.16 for the input.</summary>
    public QuantMatrix Embedding { get; }
    public IReadOnlyList<QuantLayer> Layers { get; }
    public int[] FinalNorm { get; }

    /// <summary>Output projection [vocab, dim]; the same object as <see cref="Embedding"/> when the checkpoint shares them.</summary>
    public QuantMatrix Classifier { get; }

    /// <summary>Layer <paramref name="index"/>; all layers are in memory.</summary>
    public QuantLayer Layer(int index) => Layers[index];

    private QuantizedModel(ModelConfig config, QuantMatrix embedding, QuantLayer[] layers, int[] finalNorm, QuantMatrix classifier)
    {
        (Config, Embedding, Layers, FinalNorm, Classifier) = (config, embedding, layers, finalNorm, classifier);
    }

    /// <summary>
    /// The same integer weights run with <paramref name="bits"/>-bit activations (8 or 16). It is another model, with its own
    /// arithmetic name and hash; the two share their weights in memory.
    /// </summary>
    public QuantizedModel WithActivationBits(int bits)
    {
        if (bits == Config.Settings.ActivationBits) return this;
        ModelSettings settings = Config.Settings with { ActivationBits = bits };
        if (settings.Problem() is string problem) throw new ArgumentException($"Unsupported settings: {problem}.", nameof(bits));
        return new QuantizedModel(Config with { Settings = settings }, Embedding, [.. Layers], FinalNorm, Classifier);
    }

    /// <summary>Quantizes a float32 checkpoint.</summary>
    /// <param name="settings">The model's settings, which a llama2.c file doesn't record; null means llama2.c's own.</param>
    public static QuantizedModel FromCheckpoint(Llama2Checkpoint ck, ModelSettings? settings = null)
    {
        ModelConfig c = ck.Config with { Settings = settings ?? ck.Config.Settings };
        if (c.Settings.Problem() is string problem) throw new ArgumentException($"Unsupported settings: {problem}.", nameof(settings));
        if (c.Settings.QkNorm) throw new ArgumentException("A llama2.c checkpoint has no query and key norms.", nameof(settings));
        int dim = c.Dim, kv = c.KvDim, hid = c.HiddenDim;
        var layers = new QuantLayer[c.Layers];
        for (int l = 0; l < c.Layers; l++)
        {
            layers[l] = new QuantLayer(
                Gains(ck.RmsAtt.AsSpan(l * dim, dim)),
                QuantMatrix.FromFloatBits(ck.Wq.AsSpan(l * dim * dim, dim * dim), dim, dim),
                QuantMatrix.FromFloatBits(ck.Wk.AsSpan(l * kv * dim, kv * dim), kv, dim),
                QuantMatrix.FromFloatBits(ck.Wv.AsSpan(l * kv * dim, kv * dim), kv, dim),
                QuantMatrix.FromFloatBits(ck.Wo.AsSpan(l * dim * dim, dim * dim), dim, dim),
                Gains(ck.RmsFfn.AsSpan(l * dim, dim)),
                QuantMatrix.FromFloatBits(ck.W1.AsSpan(l * hid * dim, hid * dim), hid, dim),
                QuantMatrix.FromFloatBits(ck.W2.AsSpan(l * dim * hid, dim * hid), dim, hid),
                QuantMatrix.FromFloatBits(ck.W3.AsSpan(l * hid * dim, hid * dim), hid, dim));
        }
        QuantMatrix embedding = QuantMatrix.FromFloatBits(ck.TokenEmbedding, c.VocabSize, dim);
        QuantMatrix classifier = c.SharedClassifier ? embedding : QuantMatrix.FromFloatBits(ck.Classifier, c.VocabSize, dim);
        return new QuantizedModel(c, embedding, layers, Gains(ck.RmsFinal), classifier);
    }

    /// <summary>
    /// Quantizes a Hugging Face Llama from its safetensors file or files, reading a few rows at a time, so the float weights are
    /// never in memory together. The same weights and settings give the same integer model, and so the same hash, as
    /// <see cref="FromCheckpoint"/>.
    /// </summary>
    /// <param name="config">The shape and settings, from <see cref="HuggingFaceLlama.ParseConfig"/>.</param>
    public static QuantizedModel FromSafetensors(ISafetensors file, ModelConfig config)
    {
        ArgumentNullException.ThrowIfNull(file);
        ArgumentNullException.ThrowIfNull(config);
        if (config.Problem() is string configProblem) throw new ArgumentException($"Unsupported config: {configProblem}.", nameof(config));
        file = HuggingFaceLlama.WithModelPrefix(file);
        // Checked before any weight is read, so a wrong file fails at once.
        if (HuggingFaceLlama.Problem(file, config) is string problem) throw new InvalidDataException($"The file doesn't match the config: {problem}.");

        // The names come in the order the parts below are read.
        using IEnumerator<(string Name, long[] Shape)> names = HuggingFaceLlama.Tensors(config).GetEnumerator();
        SafetensorsTensor Next() => names.MoveNext() ? file.Tensors[names.Current.Name] : throw new InvalidOperationException("Ran out of tensors.");
        QuantMatrix Matrix() => QuantMatrix.FromSafetensors(file, Next());
        int[] Norm()
        {
            SafetensorsTensor t = Next();
            var bits = new uint[t.Shape[0]];
            file.ReadFloatBits(t, 0, bits);
            return Named(t, () => Gains(bits));
        }

        QuantMatrix embedding = Matrix();
        var layers = new QuantLayer[config.Layers];
        for (int l = 0; l < layers.Length; l++)
        {
            (int[] attNorm, QuantMatrix wq, QuantMatrix wk, QuantMatrix wv, QuantMatrix wo) = (Norm(), Matrix(), Matrix(), Matrix(), Matrix());
            (int[]? qNorm, int[]? kNorm) = config.Settings.QkNorm ? (Norm(), Norm()) : (null, null);
            layers[l] = new QuantLayer(attNorm, wq, wk, wv, wo, Norm(), Matrix(), Matrix(), Matrix()) { QNorm = qNorm, KNorm = kNorm };
        }
        int[] finalNorm = Norm();
        return new QuantizedModel(config, embedding, layers, finalNorm, config.SharedClassifier ? embedding : Matrix());
    }

    // Says which tensor a bad value was in.
    internal static T Named<T>(SafetensorsTensor tensor, Func<T> read)
    {
        try
        {
            return read();
        }
        catch (InvalidDataException e)
        {
            throw new InvalidDataException($"{tensor.Name}: {e.Message}", e);
        }
    }

    private static int[] Gains(ReadOnlySpan<uint> bits)
    {
        var g = new int[bits.Length];
        for (int i = 0; i < g.Length; i++) g[i] = ExactQuant.ToFixed(bits[i], Kernels.FixedPoint.FracBits);
        return g;
    }

    /// <summary>
    /// SHA-256 of every integer the model runs on, in a fixed order: the config
    /// (with the settings, unless they are llama2.c's; see <see cref="ModelSettings.Arithmetic"/>), then for the embedding,
    /// each layer (attention gains, wq, wk, wv, wo, the query and key gains if it has them, FFN gains, w1, w2, w3), the final gains and the classifier,
    /// each matrix as its int8 values followed by its int64 scales, all little-endian. Identical on every machine.
    /// </summary>
    public string Sha256()
    {
        using var h = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        ModelSettings.AppendConfig(h, Config);
        Append(h, Embedding);
        foreach (QuantLayer l in Layers)
        {
            AppendInts(h, l.AttNorm);
            Append(h, l.Wq); Append(h, l.Wk); Append(h, l.Wv); Append(h, l.Wo);
            if (l.QNorm is not null) AppendInts(h, l.QNorm);
            if (l.KNorm is not null) AppendInts(h, l.KNorm);
            AppendInts(h, l.FfnNorm);
            Append(h, l.W1); Append(h, l.W2); Append(h, l.W3);
        }
        AppendInts(h, FinalNorm);
        Append(h, Classifier);
        return Convert.ToHexStringLower(h.GetHashAndReset());
    }

    internal static void Append(IncrementalHash h, QuantMatrix m)
    {
        h.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(m.Values.AsSpan()));
        var buf = new byte[8 * m.Scales.Length];
        for (int i = 0; i < m.Scales.Length; i++) BinaryPrimitives.WriteInt64LittleEndian(buf.AsSpan(8 * i), m.Scales[i]);
        h.AppendData(buf);
    }

    internal static void AppendInts(IncrementalHash h, ReadOnlySpan<int> values)
    {
        var buf = new byte[4 * values.Length];
        for (int i = 0; i < values.Length; i++) BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(4 * i), values[i]);
        h.AppendData(buf);
    }
}
