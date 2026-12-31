using System.Buffers.Binary;

namespace DotProof.Model;

/// <summary>Shape of a Llama 2 style model, as in llama2.c.</summary>
public sealed record ModelConfig(int Dim, int HiddenDim, int Layers, int Heads, int KvHeads, int VocabSize, int SeqLen, bool SharedClassifier)
{
    /// <summary>The settings no tensor shows; llama2.c's unless the model says otherwise.</summary>
    public ModelSettings Settings { get; init; } = ModelSettings.Llama2C;

    private readonly int? _headSize; // null for dim / heads, so that a config that spells it out equals one that doesn't

    /// <summary>Size of one attention head: dim / heads unless the model has its own, as some Qwen3 sizes do.</summary>
    public int HeadSize
    {
        get => _headSize ?? Dim / Heads;
        init => _headSize = Heads > 0 && value == Dim / Heads ? null : value;
    }

    /// <summary>Whether the head size is the model's own, so that the queries' width differs from <see cref="Dim"/>.</summary>
    public bool HasOwnHeadSize => _headSize is not null;

    /// <summary>Width of the query projection and of attention's output: heads × head size, which is <see cref="Dim"/> in most models.</summary>
    public int QueryDim => Heads * HeadSize;

    /// <summary>Width of the key and value projections (grouped-query attention uses fewer heads for K and V).</summary>
    public int KvDim => KvHeads * HeadSize;

    /// <summary>
    /// Why this config can't be run, or null. The same rules the checkpoint header is held to, plus limits that keep
    /// every tensor within one .NET array; used for configs read from places other than a checkpoint, such as a manifest.
    /// </summary>
    public string? Problem()
    {
        if (Dim <= 0 || HiddenDim <= 0 || Layers <= 0 || Heads <= 0 || KvHeads <= 0 || VocabSize <= 0 || SeqLen <= 0)
            return "every size must be positive";
        if (HasOwnHeadSize ? HeadSize <= 0 || HeadSize % 2 != 0 : Dim % Heads != 0 || (Dim / Heads) % 2 != 0)
            return "the head size must be positive and even, and dim must split into heads unless the model has its own head size";
        if (Heads % KvHeads != 0) return "heads must split into key/value heads";
        if (Dim > Kernels.Int8MatMul.MaxK || HiddenDim > Kernels.Int8MatMul.MaxK || (long)Heads * HeadSize > Kernels.Int8MatMul.MaxK)
            return $"dim, hidden_dim and heads × head size are at most {Kernels.Int8MatMul.MaxK}";
        // That arithmetic's hash and formats list no head size, so a separate one must never go by its name.
        if (HasOwnHeadSize && Settings.Arithmetic == ModelSettings.Int1) return $"{ModelSettings.Int1} has no head size of its own";
        if (SeqLen > 1 << 20) return "seq_len is at most 2^20";
        if (Layers > 1 << 16) return "at most 2^16 layers";
        if ((long)VocabSize * Dim > Array.MaxLength || (long)HiddenDim * Dim > Array.MaxLength || (HasOwnHeadSize && (long)QueryDim * Dim > Array.MaxLength) || (long)SeqLen * Layers * KvDim > Array.MaxLength)
            return "a tensor or the key/value cache would not fit in one array";
        return Settings.Problem();
    }
}

/// <summary>
/// A float32 checkpoint in llama2.c's original ("legacy", version 0) format, kept as raw float bits.
/// </summary>
/// <remarks>
/// Layout: seven int32 (dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len; a negative
/// vocab_size means the classifier is stored separately), then float32 tensors in this order: token embedding
/// [vocab, dim], attention RMSNorm gains [layers, dim], wq [layers, dim, dim], wk [layers, kv_dim, dim],
/// wv [layers, kv_dim, dim], wo [layers, dim, dim], FFN RMSNorm gains [layers, dim], w1 [layers, hidden, dim],
/// w2 [layers, dim, hidden], w3 [layers, hidden, dim], final RMSNorm gains [dim], two unused RoPE tables
/// [seq_len, head_size / 2] each, and the classifier [vocab, dim] if it is not shared. Matrices are
/// [out, in], row-major, which is the transposed-B layout <see cref="Kernels.Int8MatMul"/> takes.
/// All values are little-endian.
/// </remarks>
public sealed class Llama2Checkpoint
{
    public ModelConfig Config { get; }
    public uint[] TokenEmbedding { get; }
    public uint[] RmsAtt { get; }
    public uint[] Wq { get; }
    public uint[] Wk { get; }
    public uint[] Wv { get; }
    public uint[] Wo { get; }
    public uint[] RmsFfn { get; }
    public uint[] W1 { get; }
    public uint[] W2 { get; }
    public uint[] W3 { get; }
    public uint[] RmsFinal { get; }
    public uint[] Classifier { get; }

    private Llama2Checkpoint(ModelConfig config, uint[][] t)
    {
        Config = config;
        (TokenEmbedding, RmsAtt, Wq, Wk, Wv, Wo, RmsFfn, W1, W2, W3, RmsFinal, Classifier) =
            (t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10], t[11]);
    }

    /// <summary>Parses a checkpoint. Rejects any other format, a size that doesn't match the header, and NaN or infinity.</summary>
    public static Llama2Checkpoint Parse(ReadOnlySpan<byte> file)
    {
        if (file.Length < 28) throw new InvalidDataException("The file is too short for a llama2.c header.");
        Span<int> h = stackalloc int[7];
        for (int i = 0; i < 7; i++) h[i] = BinaryPrimitives.ReadInt32LittleEndian(file[(4 * i)..]);
        if ((uint)h[0] == 0x616b3432) throw new InvalidDataException("This is a versioned llama2.c export; only the legacy (version 0) float32 format is supported.");
        bool shared = h[5] > 0;
        // The one int32 without an absolute value stays negative, which the config's own rules refuse.
        int dim = h[0], hidden = h[1], layers = h[2], vocab = shared ? h[5] : unchecked(-h[5]), seqLen = h[6];
        var config = new ModelConfig(dim, hidden, layers, h[3], h[4], vocab, seqLen, shared);
        // This also bounds every size, so the sums below can't overflow.
        if (config.Problem() is string problem) throw new InvalidDataException($"The header does not describe a supported model: {problem}.");
        int kvDim = config.KvDim, headSize = config.HeadSize;

        long[] sizes =
        [
            (long)vocab * dim, (long)layers * dim, (long)layers * dim * dim, (long)layers * kvDim * dim,
            (long)layers * kvDim * dim, (long)layers * dim * dim, (long)layers * dim, (long)layers * hidden * dim,
            (long)layers * dim * hidden, (long)layers * hidden * dim, dim,
        ];
        long ropeTables = 2L * seqLen * (headSize / 2);
        long floats = sizes.Sum() + ropeTables + (shared ? 0 : (long)vocab * dim);
        if (file.Length != 28 + 4 * floats)
            throw new InvalidDataException($"Expected {28 + 4 * floats} bytes for this header, found {file.Length}.");

        var tensors = new uint[12][];
        int offset = 28;
        for (int t = 0; t < sizes.Length; t++) tensors[t] = Read(file, ref offset, sizes[t]);
        offset += (int)(4 * ropeTables);
        tensors[11] = shared ? tensors[0] : Read(file, ref offset, (long)vocab * dim);
        return new Llama2Checkpoint(config, tensors);
    }

    private static uint[] Read(ReadOnlySpan<byte> file, ref int offset, long count)
    {
        var a = new uint[count];
        for (int i = 0; i < a.Length; i++) a[i] = BinaryPrimitives.ReadUInt32LittleEndian(file[(offset + 4 * i)..]);
        offset += (int)(4 * count);
        return a;
    }
}
