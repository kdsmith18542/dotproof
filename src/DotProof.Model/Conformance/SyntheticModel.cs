using System.Buffers.Binary;
using System.Text;

namespace DotProof.Model.Conformance;

/// <summary>
/// A small random model and tokenizer in llama2.c's legacy format, so Gate 2's pipeline can be tested on every
/// machine without downloading anything. Values come from a seeded generator and IEEE conversions only, so the
/// files are the same bytes everywhere.
/// </summary>
public static class SyntheticModel
{
    public const int Dim = 64, Hidden = 172, Layers = 3, Heads = 8, KvHeads = 4, Vocab = 512, SeqLen = 96;

    public static byte[] ModelFile(ulong seed, bool sharedClassifier = true)
    {
        ulong s = seed;
        int hs = Dim / Heads, kvDim = KvHeads * hs;
        var floats = new List<float>();
        void Add(long count, double scale, double offset = 0)
        {
            for (long i = 0; i < count; i++) floats.Add((float)(offset + scale * (2.0 * Next(ref s) - 1.0)));
        }
        Add((long)Vocab * Dim, 1.7);                 // embedding
        Add(Layers * Dim, 0.3, 1.0);                 // attention norm gains
        Add(Layers * Dim * Dim, 0.33);               // wq
        Add(Layers * kvDim * Dim, 0.33);             // wk
        Add(Layers * kvDim * Dim, 0.22);             // wv
        Add(Layers * Dim * Dim, 0.22);               // wo
        Add(Layers * Dim, 0.3, 1.0);                 // ffn norm gains
        Add(Layers * Hidden * Dim, 0.22);            // w1
        Add(Layers * Dim * Hidden, 0.13);            // w2
        Add(Layers * Hidden * Dim, 0.22);            // w3
        Add(Dim, 0.3, 1.0);                          // final norm gain
        for (int i = 0; i < 2 * SeqLen * (hs / 2); i++) floats.Add(0);  // unused RoPE tables
        if (!sharedClassifier) Add((long)Vocab * Dim, 0.5);

        var bytes = new byte[28 + 4 * floats.Count];
        int[] header = [Dim, Hidden, Layers, Heads, KvHeads, sharedClassifier ? Vocab : -Vocab, SeqLen];
        for (int i = 0; i < 7; i++) BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(4 * i), header[i]);
        for (int i = 0; i < floats.Count; i++) BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(28 + 4 * i), floats[i]);
        return bytes;
    }

    /// <summary>
    /// 0..2 special, 3..258 the byte tokens, then the printable ASCII characters, a few merges (earlier scores
    /// higher), and filler tokens that can't be produced by encoding.
    /// </summary>
    public static readonly string[] Merges = [" a", " t", "he", " the", "on", "ce", " on", "up", " up", "On", "nce", "Once", "im", "ime", " time", " ti"];

    public static byte[] TokenizerFile()
    {
        var pieces = new List<(byte[] Piece, float Score)> { ("<unk>"u8.ToArray(), 0), ("\n<s>\n"u8.ToArray(), 0), ("\n</s>\n"u8.ToArray(), 0) };
        for (int b = 0; b < 256; b++) pieces.Add((Encoding.ASCII.GetBytes($"<0x{b:X2}>"), 0));
        for (int c = 32; c < 127; c++) pieces.Add(([(byte)c], 0));
        for (int i = 0; i < Merges.Length; i++) pieces.Add((Encoding.ASCII.GetBytes(Merges[i]), -i));
        for (int i = 0; pieces.Count < Vocab; i++) pieces.Add((Encoding.ASCII.GetBytes($"#{i}"), -1000));

        var ms = new MemoryStream();
        var w = new BinaryWriter(ms);
        w.Write(pieces.Max(p => p.Piece.Length));
        foreach ((byte[] piece, float score) in pieces)
        {
            w.Write(score);
            w.Write(piece.Length);
            w.Write(piece);
        }
        return ms.ToArray();
    }

    // xorshift64*, uniform in [0, 1) with 53 bits.
    internal static double Next(ref ulong s)
    {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return ((s * 0x2545F4914F6CDD1DUL) >> 11) * (1.0 / (1UL << 53));
    }
}

/// <summary>
/// A second synthetic model, with settings that all differ from llama2.c's (so it runs as "dotproof-int/2"), its own
/// output matrix, and stop tokens other than BOS. Its results are pinned and checked wherever the first one's are.
/// </summary>
public static class SyntheticSettingsCheck
{
    public const ulong Seed = 20261230;
    public const string QuantizedSha256 = "c48a985e5a160d2b28ab1e7d16825600d3f277cd3970fd4d29fbcdd51e1a4cb9";
    public const string GreedyLogitsSha256 = "52ca105d6d68f871a8b83c72464ce20c0ec31a06581292547da00ffad7ccfe8b";
    public const int Steps = 80;

    /// <summary>Base 100000, half-split pairs and ε = round(1e−6 × 2^32) / 2^32.</summary>
    public static ModelSettings Settings { get; } = new(100_000, Kernels.RopeLayout.Half, 4295);

    /// <summary>The greedy run produces 0 at its 19th step and never produces 2.</summary>
    public static IReadOnlyList<int> StopTokens { get; } = [0, 2];

    private static readonly Lazy<(Llama2Checkpoint Checkpoint, QuantizedModel Model)> Loaded = new(() =>
    {
        var ck = Llama2Checkpoint.Parse(SyntheticModel.ModelFile(Seed, sharedClassifier: false));
        return (ck, QuantizedModel.FromCheckpoint(ck, Settings));
    });

    public static Llama2Checkpoint Checkpoint => Loaded.Value.Checkpoint;
    public static QuantizedModel Model => Loaded.Value.Model;

    /// <summary>The greedy run without stop tokens.</summary>
    public static GenerationResult Greedy(Kernels.IsaPath path, int maxThreads = 1, bool batchedPrefill = true) =>
        Generator.Run(new Transformer(Model, path, maxThreads), SyntheticCheck.Prompt, Steps, new Sampler(), [], batchedPrefill);
}

/// <summary>
/// <see cref="SyntheticSettingsCheck"/>'s weights and settings with 16-bit activations, so it runs as "dotproof-int/3". Its
/// results are pinned and checked wherever the other two models' are.
/// </summary>
public static class SyntheticSplitCheck
{
    public const string QuantizedSha256 = "bcc5958feb17a210747f57ab592aedc3edffe1964b00c8c145235d2653dc7926";
    public const string GreedyLogitsSha256 = "accc6ee48a4cf19cc5bbde3fe872902480a790828edf4f2a58444d699ab4e3e5";

    private static readonly Lazy<QuantizedModel> Loaded = new(() => SyntheticSettingsCheck.Model.WithActivationBits(16));

    public static QuantizedModel Model => Loaded.Value;

    /// <summary>The greedy run without stop tokens.</summary>
    public static GenerationResult Greedy(Kernels.IsaPath path, int maxThreads = 1, bool batchedPrefill = true) =>
        Generator.Run(new Transformer(Model, path, maxThreads), SyntheticCheck.Prompt, SyntheticSettingsCheck.Steps, new Sampler(), [], batchedPrefill);
}

/// <summary>
/// The synthetic model's pinned results. The xunit tests and the Gate 2 runner (also on WebAssembly, where the
/// tests don't run) both check them, so every machine must quantize and run the synthetic model to the same bits.
/// </summary>
public static class SyntheticCheck
{
    public const ulong Seed = 20261218;
    public const string QuantizedSha256 = "ec3e2c0201d47a029c79268973ccbe3412882677a5e964f2e47880a992ad8b8b";
    public const string GreedyLogitsSha256 = "a27995519cc6471d1b1124a8d4f236595fa6e727701bf73edd7b9e4a801244e5";
    public const string SampledLogitsSha256 = "ab71081413e24549a43a6f8b5a8f7adf9186d4705d9b01eef54815ac94f7dc97";
    public const int Steps = 80;

    /// <summary>The random model's logits are sharp, so sampling runs hot enough (T = 16) that the draw matters.</summary>
    public const int SampledTemperatureQ16 = 16 * Kernels.FixedPoint.One;
    public const ulong SampledSeed = 42;

    public static int[] Prompt => [1, 5, 77, 300, 42, 9, 260, 400, 12, 33];

    private static readonly Lazy<(Llama2Checkpoint Checkpoint, QuantizedModel Model, Tokenizer Tokenizer)> Loaded = new(() =>
    {
        var ck = Llama2Checkpoint.Parse(SyntheticModel.ModelFile(Seed));
        return (ck, QuantizedModel.FromCheckpoint(ck), Tokenizer.Parse(SyntheticModel.TokenizerFile(), ck.Config.VocabSize));
    });

    public static Llama2Checkpoint Checkpoint => Loaded.Value.Checkpoint;
    public static QuantizedModel Model => Loaded.Value.Model;
    public static Tokenizer Tokenizer => Loaded.Value.Tokenizer;

    public static GenerationResult Greedy(Kernels.IsaPath path, int maxThreads = 1, bool batchedPrefill = true) =>
        Generator.Run(new Transformer(Model, path, maxThreads), Prompt, Steps, new Sampler(), stopAtBos: false, batchedPrefill);

    public static GenerationResult Sampled(Kernels.IsaPath path, int maxThreads = 1, bool batchedPrefill = true) =>
        Generator.Run(new Transformer(Model, path, maxThreads), Prompt, Steps, new Sampler(SampledTemperatureQ16, SampledSeed), stopAtBos: false, batchedPrefill);
}
