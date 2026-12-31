using System.Buffers.Binary;
using System.Security.Cryptography;
using DotProof.Kernels;
using DotProof.Model;

namespace DotProof.Receipts;

/// <summary>A model to record or replay a receipt with: the integer weights and the SHA-256 of the files they came from.</summary>
/// <param name="Model">The weights: a <see cref="QuantizedModel"/> in memory, or <see cref="TiledWeights"/> read from a tile store.</param>
/// <param name="ModelSha256">SHA-256 of the checkpoint file, or <see cref="ShardedSafetensors.Sha256"/> for several.</param>
/// <param name="TokenizerSha256">SHA-256 of the tokenizer file.</param>
public sealed record ReceiptModel(IModelWeights Model, byte[] ModelSha256, byte[] TokenizerSha256)
{
    private byte[]? _quantized;

    /// <summary>
    /// SHA-256 of the integer model, computed from the weights themselves once (for tiled weights, by reading and
    /// checking every tile).
    /// </summary>
    public byte[] QuantizedSha256 => _quantized ??= Convert.FromHexString(Model.Sha256());

    private ReceiptModel? _otherBits;

    /// <summary>
    /// The same files and weights with <paramref name="bits"/>-bit activations. A verifier uses it to replay a receipt in
    /// the arithmetic the receipt names; the receipt must still match the resulting model's own hash. Only a model in memory can
    /// change: tiles come with a manifest, which fixes the arithmetic.
    /// </summary>
    public ReceiptModel WithActivationBits(int bits)
    {
        if (bits == Model.Config.Settings.ActivationBits) return this;
        if (Model is not QuantizedModel weights) throw new ArgumentException("A model read from tiles keeps its manifest's activation bits.", nameof(bits));
        if (_otherBits?.Model.Config.Settings.ActivationBits != bits) _otherBits = new ReceiptModel(weights.WithActivationBits(bits), ModelSha256, TokenizerSha256);
        return _otherBits;
    }

    /// <summary>Builds the integer model from a checkpoint file and hashes both files.</summary>
    /// <param name="settings">The model's settings, which a llama2.c file doesn't record; null means llama2.c's own.</param>
    public static ReceiptModel FromFiles(byte[] checkpointFile, byte[] tokenizerFile, ModelSettings? settings = null) =>
        new(QuantizedModel.FromCheckpoint(Llama2Checkpoint.Parse(checkpointFile), settings), SHA256.HashData(checkpointFile), SHA256.HashData(tokenizerFile));

    /// <summary>Builds the integer model from a Hugging Face Llama's open safetensors weights and hashes the files. The config's settings are part of the integer model's hash.</summary>
    /// <param name="config">The shape and settings, from <see cref="HuggingFaceLlama.ParseConfig"/>.</param>
    public static ReceiptModel FromHuggingFace(ISafetensors weights, ModelConfig config, byte[] tokenizerFile)
    {
        ArgumentNullException.ThrowIfNull(weights);
        return new(QuantizedModel.FromSafetensors(weights, config), weights.Sha256(), SHA256.HashData(tokenizerFile));
    }

    /// <summary>
    /// The model a signed manifest describes, read from <paramref name="store"/> with <paramref name="residentLayers"/>
    /// layers kept in memory. The file hashes come from the manifest, so check the manifest with
    /// <see cref="ManifestVerifier"/> against a trusted key first. The integer model's hash is still computed from the
    /// tiles, never taken from the manifest.
    /// </summary>
    public static ReceiptModel FromManifest(SealedManifest manifest, ITileStore store, int residentLayers)
    {
        ArgumentNullException.ThrowIfNull(manifest);
        ModelManifest m = manifest.Manifest;
        return new(new TiledWeights(m, store, residentLayers), [.. m.ModelSha256], [.. m.TokenizerSha256]);
    }
}

/// <summary>Runs a model and writes a receipt chain for the run.</summary>
public static class Recorder
{
    /// <summary>
    /// Records as the overload that takes stop tokens does, stopping at BOS or, if <paramref name="stopAtBos"/> is false,
    /// at no token. A model with other settings than llama2.c's has to name its stop tokens.
    /// </summary>
    public static ReceiptChain Record(ReceiptModel model, int[] promptTokens, int maxNewTokens, int temperatureQ16 = 0, ulong seed = 0,
        bool stopAtBos = true, IsaPath path = IsaPath.Scalar, int maxThreads = 1, int prefillChunk = 0)
    {
        ArgumentNullException.ThrowIfNull(model);
        return Record(model, promptTokens, maxNewTokens, temperatureQ16, seed, Generator.StopsFor(model.Model.Config, stopAtBos), path, maxThreads, prefillChunk);
    }

    /// <summary>
    /// Runs <paramref name="promptTokens"/> and generates as <see cref="Generator.Run"/> does, recording the
    /// logits hash and token of every step. The chain is the same on every path, thread count, prompt batch size,
    /// weights source and machine. The key/value cache holds only the positions the run can reach.
    /// </summary>
    /// <param name="stopTokens">The tokens that end the run, in any order; the receipt lists them ascending.</param>
    /// <param name="prefillChunk">Most prompt tokens per batch, 0 for the whole prompt (see <see cref="BudgetPlanner"/>).</param>
    public static ReceiptChain Record(ReceiptModel model, int[] promptTokens, int maxNewTokens, int temperatureQ16, ulong seed,
        IReadOnlyList<int> stopTokens, IsaPath path = IsaPath.Scalar, int maxThreads = 1, int prefillChunk = 0)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxNewTokens, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(temperatureQ16);
        if ((temperatureQ16 > 0) != (seed != 0)) throw new ArgumentException("Sampling needs a nonzero seed, and greedy runs take seed 0.", nameof(seed));
        ArgumentNullException.ThrowIfNull(stopTokens);
        ModelConfig config = model.Model.Config;
        int[] stops = StopTokens.Normalize(stopTokens);
        if (stops.Any(t => t < 0 || t >= config.VocabSize)) throw new ArgumentException($"A stop token is outside the vocabulary of {config.VocabSize}.", nameof(stopTokens));
        var header = new ReceiptHeader(config.Settings.Arithmetic, model.ModelSha256, model.TokenizerSha256, model.QuantizedSha256,
            config.Settings, temperatureQ16, seed, stops, maxNewTokens, [.. promptTokens]);
        var hashes = new List<byte[]>();
        int positions = Generator.PositionsNeeded(header.PromptTokens.Length, maxNewTokens, config.SeqLen);
        GenerationResult r = Generator.Run(new Transformer(model.Model, path, maxThreads, positions), header.PromptTokens, maxNewTokens,
            new Sampler(temperatureQ16, seed), stops, onLogits: (_, logits) => hashes.Add(LogitsSha256(logits)), prefillChunk: prefillChunk);
        return Build(header, r.Tokens, hashes, config.SeqLen);
    }

    /// <summary>SHA-256 of logits as little-endian int32, the same bytes Gate 2's logits hash covers.</summary>
    public static byte[] LogitsSha256(ReadOnlySpan<int> logits)
    {
        var buf = new byte[4 * logits.Length];
        for (int i = 0; i < logits.Length; i++) BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(4 * i), logits[i]);
        return SHA256.HashData(buf);
    }

    internal static ReceiptChain Build(ReceiptHeader header, IReadOnlyList<int> tokens, IReadOnlyList<byte[]> logitsHashes, int seqLen)
    {
        if (tokens.Count != logitsHashes.Count) throw new InvalidOperationException("One logits hash per token.");
        int[] prompt = header.PromptTokens;
        var steps = new ReceiptStep[tokens.Count];
        for (int i = 0; i < steps.Length; i++)
        {
            int position = prompt.Length - 1 + i;
            int input = i == 0 ? prompt[^1] : tokens[i - 1];
            steps[i] = new ReceiptStep(i, position, input, logitsHashes[i], tokens[i]);
        }
        return new ReceiptChain(header, steps, new ReceiptEnd(steps.Length, ExpectedStop(header, tokens, seqLen)));
    }

    /// <summary>How this run's format names stopping at a token.</summary>
    internal static StopReason StopReasonFor(ReceiptHeader header) => header.Version == 1 ? StopReason.Bos : StopReason.StopToken;

    /// <summary>Why a run with these tokens stopped, in the order <see cref="Generator.Run"/> checks.</summary>
    internal static StopReason ExpectedStop(ReceiptHeader header, IReadOnlyList<int> tokens, int seqLen)
    {
        if (tokens.Count > 0 && header.StopTokens.Contains(tokens[^1])) return StopReasonFor(header);
        if (tokens.Count >= header.MaxNewTokens) return StopReason.TokenLimit;
        if (header.PromptTokens.Length + tokens.Count - 1 >= seqLen) return StopReason.ContextFull;
        throw new InvalidOperationException("The run stopped for no reason the generator has.");
    }
}
