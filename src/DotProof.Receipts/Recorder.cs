using System.Buffers.Binary;
using System.Security.Cryptography;
using DotProof.Kernels;
using DotProof.Model;

namespace DotProof.Receipts;

/// <summary>A model to record or replay a receipt with: the integer model and the SHA-256 of the files it came from.</summary>
/// <param name="ModelSha256">SHA-256 of the checkpoint file.</param>
/// <param name="TokenizerSha256">SHA-256 of the tokenizer file.</param>
public sealed record ReceiptModel(QuantizedModel Model, byte[] ModelSha256, byte[] TokenizerSha256)
{
    private byte[]? _quantized;

    /// <summary>SHA-256 of the integer model (computed once).</summary>
    public byte[] QuantizedSha256 => _quantized ??= Convert.FromHexString(Model.Sha256());

    /// <summary>Builds the integer model from a checkpoint file and hashes both files.</summary>
    public static ReceiptModel FromFiles(byte[] checkpointFile, byte[] tokenizerFile) =>
        new(QuantizedModel.FromCheckpoint(Llama2Checkpoint.Parse(checkpointFile)), SHA256.HashData(checkpointFile), SHA256.HashData(tokenizerFile));
}

/// <summary>Runs a model and writes a receipt chain for the run.</summary>
public static class Recorder
{
    /// <summary>
    /// Runs <paramref name="promptTokens"/> and generates as <see cref="Generator.Run"/> does, recording the
    /// logits hash and token of every step. The chain is the same on every path, thread count and machine.
    /// </summary>
    public static ReceiptChain Record(ReceiptModel model, int[] promptTokens, int maxNewTokens, int temperatureQ16 = 0, ulong seed = 0,
        bool stopAtBos = true, IsaPath path = IsaPath.Scalar, int maxThreads = 1)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxNewTokens, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(temperatureQ16);
        if ((temperatureQ16 > 0) != (seed != 0)) throw new ArgumentException("Sampling needs a nonzero seed, and greedy runs take seed 0.", nameof(seed));
        var header = new ReceiptHeader(ReceiptFormat.Arithmetic, model.ModelSha256, model.TokenizerSha256, model.QuantizedSha256,
            temperatureQ16, seed, stopAtBos, maxNewTokens, [.. promptTokens]);
        var hashes = new List<byte[]>();
        GenerationResult r = Generator.Run(new Transformer(model.Model, path, maxThreads), header.PromptTokens, maxNewTokens,
            new Sampler(temperatureQ16, seed), stopAtBos, onLogits: (_, logits) => hashes.Add(LogitsSha256(logits)));
        return Build(header, r.Tokens, hashes, model.Model.Config.SeqLen);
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

    /// <summary>Why a run with these tokens stopped, in the order <see cref="Generator.Run"/> checks.</summary>
    internal static StopReason ExpectedStop(ReceiptHeader header, IReadOnlyList<int> tokens, int seqLen)
    {
        if (header.StopAtBos && tokens.Count > 0 && tokens[^1] == Tokenizer.Bos) return StopReason.Bos;
        if (tokens.Count >= header.MaxNewTokens) return StopReason.TokenLimit;
        if (header.PromptTokens.Length + tokens.Count - 1 >= seqLen) return StopReason.ContextFull;
        throw new InvalidOperationException("The run stopped for no reason the generator has.");
    }
}
