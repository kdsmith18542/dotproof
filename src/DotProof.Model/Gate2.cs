using System.Security.Cryptography;
using DotProof.Kernels;

namespace DotProof.Model;

/// <summary>One Gate 2 run: a prompt and how to generate after it.</summary>
/// <param name="TemperatureQ16">0 for greedy, otherwise the sampling temperature in Q16.16.</param>
/// <param name="StopAtBos">Stop when the model produces BOS, as llama2.c does; false runs to the token limit or the context length.</param>
public sealed record Gate2Case(string Name, string Prompt, int MaxNewTokens, int TemperatureQ16, ulong Seed, bool StopAtBos);

/// <summary>What a Gate 2 case produced; tokens and the logits hash are what the golden file pins.</summary>
/// <param name="Tokens">Prompt tokens then generated tokens.</param>
/// <param name="LogitsSha256">SHA-256 of every logits vector, in order, as little-endian int32.</param>
/// <param name="Text">The decoded text after BOS, without a final BOS.</param>
public sealed record Gate2Outcome(int[] Tokens, string LogitsSha256, string Text);

/// <summary>
/// Gate 2: one small model end to end. The model is karpathy's stories260K (MIT license), a 260K-parameter
/// Llama 2 trained on TinyStories, with its 512-token tokenizer, both pinned by SHA-256.
/// </summary>
public static class Gate2
{
    public const string ModelFile = "stories260K.bin";
    public const string TokenizerFile = "tok512.bin";
    public const string ModelSha256 = "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696";
    public const string TokenizerSha256 = "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312";
    public const string BaseUrl = "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/";

    /// <summary>The cases the golden file covers.</summary>
    public static IReadOnlyList<Gate2Case> Cases { get; } =
    [
        new("greedy: Once upon a time", "Once upon a time", 256, 0, 0, true),
        new("sampled T=1 seed 42: Once upon a time", "Once upon a time", 256, FixedPoint.One, 42, true),
        new("greedy: empty prompt", "", 256, 0, 0, true),
        new("sampled T=0.75 seed 7: Lily wanted", "Lily wanted", 256, 3 * FixedPoint.One / 4, 7, true),
        new("greedy: full 512-token context", "Tom and his dog", 512, 0, 0, false),
    ];

    /// <summary>A loaded Gate 2 model: the quantized weights and the tokenizer.</summary>
    public sealed record Loaded(Llama2Checkpoint Checkpoint, QuantizedModel Model, Tokenizer Tokenizer);

    /// <summary>Loads the model and tokenizer from <paramref name="dir"/>, failing if either file's SHA-256 differs from the pinned one.</summary>
    public static Loaded Load(string dir)
    {
        byte[] model = ReadPinned(Path.Combine(dir, ModelFile), ModelSha256);
        byte[] tok = ReadPinned(Path.Combine(dir, TokenizerFile), TokenizerSha256);
        var ck = Llama2Checkpoint.Parse(model);
        return new Loaded(ck, QuantizedModel.FromCheckpoint(ck), Tokenizer.Parse(tok, ck.Config.VocabSize));
    }

    /// <summary>Reads a file and checks its SHA-256.</summary>
    public static byte[] ReadPinned(string file, string sha256)
    {
        byte[] bytes = File.ReadAllBytes(file);
        string actual = Convert.ToHexStringLower(SHA256.HashData(bytes));
        if (actual != sha256) throw new InvalidDataException($"{file} has SHA-256 {actual}, expected {sha256}.");
        return bytes;
    }

    /// <summary>Runs one case on one path.</summary>
    public static Gate2Outcome Run(Gate2Case c, QuantizedModel model, Tokenizer tokenizer, IsaPath path, int maxThreads = 1, bool batchedPrefill = true)
    {
        int[] prompt = tokenizer.Encode(c.Prompt);
        var transformer = new Transformer(model, path, maxThreads);
        var sampler = new Sampler(c.TemperatureQ16, c.Seed);
        GenerationResult r = Generator.Run(transformer, prompt, c.MaxNewTokens, sampler, c.StopAtBos, batchedPrefill);
        int[] all = [.. prompt, .. r.Tokens];
        int end = all.Length;
        if (c.StopAtBos && all[^1] == Tokenizer.Bos) end--;
        string text = tokenizer.Decode(Tokenizer.Bos, all[1..end]);
        return new Gate2Outcome(all, r.LogitsSha256, text);
    }
}
