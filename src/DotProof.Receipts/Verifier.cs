using System.Security.Cryptography;
using DotProof.Kernels;
using DotProof.Model;

namespace DotProof.Receipts;

/// <summary>How much of the run a verifier recomputes.</summary>
public enum ReplayMode
{
    /// <summary>Check the chain and the seal only; don't run the model.</summary>
    None,

    /// <summary>Recompute only the chosen steps, each from its own prefix (see <see cref="VerifyOptions.Steps"/>).</summary>
    Steps,

    /// <summary>Recompute every step and the stop reason, running the receipt's own tokens through the model in batches.</summary>
    Full,
}

/// <summary>What to check a receipt against.</summary>
/// <param name="Trusted">The public keys whose seals are accepted. The key inside the receipt is used only if it is one of these.</param>
/// <param name="Model">The model to replay with; needed unless <paramref name="Replay"/> is <see cref="ReplayMode.None"/>.</param>
/// <param name="Steps">With <see cref="ReplayMode.Steps"/>: the step indices to recompute.</param>
/// <param name="Path">The CPU path to replay on. Every path gives the same bits, so this only changes speed.</param>
/// <param name="PrefillChunk">
/// Most tokens to run per batch; a <see cref="BudgetPlan"/> picks it. 0 means <see cref="Generator.ReplayBatch"/> for
/// <see cref="ReplayMode.Full"/> and a step's whole prefix for <see cref="ReplayMode.Steps"/>. Doesn't change the bits.
/// </param>
public sealed record VerifyOptions(
    IReadOnlyList<ReceiptPublicKey> Trusted,
    ReceiptModel? Model = null,
    ReplayMode Replay = ReplayMode.Full,
    IReadOnlyList<int>? Steps = null,
    IsaPath Path = IsaPath.Scalar,
    int MaxThreads = 1,
    int PrefillChunk = 0);

/// <summary>One check and its outcome.</summary>
public sealed record VerifyCheck(string Name, bool Passed, string Detail);

/// <summary>Everything a verification checked. <see cref="Passed"/> only if every check passed.</summary>
public sealed record VerifyResult(IReadOnlyList<VerifyCheck> Checks)
{
    public bool Passed => Checks.Count > 0 && Checks.All(c => c.Passed);

    /// <summary>The first failed check, or null.</summary>
    public VerifyCheck? FirstFailure => Checks.FirstOrDefault(c => !c.Passed);
}

/// <summary>
/// Checks a sealed receipt: that its records are well formed and consistent, that it is sealed by a trusted key
/// with both a valid ML-DSA-65 and a valid Ed25519 signature, and (optionally) that running the model on this
/// machine gives the same logits and tokens. Integer arithmetic makes that bit-identical on any machine, so a
/// receipt made on x64 can be checked on Arm64 or in a browser, and any difference means the receipt is wrong.
/// </summary>
public static class Verifier
{
    public static VerifyResult Verify(SealedReceipt receipt, VerifyOptions options)
    {
        ArgumentNullException.ThrowIfNull(receipt);
        ArgumentNullException.ThrowIfNull(options);
        var checks = new List<VerifyCheck>();
        void Add(string name, bool ok, string detail) => checks.Add(new VerifyCheck(name, ok, detail));

        ReceiptChain chain = receipt.Chain;
        byte[] head = chain.HeadHash();

        // 1. The seal. The key must be pinned by the caller; a key that merely came with the receipt proves nothing.
        ReceiptPublicKey key = receipt.Seal.PublicKey;
        bool trusted = options.Trusted.Any(k => k.SameKey(key));
        Add("trusted key", trusted, trusted ? $"key {key.KeyIdHex[..16]}" : $"key {key.KeyIdHex[..16]} is not one of the {options.Trusted.Count} trusted key(s)");
        bool mlDsa = Try(() => receipt.Seal.MlDsa65Valid(head));
        Add("ML-DSA-65 signature", mlDsa, mlDsa ? "valid" : "INVALID for this chain and key");
        bool ed = Try(() => receipt.Seal.Ed25519Valid(head));
        Add("Ed25519 signature", ed, ed ? "valid" : "INVALID for this chain and key");

        // 2. The chain on its own: format, positions, inputs and stop reason must be what a real run writes.
        string? structural = CheckStructure(chain);
        Add("chain structure", structural is null, structural ?? $"{chain.Steps.Count} step(s), head {Convert.ToHexStringLower(head)[..16]}");

        if (options.Replay == ReplayMode.None) return new VerifyResult(checks);

        // 3. The model: the files' hashes and the integer model built from them must match the header.
        if (options.Model is not ReceiptModel model)
        {
            Add("model files", false, "replay needs the model the receipt names, and none was given");
            return new VerifyResult(checks);
        }
        ReceiptHeader h = chain.Header;
        bool sameFiles = Eq(model.ModelSha256, h.ModelSha256) && Eq(model.TokenizerSha256, h.TokenizerSha256);
        Add("model files", sameFiles, sameFiles ? "checkpoint and tokenizer SHA-256 match" : "the checkpoint or tokenizer given differs from the receipt's");
        ModelSettings settings = model.Model.Config.Settings;
        bool sameSettings = settings == h.Settings && settings.Arithmetic == h.Arithmetic;
        Add("model settings", sameSettings, sameSettings ? $"{h.Arithmetic}, {Describe(settings)}"
            : $"the receipt says {h.Arithmetic}, {Describe(h.Settings)}; the model given is {settings.Arithmetic}, {Describe(settings)}");
        bool sameQuant;
        try
        {
            sameQuant = Eq(model.QuantizedSha256, h.QuantizedSha256);
            Add("integer model", sameQuant, sameQuant ? "quantized weights match"
                : model.Model is TiledWeights ? "the tiles make different weights from the receipt's" : "quantizing the checkpoint here gives different weights");
        }
        catch (TileException e)
        {
            Add("integer model", false, e.Message);
            return new VerifyResult(checks);
        }
        if (!sameFiles || !sameSettings || !sameQuant || structural is not null) return new VerifyResult(checks);
        string? contextProblem = CheckContext(chain, model.Model.Config);
        Add("context length", contextProblem is null, contextProblem ?? $"{h.PromptTokens.Length} + {chain.Steps.Count} tokens fit in {model.Model.Config.SeqLen}");
        if (contextProblem is not null) return new VerifyResult(checks);

        try
        {
            if (options.Replay == ReplayMode.Full) ReplayAll(chain, model, options, Add);
            else ReplaySteps(chain, model, options, Add);
        }
        catch (TileException e)
        {
            Add("replay", false, e.Message);
        }
        return new VerifyResult(checks);
    }

    /// <summary>
    /// Problems a receipt can have without running the model, or null. A run writes step i at position
    /// (prompt length − 1 + i), feeds the previous token, stops at the first stop token, and says why it stopped.
    /// </summary>
    public static string? CheckStructure(ReceiptChain chain)
    {
        ReceiptHeader h = chain.Header;
        if (h.Arithmetic is not (ModelSettings.Int1 or ModelSettings.Int2 or ModelSettings.Int3))
            return $"made with arithmetic {h.Arithmetic}; this verifier has {ModelSettings.Int1}, {ModelSettings.Int2} and {ModelSettings.Int3}";
        if (h.Settings.Problem() is string settingsProblem) return $"model settings: {settingsProblem}";
        if (h.Settings.Arithmetic != h.Arithmetic) return $"made with arithmetic {h.Arithmetic}, but its settings ({Describe(h.Settings)}) belong to {h.Settings.Arithmetic}";
        if (StopTokens.Problem(h.StopTokens) is string stopProblem) return stopProblem;
        if (h.PromptTokens.Length == 0) return "the prompt is empty (a run needs at least one token)";
        if (h.PromptTokens.Any(t => t < 0)) return "the prompt has a negative token";
        if (h.MaxNewTokens < 1) return "max_new_tokens is below 1";
        if (h.TemperatureQ16 < 0) return "the temperature is negative";
        if (h.TemperatureQ16 > 0 && h.Seed == 0) return "sampling needs a nonzero seed";
        if (h.TemperatureQ16 == 0 && h.Seed != 0) return "a greedy run has no seed";
        int n = chain.Steps.Count;
        if (n == 0) return "no steps (every run generates at least one token)";
        if (n > h.MaxNewTokens) return $"{n} steps, more than max_new_tokens {h.MaxNewTokens}";
        if (chain.End.StepCount != n) return $"the end record says {chain.End.StepCount} steps; there are {n}";
        for (int i = 0; i < n; i++)
        {
            ReceiptStep s = chain.Steps[i];
            int position = h.PromptTokens.Length - 1 + i;
            int input = i == 0 ? h.PromptTokens[^1] : chain.Steps[i - 1].Token;
            if (s.Index != i) return $"step {i} says it is step {s.Index}";
            if (s.Position != position) return $"step {i} is at position {s.Position}; it must be {position}";
            if (s.InputToken != input) return $"step {i} says its input token is {s.InputToken}; the token before it is {input}";
            if (s.Token < 0) return $"step {i} has a negative token";
            if (i != n - 1 && h.StopTokens.Contains(s.Token)) return $"step {i} produced stop token {s.Token}, but the run went on";
        }
        bool endsInStop = h.StopTokens.Contains(chain.Steps[^1].Token);
        StopReason atToken = Recorder.StopReasonFor(h);
        if (chain.End.Reason is StopReason.Bos or StopReason.StopToken && chain.End.Reason != atToken)
            return $"format {h.Version} calls stopping at a token {ReceiptFile.ReasonName(atToken)}, not {ReceiptFile.ReasonName(chain.End.Reason)}";
        string? reason = chain.End.Reason switch
        {
            StopReason.Bos or StopReason.StopToken when !endsInStop => "the stop reason is a stop token, but the last token isn't one of the run's stop tokens",
            StopReason.TokenLimit when endsInStop => "the last token is a stop token, so the run stopped there, not at the token limit",
            StopReason.TokenLimit when n != h.MaxNewTokens => $"the stop reason is the token limit, but there are {n} of {h.MaxNewTokens} steps",
            StopReason.ContextFull when endsInStop || n == h.MaxNewTokens => "the stop reason is a full context, but the run stopped for another reason first",
            StopReason.Bos or StopReason.StopToken or StopReason.TokenLimit or StopReason.ContextFull => null,
            _ => "unknown stop reason",
        };
        return reason;
    }

    /// <summary>A model's settings in words, for messages.</summary>
    internal static string Describe(ModelSettings s) =>
        $"rotary base {s.RopeBase}, {(Enum.IsDefined(s.RopeLayout) ? ReceiptFile.LayoutName(s.RopeLayout) : "unknown")} pairs, epsilon {s.NormEpsilonQ32}/2^32, {s.ActivationBits}-bit activations{(s.QkNorm ? ", query and key norms" : "")}";

    private static string? CheckContext(ReceiptChain chain, ModelConfig config)
    {
        ReceiptHeader h = chain.Header;
        int last = h.PromptTokens.Length - 1 + chain.Steps.Count - 1; // position of the last logits
        if (h.PromptTokens.Length > config.SeqLen) return $"the prompt has {h.PromptTokens.Length} tokens; the model's context is {config.SeqLen}";
        if (last >= config.SeqLen) return $"the last step is at position {last}, past the model's context of {config.SeqLen}";
        // The structure check has already tied the stop tokens and the token limit to their reasons, so only a full context is left.
        if (chain.End.Reason == StopReason.ContextFull && last != config.SeqLen - 1) return "the stop reason is a full context, but the context isn't full";
        if (h.PromptTokens.Concat(chain.Steps.Select(s => s.Token)).Any(t => t >= config.VocabSize))
            return $"a token is outside the vocabulary of {config.VocabSize}";
        if (h.StopTokens.Any(t => t >= config.VocabSize)) return $"a stop token is outside the vocabulary of {config.VocabSize}";
        return null;
    }

    /// <summary>
    /// Recomputes every step from the receipt's own tokens, many per forward pass, instead of generating them again.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Accepting still means that a real run writes exactly this receipt. By induction over the steps: suppose a real
    /// run picks the receipt's tokens at every step before i. Its input up to step i is then the prompt and those
    /// tokens, which is what this replay runs. A position's logits depend only on the tokens up to it, and batching
    /// doesn't change a bit, so the logits computed here for step i are the real run's, whatever later tokens share the
    /// batch. The sampler has drawn once for each earlier step, as in a run, so it picks the real run's token. Both are
    /// compared with the receipt before step i + 1 is looked at. A false token therefore fails at its own step, and
    /// the logits computed from it afterwards are never used.
    /// </para>
    /// <para>
    /// That leaves where the run stops. <see cref="CheckStructure"/> and <see cref="CheckContext"/> have already
    /// established that no token before the last stops it, that the receipt keeps to the token limit and the context,
    /// and that its last token stops it for the reason given. The chain is then built again from what was computed
    /// here, stop reason included, and its head must be the receipt's.
    /// </para>
    /// </remarks>
    private static void ReplayAll(ReceiptChain chain, ReceiptModel model, VerifyOptions o, Action<string, bool, string> add)
    {
        ReceiptHeader h = chain.Header;
        ModelConfig config = model.Model.Config;
        int n = chain.Steps.Count;
        int[] claimed = [.. chain.Steps.Select(s => s.Token)];
        var transformer = new Transformer(model.Model, o.Path, o.MaxThreads, Generator.PositionsNeeded(h.PromptTokens.Length, n, config.SeqLen));
        var sampler = new Sampler(h.TemperatureQ16, h.Seed);
        var hashes = new List<byte[]>(n);
        var tokens = new List<int>(n);
        string? problem = null;
        Generator.Replay(transformer, h.PromptTokens, claimed, o.PrefillChunk, (i, logits) =>
        {
            byte[] hash = Recorder.LogitsSha256(logits);
            if (!Eq(hash, chain.Steps[i].LogitsSha256))
            {
                problem = $"step {i}: the logits recomputed here differ from the receipt's";
                return false;
            }
            int token = sampler.Next(logits);
            if (token != claimed[i])
            {
                problem = $"step {i}: the run picks token {token}; the receipt says {claimed[i]}";
                return false;
            }
            hashes.Add(hash);
            tokens.Add(token);
            return true;
        });
        if (problem is null && tokens.Count != n) problem = $"only {tokens.Count} of {n} steps were recomputed";
        if (problem is not null)
        {
            add("replay", false, problem);
            return;
        }
        ReceiptChain again = Recorder.Build(h, tokens, hashes, config.SeqLen);
        bool sameHead = again.End == chain.End && Eq(again.HeadHash(), chain.HeadHash());
        add("replay", sameHead, sameHead ? $"all {n} steps recomputed on {o.Path}: same logits, tokens and stop" : "the recomputed chain differs");
    }

    private static void ReplaySteps(ReceiptChain chain, ReceiptModel model, VerifyOptions o, Action<string, bool, string> add)
    {
        if (o.Steps is not { Count: > 0 } want)
        {
            add("steps", false, "no steps were chosen to recompute");
            return;
        }
        ReceiptHeader h = chain.Header;
        int[] all = chain.AllTokens();
        var logits = new int[model.Model.Config.VocabSize];
        foreach (int i in want.Distinct().Order())
        {
            if (i < 0 || i >= chain.Steps.Count)
            {
                add($"step {i}", false, $"the receipt has steps 0 to {chain.Steps.Count - 1}");
                continue;
            }
            // Step i's logits come from the prompt and the i tokens before it, run as one batch (or in batches of
            // PrefillChunk); the sampler has drawn once per earlier step.
            int length = h.PromptTokens.Length + i;
            var transformer = new Transformer(model.Model, o.Path, o.MaxThreads, length);
            int chunk = o.PrefillChunk <= 0 ? length : o.PrefillChunk;
            for (int p = 0; p < length; p += chunk)
            {
                int n = Math.Min(chunk, length - p);
                transformer.Forward(all.AsSpan(p, n), p, p + n == length ? logits : Span<int>.Empty);
            }
            ReceiptStep claimed = chain.Steps[i];
            if (!Eq(Recorder.LogitsSha256(logits), claimed.LogitsSha256))
            {
                add($"step {i}", false, "the logits recomputed here differ from the receipt's");
                continue;
            }
            var sampler = new Sampler(h.TemperatureQ16, h.Seed);
            sampler.Advance(i);
            int token = sampler.Next(logits);
            add($"step {i}", token == claimed.Token, token == claimed.Token
                ? $"recomputed from its {h.PromptTokens.Length + i}-token prefix: same logits and token"
                : $"the run picks token {token}; the receipt says {claimed.Token}");
        }
    }

    private static bool Eq(byte[] a, byte[] b) => CryptographicOperations.FixedTimeEquals(a, b);

    // A malformed key or signature makes the libraries throw; that is a failed check, not a crash.
    private static bool Try(Func<bool> check)
    {
        try { return check(); }
        catch (Exception e) when (e is ArgumentException or InvalidOperationException or FormatException
            or Org.BouncyCastle.Crypto.CryptoException or IndexOutOfRangeException) { return false; }
    }
}
