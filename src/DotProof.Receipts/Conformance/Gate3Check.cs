using System.Security.Cryptography;
using DotProof.Kernels;
using DotProof.Model;
using DotProof.Model.Conformance;

namespace DotProof.Receipts.Conformance;

/// <summary>One Gate 3 check and whether it passed.</summary>
public sealed record Gate3Result(string Name, bool Passed, string Detail);

/// <summary>
/// The Gate 3 checks, shared by the test project and the Gate 3 runner (which also runs on WebAssembly, where the
/// tests can't): honest receipts verify on every path, and every kind of tampering is caught.
/// </summary>
public static class Gate3Check
{
    /// <summary>Head hashes of the synthetic model's receipts, the same on every machine and path.</summary>
    public const string SyntheticGreedyHead = "62669aaeaeb11271d669e203b0b8c252da2db2862a9d00a740ac5809d838f48e";
    public const string SyntheticSampledHead = "835b8909e07d0a8fe27bdc90f06c2c1438ccb04cbfd1422ee5488ff32fdeb815";

    /// <summary>The synthetic model (Gate 2's), with the SHA-256 of its generated files.</summary>
    public static ReceiptModel Synthetic { get; } = new(SyntheticCheck.Model,
        SHA256.HashData(SyntheticModel.ModelFile(SyntheticCheck.Seed)), SHA256.HashData(SyntheticModel.TokenizerFile()));

    /// <summary>Head hashes of the receipts of the second synthetic model (<see cref="SyntheticSettingsCheck"/>), in receipt format 2.</summary>
    public const string SettingsGreedyHead = "2944567d85ecab9cbb5887286b1e03037dd03b31b72dc7f4b85c9ce45e2e5297";
    public const string SettingsSampledHead = "67473ec4f3a7031a76f55c20ee62b73ebb827b75f268be75ccea4be381e53b5a";

    /// <summary>The second synthetic model, whose settings aren't llama2.c's, with the SHA-256 of its generated files.</summary>
    public static ReceiptModel SyntheticSettings { get; } = new(SyntheticSettingsCheck.Model,
        SHA256.HashData(SyntheticModel.ModelFile(SyntheticSettingsCheck.Seed, sharedClassifier: false)), SHA256.HashData(SyntheticModel.TokenizerFile()));

    /// <summary>Head hashes of the receipts of <see cref="SyntheticSplitCheck"/>'s model, which has 16-bit activations.</summary>
    public const string SplitGreedyHead = "2156702317e624d0307510b33bc8538af5b42233b393a68ee48ff4027d195042";
    public const string SplitSampledHead = "0e1ea41ff0492f1d9af6fd0e0661336d40027fd810cdd08bf6e950e6d9276266";

    /// <summary>The second synthetic model with 16-bit activations: the same files and weights, another arithmetic.</summary>
    public static ReceiptModel SyntheticSplit { get; } = SyntheticSettings.WithActivationBits(16);

    /// <summary>A greedy run with no stop tokens.</summary>
    public static ReceiptChain SplitGreedy(IsaPath path, int maxThreads = 1) =>
        Recorder.Record(SyntheticSplit, SyntheticCheck.Prompt, SyntheticSettingsCheck.Steps, 0, 0, [], path, maxThreads);

    /// <summary>A sampled run with no stop tokens.</summary>
    public static ReceiptChain SplitSampled(IsaPath path, int maxThreads = 1) =>
        Recorder.Record(SyntheticSplit, SyntheticCheck.Prompt, SyntheticSettingsCheck.Steps, SyntheticCheck.SampledTemperatureQ16, SyntheticCheck.SampledSeed,
            [], path, maxThreads);

    /// <summary>
    /// The built-in models, for a verifier that is given a receipt for one of them. Those with 16-bit activations come from
    /// <see cref="ReceiptModel.WithActivationBits"/>.
    /// </summary>
    public static IReadOnlyList<ReceiptModel> BuiltIn { get; } = [Synthetic, SyntheticSettings];

    /// <summary>A greedy run that ends at a stop token.</summary>
    public static ReceiptChain SettingsGreedy(IsaPath path, int maxThreads = 1) =>
        Recorder.Record(SyntheticSettings, SyntheticCheck.Prompt, SyntheticSettingsCheck.Steps, 0, 0, SyntheticSettingsCheck.StopTokens, path, maxThreads);

    /// <summary>A sampled run with no stop tokens.</summary>
    public static ReceiptChain SettingsSampled(IsaPath path, int maxThreads = 1) =>
        Recorder.Record(SyntheticSettings, SyntheticCheck.Prompt, SyntheticSettingsCheck.Steps, SyntheticCheck.SampledTemperatureQ16, SyntheticCheck.SampledSeed,
            [], path, maxThreads);

    public static ReceiptChain SyntheticGreedy(IsaPath path, int maxThreads = 1) =>
        Recorder.Record(Synthetic, SyntheticCheck.Prompt, SyntheticCheck.Steps, 0, 0, stopAtBos: false, path, maxThreads);

    public static ReceiptChain SyntheticSampled(IsaPath path, int maxThreads = 1) =>
        Recorder.Record(Synthetic, SyntheticCheck.Prompt, SyntheticCheck.Steps, SyntheticCheck.SampledTemperatureQ16, SyntheticCheck.SampledSeed,
            stopAtBos: false, path, maxThreads);

    /// <summary>
    /// Records a receipt on every supported path (and threaded), checks they are identical, seals it, and checks that
    /// it verifies, by full replay and step by step, and survives a round trip through its JSON file.
    /// <paramref name="expectedHead"/> is the pinned head hash, or null or empty to skip that check.
    /// </summary>
    public static IEnumerable<Gate3Result> Honest(string label, Func<IsaPath, int, ReceiptChain> record, ReceiptModel model, string? expectedHead,
        ReceiptSigningKey key, Action<SealedReceipt>? onSealed = null)
    {
        IsaPath[] paths = [.. Int8MatMul.SupportedPaths()];
        ReceiptChain reference = record(IsaPath.Scalar, 1);
        string head = Convert.ToHexStringLower(reference.HeadHash());
        if (!string.IsNullOrEmpty(expectedHead))
            yield return new($"{label}: head hash", head == expectedHead, head == expectedHead ? "same as pinned" : $"{head}, pinned {expectedHead}");
        foreach ((IsaPath p, int threads) in paths.Where(p => p != IsaPath.Scalar).Select(p => (p, 1)).Append((paths[^1], 4)))
        {
            bool same = Convert.ToHexStringLower(record(p, threads).HeadHash()) == head;
            yield return new($"{label}: {p}{(threads > 1 ? $", {threads} threads" : "")} receipt", same, same ? "same as Scalar" : "DIFFERENT from Scalar");
        }

        SealedReceipt sealedReceipt = key.Seal(reference);
        onSealed?.Invoke(sealedReceipt);
        SealedReceipt read = ReceiptFile.Read(ReceiptFile.Write(sealedReceipt));
        bool roundTrip = Convert.ToHexStringLower(read.Chain.HeadHash()) == head;
        yield return new($"{label}: JSON round trip", roundTrip, roundTrip ? "same head after writing and reading" : "head changed");

        var trusted = new[] { key.PublicKey };
        foreach ((string what, VerifyOptions o) in new[]
        {
            ("verify, chain and seal only", new VerifyOptions(trusted, Replay: ReplayMode.None)),
            ($"verify, full replay on {paths[^1]}", new VerifyOptions(trusted, model, ReplayMode.Full, Path: paths[^1])),
            ("verify, full replay on Scalar, one token at a time", new VerifyOptions(trusted, model, ReplayMode.Full, PrefillChunk: 1)),
            ($"verify, full replay on {paths[^1]}, 4 threads, batches of 7", new VerifyOptions(trusted, model, ReplayMode.Full, Path: paths[^1], MaxThreads: 4, PrefillChunk: 7)),
            ("verify, steps 0, middle and last", new VerifyOptions(trusted, model, ReplayMode.Steps,
                [0, reference.Steps.Count / 2, reference.Steps.Count - 1], paths[^1])),
        })
        {
            VerifyResult v = Verifier.Verify(read, o);
            yield return new($"{label}: {what}", v.Passed, v.Passed ? "PASS" : $"failed: {v.FirstFailure!.Name}: {v.FirstFailure.Detail}");
        }
    }

    /// <summary>
    /// Tampers with a sealed receipt in every way the format must catch and checks that verification fails each time,
    /// including a false receipt that the trusted key itself signed (only replay can catch that).
    /// </summary>
    public static IEnumerable<Gate3Result> Tampered(string label, ReceiptChain honest, ReceiptModel model, ReceiptSigningKey key)
    {
        var other = ReceiptSigningKey.Generate();
        var trusted = new[] { key.PublicKey };
        SealedReceipt good = key.Seal(honest);
        ReceiptHeader h = honest.Header;
        int mid = honest.Steps.Count / 2;
        ReceiptStep[] Steps() => [.. honest.Steps];
        ReceiptChain With(ReceiptStep[] steps, ReceiptEnd? end = null, ReceiptHeader? header = null) => new(header ?? h, steps, end ?? honest.End);

        // A different token at step `mid`, with the chain rebuilt so it is internally consistent.
        ReceiptStep[] changedToken = Steps();
        changedToken[mid] = changedToken[mid] with { Token = (changedToken[mid].Token + 1) % model.Model.Config.VocabSize };
        if (mid + 1 < changedToken.Length) changedToken[mid + 1] = changedToken[mid + 1] with { InputToken = changedToken[mid].Token };
        ReceiptStep[] changedLogits = Steps();
        changedLogits[mid] = changedLogits[mid] with { LogitsSha256 = SHA256.HashData(changedLogits[mid].LogitsSha256) };
        ReceiptStep[] dropped = Steps()[..^1];
        ReceiptStep[] swapped = Steps();
        (swapped[0], swapped[1]) = (swapped[1] with { Index = 0, Position = swapped[0].Position }, swapped[0] with { Index = 1, Position = swapped[1].Position });

        // A lie that is honest everywhere else: every step after the false token is computed from it, as a real run would go on.
        ReceiptChain wentOn = Forge(model, honest, mid, changedToken[mid].Token);

        // A receipt that names other settings, with the arithmetic name that goes with them.
        SealedReceipt Resettle(ModelSettings s) => key.Seal(With(Steps(), header: h with { Settings = s, Arithmetic = s.Arithmetic }));
        string[] otherArithmetics = [.. new[] { ModelSettings.Int1, ModelSettings.Int2, ModelSettings.Int3 }.Where(a => a != h.Arithmetic)];
        ModelSettings otherSettings = h.Settings == ModelSettings.Llama2C ? SyntheticSettingsCheck.Settings : ModelSettings.Llama2C;

        // Everything a run with the other activation rounding would write in the header, over this run's steps.
        ReceiptModel otherBits = model.WithActivationBits(24 - h.Settings.ActivationBits);
        ModelSettings otherRounding = otherBits.Model.Config.Settings;
        SealedReceipt relabelled = key.Seal(With(Steps(), header: h with { Settings = otherRounding, Arithmetic = otherRounding.Arithmetic, QuantizedSha256 = otherBits.QuantizedSha256 }));

        var cases = new List<(string Name, SealedReceipt Receipt, VerifyOptions Options)>
        {
            ("token changed, seal left as it was", good with { Chain = With(changedToken) }, Full()),
            ("token changed and resealed by an untrusted key", other.Seal(With(changedToken)), Full()),
            ("token changed and resealed by the trusted key (a lying signer)", key.Seal(With(changedToken)), Full()),
            ("token changed, trusted reseal, only that step rechecked", key.Seal(With(changedToken)), Spot(mid)),
            ("token changed and every later step computed from it, trusted reseal", key.Seal(wentOn), Full()),
            ("token changed and every later step computed from it, trusted reseal, one token at a time", key.Seal(wentOn), Full() with { PrefillChunk = 1 }),
            ("token changed and every later step computed from it, trusted reseal, only that step rechecked", key.Seal(wentOn), Spot(mid)),
            ("logits hash changed, trusted reseal", key.Seal(With(changedLogits)), Full()),
            ("logits hash changed, trusted reseal, only that step rechecked", key.Seal(With(changedLogits)), Spot(mid)),
            ("last step dropped, trusted reseal", key.Seal(With(dropped, new ReceiptEnd(dropped.Length, honest.End.Reason))), Full()),
            ("last step dropped, end count left, trusted reseal", key.Seal(With(dropped)), None()),
            ("first two steps swapped, trusted reseal", key.Seal(With(swapped)), None()),
            ("seed changed, trusted reseal", key.Seal(With(Steps(), header: h with { Seed = h.Seed + 1, TemperatureQ16 = h.TemperatureQ16 == 0 ? FixedPoint.One : h.TemperatureQ16 })), Full()),
            ("model hash changed, trusted reseal", key.Seal(With(Steps(), header: h with { ModelSha256 = SHA256.HashData(h.ModelSha256) })), Full()),
            ("arithmetic name changed, trusted reseal", key.Seal(With(Steps(), header: h with { Arithmetic = "dotproof-int/0" })), None()),
            ($"{otherArithmetics[0]} as the arithmetic's name, trusted reseal", key.Seal(With(Steps(), header: h with { Arithmetic = otherArithmetics[0] })), None()),
            ($"{otherArithmetics[1]} as the arithmetic's name, trusted reseal", key.Seal(With(Steps(), header: h with { Arithmetic = otherArithmetics[1] })), None()),
            ("the other activation rounding, trusted reseal", Resettle(otherRounding), Full()),
            ("the other activation rounding and its model hash, trusted reseal, replayed in that rounding", relabelled, Full() with { Model = otherBits }),
            ("the other activation rounding and its model hash, trusted reseal, only one step rechecked in that rounding", relabelled, Spot(mid) with { Model = otherBits }),
            ("another rotary base, trusted reseal", Resettle(h.Settings with { RopeBase = h.Settings.RopeBase + 1 }), Full()),
            ("the other pair layout, trusted reseal", Resettle(h.Settings with { RopeLayout = 1 - h.Settings.RopeLayout }), Full()),
            ("another norm epsilon, trusted reseal", Resettle(h.Settings with { NormEpsilonQ32 = h.Settings.NormEpsilonQ32 + 1 }), Full()),
            ("another norm epsilon, trusted reseal, only one step rechecked", Resettle(h.Settings with { NormEpsilonQ32 = h.Settings.NormEpsilonQ32 + 1 }), Spot(mid)),
            ("query and key norms claimed or denied, trusted reseal", Resettle(h.Settings with { QkNorm = !h.Settings.QkNorm }), Full()),
            ("settings of the other version, trusted reseal", Resettle(otherSettings), Full()),
            ("stop tokens changed, seal left as it was", good with { Chain = With(Steps(), header: h with { StopTokens = [.. h.StopTokens, 499] }) }, None()),
            ("a stop token the run went past, trusted reseal", key.Seal(With(Steps(), header: h with { StopTokens = StopTokens.Normalize([.. h.StopTokens, honest.Steps[mid].Token]) })), None()),
            ("stop tokens out of order, trusted reseal", key.Seal(With(Steps(), header: h with { StopTokens = [499, 498] })), None()),
            ("the other format's name for stopping at a token, trusted reseal", key.Seal(With(Steps()[..1], new ReceiptEnd(1, h.Version == 1 ? StopReason.StopToken : StopReason.Bos),
                h with { StopTokens = h.Version == 1 && honest.Steps[0].Token != Tokenizer.Bos ? [] : [honest.Steps[0].Token] })), None()),
            ("stop reason changed, trusted reseal", key.Seal(With(Steps(), honest.End with { Reason = honest.End.Reason == StopReason.ContextFull ? StopReason.TokenLimit : StopReason.ContextFull })), None()),
            ("valid seal by an untrusted key", other.Seal(honest), None()),
            ("ML-DSA-65 signature removed", good with { Seal = good.Seal with { MlDsa65Signature = [] } }, None()),
            ("Ed25519 signature removed", good with { Seal = good.Seal with { Ed25519Signature = [] } }, None()),
            ("ML-DSA-65 signature from another receipt", good with { Seal = good.Seal with { MlDsa65Signature = key.Seal(With(changedToken)).Seal.MlDsa65Signature } }, None()),
            ("Ed25519 signature from another receipt", good with { Seal = good.Seal with { Ed25519Signature = key.Seal(With(changedToken)).Seal.Ed25519Signature } }, None()),
            ("ML-DSA-65 signature with one bit flipped", good with { Seal = good.Seal with { MlDsa65Signature = Flip(good.Seal.MlDsa65Signature, 1000) } }, None()),
            ("Ed25519 signature with one bit flipped", good with { Seal = good.Seal with { Ed25519Signature = Flip(good.Seal.Ed25519Signature, 40) } }, None()),
            ("trusted ML-DSA-65 key paired with another Ed25519 key", good with { Seal = good.Seal with { PublicKey = new ReceiptPublicKey(key.PublicKey.MlDsa65, other.PublicKey.Ed25519) } }, None()),
        };
        foreach ((string name, SealedReceipt r, VerifyOptions o) in cases)
        {
            VerifyResult v = Verifier.Verify(r, o);
            yield return new($"{label}: rejects {name}", !v.Passed, v.Passed ? "ACCEPTED" : $"rejected by {v.FirstFailure!.Name}: {v.FirstFailure.Detail}");
        }

        // Edits to the file itself, without recomputing the stored hashes.
        string json = ReceiptFile.Write(good);
        string format = ReceiptFormat.Name(h.Version), otherFormat = ReceiptFormat.Name(3 - h.Version);
        string firstLogits = Convert.ToHexStringLower(honest.Steps[0].LogitsSha256);
        foreach ((string name, string edited) in new[]
        {
            ("stored hash left stale after editing a logits hash", json.Replace(firstLogits, Convert.ToHexStringLower(SHA256.HashData(honest.Steps[0].LogitsSha256)))),
            ("unknown field added", json.Replace("\"format\":", "\"comment\": \"x\", \"format\":")),
            ("unknown format", json.Replace(format, "dotproof-receipt/9")),
            ("the other format's name", json.Replace(format, otherFormat)),
            ("a field of the other format added", h.Version == 1
                ? json.Replace("\"max_new_tokens\":", "\"stop_tokens\": [1], \"max_new_tokens\":")
                : json.Replace("\"max_new_tokens\":", "\"stop_at_bos\": true, \"max_new_tokens\":")),
        })
        {
            bool rejected = edited != json && Throws(() => ReceiptFile.Read(edited));
            yield return new($"{label}: file with {name}", rejected, rejected ? "rejected when read" : "ACCEPTED");
        }

        VerifyOptions Full() => new(trusted, model, ReplayMode.Full);
        VerifyOptions Spot(int step) => new(trusted, model, ReplayMode.Steps, [step]);
        VerifyOptions None() => new(trusted, Replay: ReplayMode.None);
    }

    /// <summary>
    /// The receipt a lying signer would write by taking <paramref name="token"/> at step <paramref name="at"/> instead of
    /// the model's pick and then running on honestly from it. Its structure is that of a real run, and only step
    /// <paramref name="at"/> is false.
    /// </summary>
    public static ReceiptChain Forge(ReceiptModel model, ReceiptChain honest, int at, int token)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(honest);
        ReceiptHeader h = honest.Header;
        ModelConfig c = model.Model.Config;
        var transformer = new Transformer(model.Model, Int8MatMul.SupportedPaths().Last());
        var sampler = new Sampler(h.TemperatureQ16, h.Seed);
        var logits = new int[c.VocabSize];
        var tokens = new List<int>();
        var hashes = new List<byte[]>();
        transformer.Forward(h.PromptTokens, 0, logits);
        while (true)
        {
            hashes.Add(Recorder.LogitsSha256(logits));
            int pick = sampler.Next(logits);
            tokens.Add(tokens.Count == at ? token : pick);
            int position = h.PromptTokens.Length + tokens.Count - 1;
            if (h.StopTokens.Contains(tokens[^1]) || tokens.Count >= h.MaxNewTokens || position >= c.SeqLen) break;
            transformer.Forward([tokens[^1]], position, logits);
        }
        return Recorder.Build(h, tokens, hashes, c.SeqLen);
    }

    private static byte[] Flip(byte[] b, int index)
    {
        byte[] c = [.. b];
        c[index] ^= 1;
        return c;
    }

    private static bool Throws(Action a)
    {
        try { a(); return false; }
        catch (InvalidDataException) { return true; }
        catch (ArgumentException) { return true; }
    }
}
