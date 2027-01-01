using System.Security.Cryptography;
using DotProof.Kernels;
using DotProof.Model;

namespace DotProof.Receipts;

/// <summary>What to check a receipt for vectors against.</summary>
/// <param name="Trusted">The public keys whose seals are accepted.</param>
/// <param name="Vectors">
/// The vectors to check: all of the receipt's, in its order. They are read once. Without them, only the receipt itself is checked, which
/// says nothing about any vectors you hold.
/// </param>
/// <param name="Texts">The texts: all of the receipt's, in its order. A replay needs them, with the tokens of those it recomputes.</param>
/// <param name="Model">The model to replay with; needed unless <paramref name="Replay"/> is <see cref="ReplayMode.None"/>.</param>
/// <param name="Replay">How many vectors to recompute: none, those in <paramref name="Chosen"/> (<see cref="ReplayMode.Steps"/>) or all.</param>
/// <param name="Chosen">With <see cref="ReplayMode.Steps"/>: which vectors to recompute, counted from 0.</param>
/// <param name="Path">The CPU path to replay on. Every path gives the same bits, so this only changes speed.</param>
public sealed record VectorVerifyOptions(
    IReadOnlyList<ReceiptPublicKey> Trusted,
    IEnumerable<TextVector>? Vectors = null,
    IReadOnlyList<VectorText>? Texts = null,
    ReceiptModel? Model = null,
    ReplayMode Replay = ReplayMode.Full,
    IReadOnlyList<int>? Chosen = null,
    IsaPath Path = IsaPath.Scalar,
    int MaxThreads = 1);

/// <summary>
/// Checks a sealed receipt for vectors: the seal, that given vectors and texts are the receipt's, and (optionally) that the model gives
/// the same vectors on this machine. Messages count texts from 1, because an id from a file may hold anything.
/// </summary>
public static class VectorVerifier
{
    /// <summary>Runs the checks the options ask for. The model only runs if every check before that passed.</summary>
    public static VerifyResult Verify(SealedVectorReceipt receipt, VectorVerifyOptions options)
    {
        ArgumentNullException.ThrowIfNull(receipt);
        ArgumentNullException.ThrowIfNull(options);
        VectorReceipt r = receipt.Receipt;
        byte[] hash;
        try { hash = VectorReceiptFormat.Hash(r); }
        catch (ArgumentException e) { return new([new VerifyCheck("receipt", false, e.Message)]); }
        List<VerifyCheck> checks = receipt.Seal.Check(SealDomain.VectorReceipt, hash, options.Trusted, "receipt");
        void Add(string name, string? problem, string passed) => checks.Add(new VerifyCheck(name, problem is null, problem ?? passed));

        if (options.Vectors is not null) Add("vectors", VectorProblem(r, options.Vectors), $"all {r.Texts.Count} vectors are the receipt's");
        if (options.Texts is not null) Add("texts", TextProblem(r, options.Texts), $"all {r.Texts.Count} texts are the receipt's");
        if (options.Replay != ReplayMode.None && checks.All(c => c.Passed))
        {
            try { Replay(r, options, Add); }
            catch (TileException e) { Add("replay", e.Message, ""); }
        }
        return new VerifyResult(checks);
    }

    private static string? VectorProblem(VectorReceipt r, IEnumerable<TextVector> vectors)
    {
        int i = 0;
        foreach (TextVector v in vectors)
        {
            if (i == r.Texts.Count) return $"there are more vectors than the {i} in the receipt";
            VectorEntry e = r.Texts[i++];
            if (v.Id != e.Id) return $"vector {i} has another id than in the receipt";
            if (v.Tokens != e.Tokens) return $"vector {i} says it is from {v.Tokens} tokens; the receipt says {e.Tokens}";
            if (v.Vector.Length != r.Dimensions) return $"vector {i} has {v.Vector.Length} numbers; the receipt says {r.Dimensions}";
            if (!Eq(VectorReceiptFormat.NumbersSha256(v.Vector), e.VectorSha256)) return $"vector {i} differs from the receipt's";
        }
        return i == r.Texts.Count ? null : $"there are {i} vectors; the receipt has {r.Texts.Count}";
    }

    private static string? TextProblem(VectorReceipt r, IReadOnlyList<VectorText> texts)
    {
        if (texts.Count != r.Texts.Count) return $"there are {texts.Count} texts; the receipt has {r.Texts.Count}";
        for (int i = 0; i < texts.Count; i++)
        {
            if (texts[i].Id != r.Texts[i].Id) return $"text {i + 1} has another id than in the receipt";
            byte[] hash;
            try { hash = VectorReceiptFormat.TextSha256(texts[i].Text); }
            catch (ArgumentException) { return $"text {i + 1} isn't valid Unicode"; }
            if (!Eq(hash, r.Texts[i].TextSha256)) return $"text {i + 1} differs from the receipt's";
        }
        return null;
    }

    private static void Replay(VectorReceipt r, VectorVerifyOptions o, Action<string, string?, string> add)
    {
        if (o.Model is not ReceiptModel model) { add("model files", "replay needs the model the receipt names, and none was given", ""); return; }
        if (o.Texts is not { } texts) { add("texts", "replay needs the texts, and none were given", ""); return; }
        ModelConfig config = model.Model.Config;
        int[] chosen = o.Replay == ReplayMode.Full ? [.. Enumerable.Range(0, r.Texts.Count)] : [.. (o.Chosen ?? []).Distinct().Order()];

        // Each of these depends on the ones before it, so the first problem ends the check.
        bool Ok(string name, string? problem, string passed)
        {
            add(name, problem, passed);
            return problem is null;
        }
        if (!Ok("model files", Eq(model.ModelSha256, r.ModelSha256) && Eq(model.TokenizerSha256, r.TokenizerSha256) ? null : "the checkpoint or tokenizer given differs from the receipt's",
            "checkpoint and tokenizer SHA-256 match")) return;
        if (!Ok("model settings", config.Settings == r.Settings ? null
            : $"the receipt says {r.Arithmetic}, {Verifier.Describe(r.Settings)}; the model given is {config.Settings.Arithmetic}, {Verifier.Describe(config.Settings)}",
            $"{r.Arithmetic}, {Verifier.Describe(r.Settings)}")) return;
        if (!Ok("integer model", Eq(model.QuantizedSha256, r.QuantizedSha256) ? null : "the model given has different integer weights from the receipt's", "quantized weights match")) return;
        if (!Ok("vector size", config.Dim == r.Dimensions ? null : $"the receipt says {r.Dimensions} numbers; this model gives {config.Dim}", $"{r.Dimensions} numbers")) return;
        if (!Ok("chosen texts", chosen.Length == 0 ? "no vectors were chosen to recompute"
            : chosen[0] < 0 || chosen[^1] >= r.Texts.Count ? $"the receipt has {r.Texts.Count} texts, counted from 0" : null, $"{chosen.Length} of {r.Texts.Count}")) return;
        if (!Ok("tokens", TokenProblem(r, texts, chosen, config), "the texts give the receipt's tokens")) return;

        bool[] same = new bool[chosen.Length];
        Embedder.EmbedAll(model.Model, [.. chosen.Select(i => texts[i].Tokens!)],
            (n, vector) => same[n] = Eq(VectorReceiptFormat.NumbersSha256(vector), r.Texts[chosen[n]].VectorSha256), o.Path, o.MaxThreads);
        int wrong = same.Count(s => !s);
        add("replay", wrong == 0 ? null : $"{wrong} of {chosen.Length} recomputed vector(s) differ from the receipt's; the first is vector {chosen[Array.IndexOf(same, false)] + 1}",
            $"{chosen.Length} of {r.Texts.Count} vectors recomputed on {o.Path}: the same numbers");
    }

    private static string? TokenProblem(VectorReceipt r, IReadOnlyList<VectorText> texts, int[] chosen, ModelConfig config)
    {
        foreach (int i in chosen)
        {
            if (texts[i].Tokens is not { } tokens) return $"text {i + 1} was given without its tokens";
            if (tokens.Length != r.Texts[i].Tokens || !Eq(VectorReceiptFormat.NumbersSha256(tokens), r.Texts[i].TokensSha256)) return $"text {i + 1} gives other tokens than the receipt's";
            if (tokens.Length > config.SeqLen) return $"text {i + 1} has {tokens.Length} tokens; the model's context is {config.SeqLen}";
            if (tokens.Any(t => t < 0 || t >= config.VocabSize)) return $"text {i + 1} has a token outside the vocabulary of {config.VocabSize}";
        }
        return null;
    }

    private static bool Eq(byte[] a, byte[] b) => CryptographicOperations.FixedTimeEquals(a, b);
}
