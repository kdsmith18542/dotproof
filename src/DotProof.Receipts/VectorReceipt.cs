using System.Security.Cryptography;
using System.Text;
using DotProof.Model;

namespace DotProof.Receipts;

/// <summary>A text to make a vector of, or to check one against.</summary>
/// <param name="Id">What the text is called; different for every text of a receipt.</param>
/// <param name="Tokens">
/// The text's tokens as the model gets them, cut as <see cref="Embedder.Cut"/> does if there is a limit. Null if they aren't known, which
/// is enough to check the text alone. To check a receipt, encode the text yourself: nothing else ties these tokens to it.
/// </param>
public sealed record VectorText(string Id, string Text, int[]? Tokens = null);

/// <summary>A text's vector, as <see cref="Embedder.Embed"/> gives it.</summary>
/// <param name="Tokens">How many tokens the vector was made from.</param>
public sealed record TextVector(string Id, int Tokens, int[] Vector);

/// <summary>What a receipt says about one text.</summary>
/// <param name="TextSha256">SHA-256 of the whole text in UTF-8, also if it was cut.</param>
/// <param name="Tokens">How many tokens the model got.</param>
/// <param name="TokensSha256">SHA-256 of those tokens, each a little-endian int32.</param>
/// <param name="VectorSha256">SHA-256 of the vector's numbers, each a little-endian int32.</param>
public sealed record VectorEntry(string Id, byte[] TextSha256, int Tokens, byte[] TokensSha256, byte[] VectorSha256);

/// <summary>
/// States which vectors a model gave for a list of texts. It holds hashes, not the texts or the vectors. Integer arithmetic makes the
/// vectors the same on every machine, so anyone with the texts and the model files can recompute them.
/// </summary>
/// <param name="Arithmetic">The integer arithmetic used (<see cref="ModelSettings.Arithmetic"/>).</param>
/// <param name="ModelSha256">SHA-256 of the checkpoint file, or <see cref="ShardedSafetensors.Sha256"/> for several.</param>
/// <param name="TokenizerSha256">SHA-256 of the tokenizer file.</param>
/// <param name="QuantizedSha256">SHA-256 of the integer model built from the checkpoint.</param>
/// <param name="MaxTokens">Longer texts were cut to this many tokens; 0 if there was no limit.</param>
/// <param name="Dimensions">How many numbers each vector has.</param>
/// <param name="Texts">The texts, in the order of the vectors.</param>
public sealed record VectorReceipt(
    string Arithmetic,
    byte[] ModelSha256,
    byte[] TokenizerSha256,
    byte[] QuantizedSha256,
    ModelSettings Settings,
    int MaxTokens,
    int Dimensions,
    IReadOnlyList<VectorEntry> Texts)
{
    /// <summary>The receipt for <paramref name="vectors"/> that <paramref name="model"/> gave for <paramref name="texts"/>, which need their tokens.</summary>
    public static VectorReceipt Of(ReceiptModel model, int maxTokens, IReadOnlyList<VectorText> texts, IReadOnlyList<int[]> vectors)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(texts);
        ArgumentNullException.ThrowIfNull(vectors);
        if (texts.Count != vectors.Count) throw new ArgumentException($"{vectors.Count} vectors for {texts.Count} texts.", nameof(vectors));
        ModelConfig c = model.Model.Config;
        if (vectors.Any(v => v.Length != c.Dim)) throw new ArgumentException($"A vector of this model has {c.Dim} numbers.", nameof(vectors));
        return new(c.Settings.Arithmetic, model.ModelSha256, model.TokenizerSha256, model.QuantizedSha256, c.Settings, maxTokens, c.Dim,
            [.. texts.Select((t, i) =>
            {
                int[] tokens = t.Tokens ?? throw new ArgumentException("A receipt needs every text's tokens.", nameof(texts));
                return new VectorEntry(t.Id, VectorReceiptFormat.TextSha256(t.Text), tokens.Length, VectorReceiptFormat.NumbersSha256(tokens), VectorReceiptFormat.NumbersSha256(vectors[i]));
            })]);
    }
}

/// <summary>A receipt for vectors with its seal: the signer's public key and both signatures.</summary>
public sealed record SealedVectorReceipt(VectorReceipt Receipt, ReceiptSeal Seal);

/// <summary>
/// The format of receipts for vectors. They are sealed with the same keys as receipts for runs, but over another tag and ML-DSA-65
/// context, so neither seal can be passed off as the other.
/// </summary>
public static class VectorReceiptFormat
{
    public const string Format = "dotproof-vector-receipt/1";

    internal const string BodyTag = "dotproof/vector-receipt/1/body";
    internal const string SealTag = "dotproof/vector-receipt/1/seal";
    internal static readonly byte[] MlDsaContext = "dotproof-vector-receipt/1"u8.ToArray();

    // Half of a surrogate pair has no UTF-8. Replacing it would give different texts the same hash.
    private static readonly UTF8Encoding Utf8 = new(false, throwOnInvalidBytes: true);

    /// <summary>The hash that the seal signs. Throws <see cref="ArgumentException"/> if the receipt breaks a rule of the format.</summary>
    public static byte[] Hash(VectorReceipt receipt)
    {
        ArgumentNullException.ThrowIfNull(receipt);
        if (Problem(receipt) is string problem) throw new ArgumentException(problem, nameof(receipt));
        Canonical c = new Canonical(BodyTag).Text(receipt.Arithmetic)
            .Digest(receipt.ModelSha256).Digest(receipt.TokenizerSha256).Digest(receipt.QuantizedSha256)
            .Settings(receipt.Settings).I32(receipt.MaxTokens).I32(receipt.Dimensions).U32((uint)receipt.Texts.Count);
        foreach (VectorEntry e in receipt.Texts)
            c.Bytes(Utf8.GetBytes(e.Id)).Digest(e.TextSha256).I32(e.Tokens).Digest(e.TokensSha256).Digest(e.VectorSha256);
        return c.Sha256();
    }

    public static string HashHex(VectorReceipt receipt) => Convert.ToHexStringLower(Hash(receipt));

    /// <summary>SHA-256 of a text in UTF-8. Throws <see cref="ArgumentException"/> if it isn't valid Unicode.</summary>
    public static byte[] TextSha256(string text) => SHA256.HashData(Utf8.GetBytes(text));

    /// <summary>SHA-256 of numbers as little-endian int32, which is how receipts for runs hash logits.</summary>
    public static byte[] NumbersSha256(ReadOnlySpan<int> numbers) => Recorder.LogitsSha256(numbers);

    /// <summary>What rule of the format a receipt breaks, or null. It names texts by number, because an id from a file may hold anything.</summary>
    internal static string? Problem(VectorReceipt r)
    {
        if (r.Arithmetic is not (ModelSettings.Int1 or ModelSettings.Int2 or ModelSettings.Int3))
            return $"The arithmetic is none of {ModelSettings.Int1}, {ModelSettings.Int2} and {ModelSettings.Int3}.";
        if (r.Settings.Problem() is string settings) return $"Model settings: {settings}.";
        if (r.Settings.Arithmetic != r.Arithmetic) return $"The receipt says {r.Arithmetic}, but its settings ({Verifier.Describe(r.Settings)}) belong to {r.Settings.Arithmetic}.";
        if (r.MaxTokens < 0) return "The token limit is negative.";
        if (r.Dimensions < 1) return "The vectors have no numbers.";
        if (r.Texts.Count == 0) return "The receipt has no texts.";
        var ids = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < r.Texts.Count; i++)
        {
            VectorEntry e = r.Texts[i];
            if (!ids.Add(e.Id)) return $"Text {i + 1} has the id of an earlier one.";
            if (e.Tokens < 1) return $"Text {i + 1} has no tokens.";
            if (r.MaxTokens > 0 && e.Tokens > r.MaxTokens) return $"Text {i + 1} has {e.Tokens} tokens, more than the limit of {r.MaxTokens}.";
        }
        return null;
    }
}
