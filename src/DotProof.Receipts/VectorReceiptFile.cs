using System.Text.Json;
using System.Text.Json.Serialization;
using DotProof.Model;

namespace DotProof.Receipts;

/// <summary>Reads and writes receipts for vectors as JSON. Digests are lowercase hex, keys and signatures base64.</summary>
public static class VectorReceiptFile
{
    public static string Write(SealedVectorReceipt receipt)
    {
        ArgumentNullException.ThrowIfNull(receipt);
        VectorReceipt r = receipt.Receipt;
        ReceiptSeal s = receipt.Seal;
        return JsonSerializer.Serialize(new VectorReceiptDto(VectorReceiptFormat.Format, r.Arithmetic,
            ReceiptFile.Hex(r.ModelSha256), ReceiptFile.Hex(r.TokenizerSha256), ReceiptFile.Hex(r.QuantizedSha256),
            SettingsDto.Of(r.Settings), r.MaxTokens, r.Dimensions,
            [.. r.Texts.Select(e => new VectorEntryDto(e.Id, ReceiptFile.Hex(e.TextSha256), e.Tokens, ReceiptFile.Hex(e.TokensSha256), ReceiptFile.Hex(e.VectorSha256)))],
            new SealDto(s.PublicKey.KeyIdHex, Convert.ToBase64String(s.PublicKey.MlDsa65), Convert.ToBase64String(s.PublicKey.Ed25519),
                Convert.ToBase64String(s.MlDsa65Signature), Convert.ToBase64String(s.Ed25519Signature)),
            VectorReceiptFormat.HashHex(r)), VectorReceiptJson.Default.VectorReceiptDto);
    }

    /// <summary>
    /// Parses a receipt for vectors. Throws <see cref="InvalidDataException"/> if it is malformed, breaks a rule of the format or has a
    /// stored hash that differs from the one recomputed from its contents. Doesn't check the seal; <see cref="VectorVerifier"/> does.
    /// </summary>
    public static SealedVectorReceipt Read(string json)
    {
        VectorReceiptDto dto = ReceiptFile.Parse(json, VectorReceiptJson.Default.VectorReceiptDto, "Not a receipt for vectors", "Empty receipt.");
        if (dto.Format != VectorReceiptFormat.Format) throw new InvalidDataException($"Unknown format {ReceiptFile.Short(dto.Format) ?? "(none)"} for a receipt for vectors.");
        string arithmetic = Need(dto.Arithmetic, "arithmetic");
        var receipt = new VectorReceipt(arithmetic, Digest(dto.ModelSha256, "model_sha256"), Digest(dto.TokenizerSha256, "tokenizer_sha256"),
            Digest(dto.QuantizedSha256, "quantized_sha256"), Need(dto.Settings, "settings").Read(arithmetic), Need(dto.MaxTokens, "max_tokens"), Need(dto.Dimensions, "dimensions"),
            [.. Need(dto.Texts, "texts").Select(t => Need(t, "item in texts")).Select(t => new VectorEntry(Need(t.Id, "text id"), Digest(t.TextSha256, "text_sha256"),
                Need(t.Tokens, "number of tokens"), Digest(t.TokensSha256, "tokens_sha256"), Digest(t.VectorSha256, "vector_sha256")))]);
        string hash;
        try { hash = VectorReceiptFormat.HashHex(receipt); }
        catch (ArgumentException e) { throw new InvalidDataException(VectorReceiptFormat.Problem(receipt) ?? "An id isn't valid Unicode.", e); }
        if (!string.Equals(Need(dto.ReceiptSha256, "receipt_sha256"), hash, StringComparison.Ordinal))
            throw new InvalidDataException("The stored receipt_sha256 differs from the receipt's contents.");

        SealDto sd = Need(dto.Seal, "seal");
        ReceiptPublicKey key = ReceiptFile.PublicKeyOf(Base64(sd.MlDsa65PublicKey, "ml_dsa_65_public_key"), Base64(sd.Ed25519PublicKey, "ed25519_public_key"));
        if (!string.Equals(Need(sd.KeyId, "key_id"), key.KeyIdHex, StringComparison.Ordinal)) throw new InvalidDataException("The seal's key_id differs from its public keys.");
        byte[] mlDsa = Base64(sd.MlDsa65Signature, "ml_dsa_65_signature"), ed = Base64(sd.Ed25519Signature, "ed25519_signature");
        if (mlDsa.Length != ReceiptSeal.MlDsa65SignatureSize)
            throw new InvalidDataException($"The seal's ML-DSA-65 signature is {mlDsa.Length} bytes; it must be {ReceiptSeal.MlDsa65SignatureSize}.");
        if (ed.Length != ReceiptSeal.Ed25519SignatureSize)
            throw new InvalidDataException($"The seal's Ed25519 signature is {ed.Length} bytes; it must be {ReceiptSeal.Ed25519SignatureSize}.");
        return new(receipt, new ReceiptSeal(key, mlDsa, ed));
    }

    private static T Need<T>(T? value, string name) where T : class => value ?? throw new InvalidDataException($"The receipt has no {name}.");
    private static int Need(int? value, string name) => value ?? throw new InvalidDataException($"The receipt has no {name}.");
    private static byte[] Digest(string? s, string name) => ReceiptFile.Digest(s, name);
    private static byte[] Base64(string? s, string name) => ReceiptFile.Base64(s, name);
}

internal sealed record VectorReceiptDto(
    [property: JsonPropertyName("format")] string? Format,
    [property: JsonPropertyName("arithmetic")] string? Arithmetic,
    [property: JsonPropertyName("model_sha256")] string? ModelSha256,
    [property: JsonPropertyName("tokenizer_sha256")] string? TokenizerSha256,
    [property: JsonPropertyName("quantized_sha256")] string? QuantizedSha256,
    [property: JsonPropertyName("settings")] SettingsDto? Settings,
    [property: JsonPropertyName("max_tokens")] int? MaxTokens,
    [property: JsonPropertyName("dimensions")] int? Dimensions,
    [property: JsonPropertyName("texts")] VectorEntryDto?[]? Texts,
    [property: JsonPropertyName("seal")] SealDto? Seal,
    [property: JsonPropertyName("receipt_sha256")] string? ReceiptSha256);

internal sealed record VectorEntryDto(
    [property: JsonPropertyName("id")] string? Id,
    [property: JsonPropertyName("text_sha256")] string? TextSha256,
    [property: JsonPropertyName("tokens")] int? Tokens,
    [property: JsonPropertyName("tokens_sha256")] string? TokensSha256,
    [property: JsonPropertyName("vector_sha256")] string? VectorSha256);

// Unknown and repeated fields are refused, as in receipts for runs.
[JsonSourceGenerationOptions(WriteIndented = true, UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow, AllowDuplicateProperties = false)]
[JsonSerializable(typeof(VectorReceiptDto))]
internal sealed partial class VectorReceiptJson : JsonSerializerContext;
