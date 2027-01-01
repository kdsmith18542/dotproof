using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.Json.Serialization.Metadata;
using DotProof.Kernels;
using DotProof.Model;

namespace DotProof.Receipts;

/// <summary>
/// Reads and writes receipts and keys as JSON. Digests are lowercase hex, keys and signatures base64. Each record
/// also carries its hash for people reading the file; a verifier recomputes every hash and rejects a file whose
/// stored hashes differ, so the stored ones are never trusted. A field that is unknown or there twice is refused.
/// </summary>
public static class ReceiptFile
{
    public const string PublicKeyFormat = "dotproof-public-key/1";
    public const string SigningKeyFormat = "dotproof-signing-key/1";
    public const string EncryptedSigningKeyFormat = "dotproof-signing-key-encrypted/1";

    private const string SigningKeyKdf = "PBKDF2-HMAC-SHA256";
    private const int SigningKeySaltSize = 32;
    private const int SigningKeyNonceSize = 12;
    private const int SigningKeyTagSize = 16;
    private const int SigningKeyDerivedKeySize = 32;
    private const int SigningKeyDefaultIterations = 600_000;
    private const int SigningKeyMaxIterations = 5_000_000;

    public static string Write(SealedReceipt receipt)
    {
        ReceiptChain c = receipt.Chain;
        IReadOnlyList<byte[]> hashes = c.RecordHashes();
        ReceiptHeader h = c.Header;
        bool v1 = h.Version == 1;
        var dto = new ReceiptDto(
            ReceiptFormat.Name(h.Version),
            new HeaderDto(h.Arithmetic, Hex(h.ModelSha256), Hex(h.TokenizerSha256), Hex(h.QuantizedSha256),
                v1 ? null : SettingsDto.Of(h.Settings), h.TemperatureQ16, h.Seed.ToString(CultureInfo.InvariantCulture),
                v1 ? h.StopTokens.Count > 0 : null, v1 ? null : [.. h.StopTokens], h.MaxNewTokens, h.PromptTokens, Hex(hashes[0])),
            [.. c.Steps.Select((s, i) => new StepDto(s.Index, s.Position, s.InputToken, Hex(s.LogitsSha256), s.Token, Hex(hashes[i + 1])))],
            new EndDto(c.End.StepCount, ReasonName(c.End.Reason), Hex(hashes[^1])),
            new SealDto(receipt.Seal.PublicKey.KeyIdHex,
                Convert.ToBase64String(receipt.Seal.PublicKey.MlDsa65), Convert.ToBase64String(receipt.Seal.PublicKey.Ed25519),
                Convert.ToBase64String(receipt.Seal.MlDsa65Signature), Convert.ToBase64String(receipt.Seal.Ed25519Signature)));
        return JsonSerializer.Serialize(dto, ReceiptJson.Default.ReceiptDto);
    }

    /// <summary>
    /// Parses a receipt file. Throws <see cref="InvalidDataException"/> if it is malformed or any stored hash differs
    /// from the hash recomputed from the fields. Doesn't check signatures; <see cref="Verifier"/> does.
    /// </summary>
    public static SealedReceipt Read(string json)
    {
        ReceiptDto dto = Parse(json, ReceiptJson.Default.ReceiptDto, "Not a receipt", "Empty receipt.");
        if (dto.Format is not (ReceiptFormat.Format or ReceiptFormat.Format2)) throw new InvalidDataException($"Unknown receipt format {Short(dto.Format) ?? "(none)"}.");
        HeaderDto hd = Need(dto.Header, "header");
        // Each format has its own fields; one that belongs to the other format is an error, never ignored.
        ModelSettings settings;
        int[] stopTokens;
        if (dto.Format == ReceiptFormat.Format)
        {
            if (hd.Settings is not null || hd.StopTokens is not null) throw new InvalidDataException($"A {ReceiptFormat.Format} receipt has no settings or stop_tokens.");
            settings = ModelSettings.Llama2C;
            stopTokens = hd.StopAtBos ?? throw new InvalidDataException("The receipt has no stop_at_bos.") ? [.. StopTokens.Llama2C] : [];
        }
        else
        {
            if (hd.StopAtBos is not null) throw new InvalidDataException($"A {ReceiptFormat.Format2} receipt has stop_tokens, not stop_at_bos.");
            settings = Need(hd.Settings, "settings").Read(Need(hd.Arithmetic, "arithmetic"));
            stopTokens = Need(hd.StopTokens, "stop_tokens");
        }
        if (!ulong.TryParse(Need(hd.Seed, "seed"), NumberStyles.None, CultureInfo.InvariantCulture, out ulong seed))
            throw new InvalidDataException("The seed is not a whole number.");
        var header = new ReceiptHeader(Need(hd.Arithmetic, "arithmetic"), Digest(hd.ModelSha256, "model_sha256"),
            Digest(hd.TokenizerSha256, "tokenizer_sha256"), Digest(hd.QuantizedSha256, "quantized_sha256"),
            settings, hd.TemperatureQ16, seed, stopTokens, hd.MaxNewTokens, Need(hd.PromptTokens, "prompt_tokens"));
        if (ReceiptFormat.Name(header.Version) != dto.Format)
            throw new InvalidDataException($"This run is written as {ReceiptFormat.Name(header.Version)}, not {dto.Format}.");
        StepDto[] stepDtos = [.. Need(dto.Steps, "steps").Select(s => Need(s, "step"))];
        var steps = stepDtos.Select(s => new ReceiptStep(s.Index, s.Position, s.InputToken, Digest(s.LogitsSha256, "logits_sha256"), s.Token)).ToArray();
        EndDto ed = Need(dto.End, "end");
        var chain = new ReceiptChain(header, steps, new ReceiptEnd(ed.Steps, ParseReason(Need(ed.StopReason, "stop_reason"))));

        IReadOnlyList<byte[]> hashes;
        try { hashes = chain.RecordHashes(); }
        catch (ArgumentException e) { throw new InvalidDataException($"The receipt can't be encoded: {e.Message}", e); }
        string[] stored = [Need(hd.Hash, "header hash"), .. stepDtos.Select(s => Need(s.Hash, "step hash")), Need(ed.Hash, "end hash")];
        for (int i = 0; i < hashes.Count; i++)
        {
            if (!string.Equals(stored[i], Hex(hashes[i]), StringComparison.Ordinal))
            {
                string which = i == 0 ? "header" : i == hashes.Count - 1 ? "end record" : $"step {i - 1}";
                throw new InvalidDataException($"The {which}'s stored hash differs from its contents.");
            }
        }

        SealDto sd = Need(dto.Seal, "seal");
        var key = PublicKeyOf(Base64(sd.MlDsa65PublicKey, "ml_dsa_65_public_key"), Base64(sd.Ed25519PublicKey, "ed25519_public_key"));
        if (!string.Equals(Need(sd.KeyId, "key_id"), key.KeyIdHex, StringComparison.Ordinal))
            throw new InvalidDataException("The seal's key_id differs from its public keys.");
        return new SealedReceipt(chain, new ReceiptSeal(key, Base64(sd.MlDsa65Signature, "ml_dsa_65_signature"), Base64(sd.Ed25519Signature, "ed25519_signature")));
    }

    public static string WritePublicKey(ReceiptPublicKey key) => JsonSerializer.Serialize(
        new PublicKeyDto(PublicKeyFormat, key.KeyIdHex, Convert.ToBase64String(key.MlDsa65), Convert.ToBase64String(key.Ed25519)),
        ReceiptJson.Default.PublicKeyDto);

    public static ReceiptPublicKey ReadPublicKey(string json)
    {
        PublicKeyDto dto = Parse(json, ReceiptJson.Default.PublicKeyDto, "Not a DotProof public key", "Empty key file.");
        if (dto.Format != PublicKeyFormat) throw new InvalidDataException($"Not a DotProof public key ({Short(dto.Format) ?? "no format"}).");
        var key = PublicKeyOf(Base64(dto.MlDsa65, "ml_dsa_65"), Base64(dto.Ed25519, "ed25519"));
        if (!string.Equals(Need(dto.KeyId, "key_id"), key.KeyIdHex, StringComparison.Ordinal))
            throw new InvalidDataException("The key file's key_id differs from its public keys.");
        return key;
    }

    public static string WriteSigningKey(ReceiptSigningKey key) => JsonSerializer.Serialize(
        new SigningKeyDto(SigningKeyFormat, key.PublicKey.KeyIdHex, Hex(key.MlDsa65Seed()), Hex(key.Ed25519Seed())),
        ReceiptJson.Default.SigningKeyDto);

    /// <summary>
    /// Writes a signing key encrypted under a password: PBKDF2-HMAC-SHA256 with a fresh random salt derives an
    /// AES-256 key, and AES-GCM encrypts the two seeds. The format, key id and every encryption parameter are in
    /// the file (none of them is secret); the key id is also the GCM associated data, so editing it fails too.
    /// </summary>
    public static string WriteSigningKey(ReceiptSigningKey key, string password) => WriteSigningKey(key, password,
        RandomNumberGenerator.GetBytes(SigningKeySaltSize), RandomNumberGenerator.GetBytes(SigningKeyNonceSize), SigningKeyDefaultIterations);

    internal static string WriteSigningKey(ReceiptSigningKey key, string password, byte[] salt, byte[] nonce, int iterations)
    {
        ArgumentException.ThrowIfNullOrEmpty(password);
        ArgumentOutOfRangeException.ThrowIfLessThan(iterations, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(iterations, SigningKeyMaxIterations);
        if (salt.Length < 16) throw new ArgumentException("The salt is too short.", nameof(salt));
        if (nonce.Length != SigningKeyNonceSize) throw new ArgumentException($"The nonce is {SigningKeyNonceSize} bytes.", nameof(nonce));
        byte[] plaintext = [.. key.MlDsa65Seed(), .. key.Ed25519Seed()];
        byte[] derivedKey = Rfc2898DeriveBytes.Pbkdf2(password, salt, iterations, HashAlgorithmName.SHA256, SigningKeyDerivedKeySize);
        byte[] ciphertext = new byte[plaintext.Length];
        byte[] tag = new byte[SigningKeyTagSize];
        try
        {
            using var aes = new AesGcm(derivedKey, SigningKeyTagSize);
            aes.Encrypt(nonce, plaintext, ciphertext, tag, SigningKeyAad(key.PublicKey.KeyIdHex));
        }
        finally
        {
            CryptographicOperations.ZeroMemory(derivedKey);
            CryptographicOperations.ZeroMemory(plaintext);
        }
        return JsonSerializer.Serialize(new EncryptedSigningKeyDto(EncryptedSigningKeyFormat, key.PublicKey.KeyIdHex, SigningKeyKdf, iterations,
            Convert.ToBase64String(salt), Convert.ToBase64String(nonce), Convert.ToBase64String(ciphertext), Convert.ToBase64String(tag)),
            ReceiptJson.Default.EncryptedSigningKeyDto);
    }

    /// <summary>
    /// Reads either signing-key format. An encrypted key needs its password; a plain key ignores one, so callers
    /// that take a password optionally (the command line's <c>--password-env</c>) need not know which format a file is.
    /// </summary>
    public static ReceiptSigningKey ReadSigningKey(string json, string? password = null)
    {
        if (SigningKeyFormatOf(json) == EncryptedSigningKeyFormat) return ReadEncryptedSigningKey(json, password);
        SigningKeyDto dto = Parse(json, ReceiptJson.Default.SigningKeyDto, "Not a DotProof signing key", "Empty key file.");
        if (dto.Format != SigningKeyFormat) throw new InvalidDataException($"Not a DotProof signing key ({Short(dto.Format) ?? "no format"}).");
        var key = new ReceiptSigningKey(Digest(dto.MlDsa65Seed, "ml_dsa_65_seed"), Digest(dto.Ed25519Seed, "ed25519_seed"));
        if (!string.Equals(Need(dto.KeyId, "key_id"), key.PublicKey.KeyIdHex, StringComparison.Ordinal))
            throw new InvalidDataException("The key file's key_id differs from its keys.");
        return key;
    }

    private static ReceiptSigningKey ReadEncryptedSigningKey(string json, string? password)
    {
        if (string.IsNullOrEmpty(password))
            throw new InvalidDataException($"This signing key is encrypted ({EncryptedSigningKeyFormat}); supply its password (on the command line, --password-env VAR).");
        EncryptedSigningKeyDto dto = Parse(json, ReceiptJson.Default.EncryptedSigningKeyDto, "Not a DotProof signing key", "Empty key file.");
        if (dto.Format != EncryptedSigningKeyFormat) throw new InvalidDataException($"Not a DotProof signing key ({Short(dto.Format) ?? "no format"}).");
        if (dto.Kdf != SigningKeyKdf) throw new InvalidDataException($"Unknown signing-key encryption {dto.Kdf ?? "(none)"}; expected {SigningKeyKdf}.");
        if (dto.Iterations is < 1 or > SigningKeyMaxIterations)
            throw new InvalidDataException($"The signing key's iteration count {dto.Iterations} is out of range.");
        string keyId = Need(dto.KeyId, "key_id");
        byte[] salt = Base64(dto.Salt, "salt");
        byte[] nonce = Base64(dto.Nonce, "nonce");
        byte[] ciphertext = Base64(dto.Ciphertext, "ciphertext");
        byte[] tag = Base64(dto.Tag, "tag");
        if (salt.Length < 16) throw new InvalidDataException("The signing key's salt is too short.");
        if (nonce.Length != SigningKeyNonceSize) throw new InvalidDataException($"The signing key's nonce is {nonce.Length} bytes; it must be {SigningKeyNonceSize}.");
        if (ciphertext.Length != 64) throw new InvalidDataException($"The encrypted seeds are {ciphertext.Length} bytes; they must be 64.");
        if (tag.Length != SigningKeyTagSize) throw new InvalidDataException($"The signing key's tag is {tag.Length} bytes; it must be {SigningKeyTagSize}.");

        byte[] derivedKey = Rfc2898DeriveBytes.Pbkdf2(password, salt, dto.Iterations, HashAlgorithmName.SHA256, SigningKeyDerivedKeySize);
        byte[] plaintext = new byte[64];
        try
        {
            using var aes = new AesGcm(derivedKey, SigningKeyTagSize);
            aes.Decrypt(nonce, ciphertext, tag, plaintext, SigningKeyAad(keyId));
        }
        catch (CryptographicException)
        {
            CryptographicOperations.ZeroMemory(plaintext);
            throw new InvalidDataException("This signing key can't be decrypted: the password is wrong or the file has been changed.");
        }
        finally
        {
            CryptographicOperations.ZeroMemory(derivedKey);
        }
        try
        {
            var key = new ReceiptSigningKey(plaintext[..32], plaintext[32..]);
            if (!string.Equals(keyId, key.PublicKey.KeyIdHex, StringComparison.Ordinal))
                throw new InvalidDataException("The decrypted keys' key_id differs from the file's.");
            return key;
        }
        finally
        {
            CryptographicOperations.ZeroMemory(plaintext);
        }
    }

    private static byte[] SigningKeyAad(string keyIdHex) => Encoding.UTF8.GetBytes($"{EncryptedSigningKeyFormat}|{keyIdHex}");

    private static string SigningKeyFormatOf(string json)
    {
        try
        {
            using JsonDocument doc = JsonDocument.Parse(json);
            return doc.RootElement.ValueKind == JsonValueKind.Object && doc.RootElement.TryGetProperty("format", out JsonElement format) && format.ValueKind == JsonValueKind.String
                ? format.GetString() ?? "" : "";
        }
        // InvalidOperationException: the text escapes half of a surrogate pair.
        catch (Exception e) when (e is JsonException or InvalidOperationException) { throw new InvalidDataException($"Not a DotProof signing key: {e.Message}", e); }
    }

    public static string WriteRotation(SealedRotation sealedRotation)
    {
        ArgumentNullException.ThrowIfNull(sealedRotation);
        KeyRotation r = sealedRotation.Rotation;
        var dto = new RotationDto(RotationFormat.Format, RotationKeyDtoOf(r.OldKey), RotationKeyDtoOf(r.NewKey),
            RotationSealDtoOf(sealedRotation.OldSeal), RotationSealDtoOf(sealedRotation.NewSeal), RotationFormat.HashHex(r));
        return JsonSerializer.Serialize(dto, ReceiptJson.Default.RotationDto);
    }

    /// <summary>
    /// Parses a rotation file. Throws <see cref="InvalidDataException"/> if it is malformed or its stored hash
    /// differs from the hash recomputed from the keys. Doesn't check the seals; <see cref="SealedRotation"/> and
    /// <see cref="KeyRotationVerifier"/> do.
    /// </summary>
    public static SealedRotation ReadRotation(string json)
    {
        RotationDto dto = Parse(json, ReceiptJson.Default.RotationDto, "Not a key rotation", "Empty rotation.");
        if (dto.Format != RotationFormat.Format) throw new InvalidDataException($"Unknown rotation format {Short(dto.Format) ?? "(none)"}.");
        var rotation = new KeyRotation(RotationKey(Need(dto.OldKey, "old_key"), "old_key"), RotationKey(Need(dto.NewKey, "new_key"), "new_key"));
        if (!string.Equals(Need(dto.RotationSha256, "rotation_sha256"), RotationFormat.HashHex(rotation), StringComparison.Ordinal))
            throw new InvalidDataException("The stored rotation_sha256 differs from the rotation's contents.");
        return new(rotation,
            RotationSeal(Need(dto.OldSeal, "old_seal"), rotation.OldKey, "old_seal"),
            RotationSeal(Need(dto.NewSeal, "new_seal"), rotation.NewKey, "new_seal"));
    }

    public static string WriteRevocation(SealedRevocation sealedRevocation)
    {
        ArgumentNullException.ThrowIfNull(sealedRevocation);
        KeyRevocation r = sealedRevocation.Revocation;
        ReceiptSeal s = sealedRevocation.Seal;
        var dto = new RevocationDto(RevocationFormat.Format, RotationKeyDtoOf(r.Issuer),
            [.. r.RevokedKeyIds.Select(Hex)],
            new SealDto(s.PublicKey.KeyIdHex, Convert.ToBase64String(s.PublicKey.MlDsa65), Convert.ToBase64String(s.PublicKey.Ed25519),
                Convert.ToBase64String(s.MlDsa65Signature), Convert.ToBase64String(s.Ed25519Signature)),
            RevocationFormat.HashHex(r));
        return JsonSerializer.Serialize(dto, ReceiptJson.Default.RevocationDto);
    }

    /// <summary>
    /// Parses a revocation file. Throws <see cref="InvalidDataException"/> if it is malformed or its stored hash
    /// differs from the hash recomputed from its contents. Doesn't apply it; <see cref="KeyRotationVerifier"/>
    /// does, and only for pinned-root issuers with valid seals.
    /// </summary>
    public static SealedRevocation ReadRevocation(string json)
    {
        RevocationDto dto = Parse(json, ReceiptJson.Default.RevocationDto, "Not a revocation", "Empty revocation.");
        if (dto.Format != RevocationFormat.Format) throw new InvalidDataException($"Unknown revocation format {Short(dto.Format) ?? "(none)"}.");
        ReceiptPublicKey issuer = RotationKey(Need(dto.Issuer, "issuer"), "issuer");
        byte[][] ids = Need(dto.RevokedKeyIds, "revoked_key_ids").Select(s => Digest(Need(s, "revoked key id"), "revoked key id")).ToArray();
        var revocation = new KeyRevocation(issuer, ids);
        string hash;
        try { hash = RevocationFormat.HashHex(revocation); }
        catch (ArgumentException e) { throw new InvalidDataException($"The revocation can't be encoded: {e.Message}", e); }
        if (!string.Equals(Need(dto.RevocationSha256, "revocation_sha256"), hash, StringComparison.Ordinal))
            throw new InvalidDataException("The stored revocation_sha256 differs from the revocation's contents.");
        SealDto sd = Need(dto.Seal, "seal");
        var sealKey = PublicKeyOf(Base64(sd.MlDsa65PublicKey, "ml_dsa_65_public_key"), Base64(sd.Ed25519PublicKey, "ed25519_public_key"));
        if (!string.Equals(Need(sd.KeyId, "key_id"), sealKey.KeyIdHex, StringComparison.Ordinal))
            throw new InvalidDataException("The seal's key_id differs from its public keys.");
        byte[] mlDsa = Base64(sd.MlDsa65Signature, "ml_dsa_65_signature");
        byte[] ed = Base64(sd.Ed25519Signature, "ed25519_signature");
        if (mlDsa.Length != ReceiptSeal.MlDsa65SignatureSize)
            throw new InvalidDataException($"The seal's ML-DSA-65 signature is {mlDsa.Length} bytes; it must be {ReceiptSeal.MlDsa65SignatureSize}.");
        if (ed.Length != ReceiptSeal.Ed25519SignatureSize)
            throw new InvalidDataException($"The seal's Ed25519 signature is {ed.Length} bytes; it must be {ReceiptSeal.Ed25519SignatureSize}.");
        return new(revocation, new ReceiptSeal(sealKey, mlDsa, ed));
    }

    public static string WriteReceiptLink(SealedReceiptLink sealedLink)
    {
        ArgumentNullException.ThrowIfNull(sealedLink);
        ReceiptLink l = sealedLink.Link;
        ReceiptSeal s = sealedLink.Seal;
        var dto = new ReceiptLinkDto(ReceiptLinkFormat.Format, Hex(l.PreviousHead), Hex(l.NextHead),
            new SealDto(s.PublicKey.KeyIdHex, Convert.ToBase64String(s.PublicKey.MlDsa65), Convert.ToBase64String(s.PublicKey.Ed25519),
                Convert.ToBase64String(s.MlDsa65Signature), Convert.ToBase64String(s.Ed25519Signature)),
            ReceiptLinkFormat.HashHex(l));
        return JsonSerializer.Serialize(dto, ReceiptJson.Default.ReceiptLinkDto);
    }

    /// <summary>
    /// Parses a receipt-link file. Throws <see cref="InvalidDataException"/> if it is malformed or its stored
    /// hash differs from the hash recomputed from its heads. Doesn't check the seal or that the heads are the
    /// right receipts'; <see cref="ReceiptLinkVerifier"/> does.
    /// </summary>
    public static SealedReceiptLink ReadReceiptLink(string json)
    {
        ReceiptLinkDto dto = Parse(json, ReceiptJson.Default.ReceiptLinkDto, "Not a receipt link", "Empty receipt link.");
        if (dto.Format != ReceiptLinkFormat.Format) throw new InvalidDataException($"Unknown receipt-link format {Short(dto.Format) ?? "(none)"}.");
        var link = new ReceiptLink(Digest(dto.PreviousHead, "previous_head"), Digest(dto.NextHead, "next_head"));
        if (!string.Equals(Need(dto.LinkSha256, "link_sha256"), ReceiptLinkFormat.HashHex(link), StringComparison.Ordinal))
            throw new InvalidDataException("The stored link_sha256 differs from the link's contents.");
        SealDto sd = Need(dto.Seal, "seal");
        var sealKey = PublicKeyOf(Base64(sd.MlDsa65PublicKey, "ml_dsa_65_public_key"), Base64(sd.Ed25519PublicKey, "ed25519_public_key"));
        if (!string.Equals(Need(sd.KeyId, "key_id"), sealKey.KeyIdHex, StringComparison.Ordinal))
            throw new InvalidDataException("The seal's key_id differs from its public keys.");
        byte[] mlDsa = Base64(sd.MlDsa65Signature, "ml_dsa_65_signature");
        byte[] ed = Base64(sd.Ed25519Signature, "ed25519_signature");
        if (mlDsa.Length != ReceiptSeal.MlDsa65SignatureSize)
            throw new InvalidDataException($"The seal's ML-DSA-65 signature is {mlDsa.Length} bytes; it must be {ReceiptSeal.MlDsa65SignatureSize}.");
        if (ed.Length != ReceiptSeal.Ed25519SignatureSize)
            throw new InvalidDataException($"The seal's Ed25519 signature is {ed.Length} bytes; it must be {ReceiptSeal.Ed25519SignatureSize}.");
        return new(link, new ReceiptSeal(sealKey, mlDsa, ed));
    }

    private static RotationKeyDto RotationKeyDtoOf(ReceiptPublicKey key) =>
        new(key.KeyIdHex, Convert.ToBase64String(key.MlDsa65), Convert.ToBase64String(key.Ed25519));

    private static RotationSealDto RotationSealDtoOf(ReceiptSeal seal) =>
        new(Convert.ToBase64String(seal.MlDsa65Signature), Convert.ToBase64String(seal.Ed25519Signature));

    private static ReceiptPublicKey RotationKey(RotationKeyDto dto, string name)
    {
        var key = PublicKeyOf(Base64(dto.MlDsa65, "ml_dsa_65_public_key"), Base64(dto.Ed25519, "ed25519_public_key"));
        if (!string.Equals(Need(dto.KeyId, "key_id"), key.KeyIdHex, StringComparison.Ordinal))
            throw new InvalidDataException($"The {name}'s key_id differs from its public keys.");
        return key;
    }

    private static ReceiptSeal RotationSeal(RotationSealDto dto, ReceiptPublicKey key, string name)
    {
        byte[] mlDsa = Base64(dto.MlDsa65Signature, "ml_dsa_65_signature");
        byte[] ed = Base64(dto.Ed25519Signature, "ed25519_signature");
        if (mlDsa.Length != ReceiptSeal.MlDsa65SignatureSize)
            throw new InvalidDataException($"The {name}'s ML-DSA-65 signature is {mlDsa.Length} bytes; it must be {ReceiptSeal.MlDsa65SignatureSize}.");
        if (ed.Length != ReceiptSeal.Ed25519SignatureSize)
            throw new InvalidDataException($"The {name}'s Ed25519 signature is {ed.Length} bytes; it must be {ReceiptSeal.Ed25519SignatureSize}.");
        return new(key, mlDsa, ed);
    }

    public static string ReasonName(StopReason r) => r switch
    {
        StopReason.Bos => "bos",
        StopReason.TokenLimit => "token_limit",
        StopReason.ContextFull => "context_full",
        StopReason.StopToken => "stop_token",
        _ => throw new ArgumentOutOfRangeException(nameof(r)),
    };

    private static StopReason ParseReason(string s) => s switch
    {
        "bos" => StopReason.Bos,
        "token_limit" => StopReason.TokenLimit,
        "context_full" => StopReason.ContextFull,
        "stop_token" => StopReason.StopToken,
        _ => throw new InvalidDataException($"Unknown stop_reason {s}."),
    };

    internal static string LayoutName(RopeLayout l) => l switch
    {
        RopeLayout.Interleaved => "interleaved",
        RopeLayout.Half => "half",
        _ => throw new ArgumentOutOfRangeException(nameof(l)),
    };

    internal static RopeLayout ParseLayout(string s) => s switch
    {
        "interleaved" => RopeLayout.Interleaved,
        "half" => RopeLayout.Half,
        _ => throw new InvalidDataException($"Unknown rope_layout {s}."),
    };

    /// <summary>Reads a file's JSON. Everything that isn't the expected shape is an <see cref="InvalidDataException"/>.</summary>
    internal static T Parse<T>(string json, JsonTypeInfo<T> type, string what, string empty) where T : class
    {
        try { return JsonSerializer.Deserialize(json, type) ?? throw new InvalidDataException(empty); }
        catch (JsonException e) { throw new InvalidDataException($"{what}: {e.Message}", e); }
    }

    /// <summary>A file's text for an error message, cut short because the file may hold anything.</summary>
    internal static string? Short(string? s) => s is { Length: > 40 } ? s[..40] + "..." : s;

    /// <summary>A public key from a file, where a wrong size means that the file is malformed.</summary>
    internal static ReceiptPublicKey PublicKeyOf(byte[] mlDsa65, byte[] ed25519)
    {
        if (mlDsa65.Length != ReceiptPublicKey.MlDsa65PublicKeySize)
            throw new InvalidDataException($"The ML-DSA-65 public key is {mlDsa65.Length} bytes; it must be {ReceiptPublicKey.MlDsa65PublicKeySize}.");
        if (ed25519.Length != ReceiptPublicKey.Ed25519PublicKeySize)
            throw new InvalidDataException($"The Ed25519 public key is {ed25519.Length} bytes; it must be {ReceiptPublicKey.Ed25519PublicKeySize}.");
        return new ReceiptPublicKey(mlDsa65, ed25519);
    }

    internal static string Hex(byte[] b) => Convert.ToHexStringLower(b);

    private static T Need<T>(T? value, string name) where T : class =>
        value ?? throw new InvalidDataException($"The receipt has no {name}.");

    internal static byte[] Digest(string? hex, string name)
    {
        string s = Need(hex, name);
        if (s.Length != 64 || s.Any(c => !char.IsAsciiHexDigitLower(c) && !char.IsAsciiDigit(c)))
            throw new InvalidDataException($"{name} is not 64 lowercase hex digits.");
        return Convert.FromHexString(s);
    }

    internal static byte[] Base64(string? s, string name)
    {
        try { return Convert.FromBase64String(Need(s, name)); }
        catch (FormatException) { throw new InvalidDataException($"{name} is not base64."); }
    }
}

internal sealed record ReceiptDto(
    [property: JsonPropertyName("format")] string? Format,
    [property: JsonPropertyName("header")] HeaderDto? Header,
    [property: JsonPropertyName("steps")] StepDto?[]? Steps,
    [property: JsonPropertyName("end")] EndDto? End,
    [property: JsonPropertyName("seal")] SealDto? Seal);

internal sealed record HeaderDto(
    [property: JsonPropertyName("arithmetic")] string? Arithmetic,
    [property: JsonPropertyName("model_sha256")] string? ModelSha256,
    [property: JsonPropertyName("tokenizer_sha256")] string? TokenizerSha256,
    [property: JsonPropertyName("quantized_sha256")] string? QuantizedSha256,
    [property: JsonPropertyName("settings"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] SettingsDto? Settings, // format 2 only
    [property: JsonPropertyName("temperature_q16")] int TemperatureQ16,
    [property: JsonPropertyName("seed")] string? Seed, // a string, because JavaScript numbers can't hold every uint64
    [property: JsonPropertyName("stop_at_bos"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] bool? StopAtBos, // format 1 only
    [property: JsonPropertyName("stop_tokens"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] int[]? StopTokens, // format 2 only
    [property: JsonPropertyName("max_new_tokens")] int MaxNewTokens,
    [property: JsonPropertyName("prompt_tokens")] int[]? PromptTokens,
    [property: JsonPropertyName("hash")] string? Hash);

/// <summary>
/// A model's settings in a receipt or manifest file. Every field must be there. The activation bits aren't one: the
/// arithmetic's name, which is next to the settings in both files, stands for them.
/// </summary>
internal sealed record SettingsDto(
    [property: JsonPropertyName("rope_base")] int? RopeBase,
    [property: JsonPropertyName("rope_layout")] string? RopeLayout,
    [property: JsonPropertyName("norm_epsilon_q32")] long? NormEpsilonQ32,
    [property: JsonPropertyName("qk_norm")] bool? QkNorm)
{
    public static SettingsDto Of(ModelSettings s) => new(s.RopeBase, ReceiptFile.LayoutName(s.RopeLayout), s.NormEpsilonQ32, s.QkNorm);

    public ModelSettings Read(string arithmetic) => new(
        RopeBase ?? throw Missing("rope_base"),
        ReceiptFile.ParseLayout(RopeLayout ?? throw Missing("rope_layout")),
        NormEpsilonQ32 ?? throw Missing("norm_epsilon_q32"),
        QkNorm ?? throw Missing("qk_norm"),
        ModelSettings.ActivationBitsOf(arithmetic));

    private static InvalidDataException Missing(string name) => new($"The settings have no {name}.");
}

internal sealed record StepDto(
    [property: JsonPropertyName("index")] int Index,
    [property: JsonPropertyName("position")] int Position,
    [property: JsonPropertyName("input_token")] int InputToken,
    [property: JsonPropertyName("logits_sha256")] string? LogitsSha256,
    [property: JsonPropertyName("token")] int Token,
    [property: JsonPropertyName("hash")] string? Hash);

internal sealed record EndDto(
    [property: JsonPropertyName("steps")] int Steps,
    [property: JsonPropertyName("stop_reason")] string? StopReason,
    [property: JsonPropertyName("hash")] string? Hash);

internal sealed record SealDto(
    [property: JsonPropertyName("key_id")] string? KeyId,
    [property: JsonPropertyName("ml_dsa_65_public_key")] string? MlDsa65PublicKey,
    [property: JsonPropertyName("ed25519_public_key")] string? Ed25519PublicKey,
    [property: JsonPropertyName("ml_dsa_65_signature")] string? MlDsa65Signature,
    [property: JsonPropertyName("ed25519_signature")] string? Ed25519Signature);

internal sealed record PublicKeyDto(
    [property: JsonPropertyName("format")] string? Format,
    [property: JsonPropertyName("key_id")] string? KeyId,
    [property: JsonPropertyName("ml_dsa_65")] string? MlDsa65,
    [property: JsonPropertyName("ed25519")] string? Ed25519);

internal sealed record SigningKeyDto(
    [property: JsonPropertyName("format")] string? Format,
    [property: JsonPropertyName("key_id")] string? KeyId,
    [property: JsonPropertyName("ml_dsa_65_seed")] string? MlDsa65Seed,
    [property: JsonPropertyName("ed25519_seed")] string? Ed25519Seed);

internal sealed record EncryptedSigningKeyDto(
    [property: JsonPropertyName("format")] string? Format,
    [property: JsonPropertyName("key_id")] string? KeyId,
    [property: JsonPropertyName("kdf")] string? Kdf,
    [property: JsonPropertyName("iterations")] int Iterations,
    [property: JsonPropertyName("salt")] string? Salt,
    [property: JsonPropertyName("nonce")] string? Nonce,
    [property: JsonPropertyName("ciphertext")] string? Ciphertext,
    [property: JsonPropertyName("tag")] string? Tag);

internal sealed record RotationDto(
    [property: JsonPropertyName("format")] string? Format,
    [property: JsonPropertyName("old_key")] RotationKeyDto? OldKey,
    [property: JsonPropertyName("new_key")] RotationKeyDto? NewKey,
    [property: JsonPropertyName("old_seal")] RotationSealDto? OldSeal,
    [property: JsonPropertyName("new_seal")] RotationSealDto? NewSeal,
    [property: JsonPropertyName("rotation_sha256")] string? RotationSha256);

internal sealed record RotationKeyDto(
    [property: JsonPropertyName("key_id")] string? KeyId,
    [property: JsonPropertyName("ml_dsa_65")] string? MlDsa65,
    [property: JsonPropertyName("ed25519")] string? Ed25519);

internal sealed record RotationSealDto(
    [property: JsonPropertyName("ml_dsa_65_signature")] string? MlDsa65Signature,
    [property: JsonPropertyName("ed25519_signature")] string? Ed25519Signature);

internal sealed record RevocationDto(
    [property: JsonPropertyName("format")] string? Format,
    [property: JsonPropertyName("issuer")] RotationKeyDto? Issuer,
    [property: JsonPropertyName("revoked_key_ids")] string?[]? RevokedKeyIds,
    [property: JsonPropertyName("seal")] SealDto? Seal,
    [property: JsonPropertyName("revocation_sha256")] string? RevocationSha256);

internal sealed record ReceiptLinkDto(
    [property: JsonPropertyName("format")] string? Format,
    [property: JsonPropertyName("previous_head")] string? PreviousHead,
    [property: JsonPropertyName("next_head")] string? NextHead,
    [property: JsonPropertyName("seal")] SealDto? Seal,
    [property: JsonPropertyName("link_sha256")] string? LinkSha256);

// Source-generated, so the trimmed WebAssembly build can read and write receipts. A field that is there twice is refused, because
// people and other JSON readers may take the one that DotProof doesn't check.
[JsonSourceGenerationOptions(WriteIndented = true, UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow, AllowDuplicateProperties = false)]
[JsonSerializable(typeof(ReceiptDto))]
[JsonSerializable(typeof(PublicKeyDto))]
[JsonSerializable(typeof(SigningKeyDto))]
[JsonSerializable(typeof(EncryptedSigningKeyDto))]
[JsonSerializable(typeof(RotationDto))]
[JsonSerializable(typeof(RevocationDto))]
[JsonSerializable(typeof(ReceiptLinkDto))]
internal sealed partial class ReceiptJson : JsonSerializerContext;
