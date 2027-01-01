using System.Text.Json;
using System.Text.Json.Serialization;

namespace DotProof.Receipts;

/// <summary>Reads and writes sealed releases as JSON. Digests are lowercase hex, keys and signatures base64.</summary>
public static class ReleaseFile
{
    public static string Write(SealedRelease release)
    {
        ArgumentNullException.ThrowIfNull(release);
        ReleaseStatement r = release.Release;
        ReceiptSeal s = release.Seal;
        return JsonSerializer.Serialize(new ReleaseDto(ReleaseFormat.Format, r.Version, r.Commit,
            [.. r.Packages.Select(p => new PackageDto(p.Id, p.Size, ReceiptFile.Hex(p.Sha256), [.. p.Files.Select(f => new PackageFileDto(f.Path, f.Size, ReceiptFile.Hex(f.Sha256)))]))],
            new SealDto(s.PublicKey.KeyIdHex, Convert.ToBase64String(s.PublicKey.MlDsa65), Convert.ToBase64String(s.PublicKey.Ed25519),
                Convert.ToBase64String(s.MlDsa65Signature), Convert.ToBase64String(s.Ed25519Signature)),
            ReleaseFormat.HashHex(r)), ReleaseJson.Default.ReleaseDto);
    }

    /// <summary>
    /// Parses a sealed release. Throws <see cref="InvalidDataException"/> if it is malformed, breaks a rule of the format or has
    /// a stored hash that differs from the one recomputed from its contents. Doesn't check the seal; <see cref="ReleaseVerifier"/> does.
    /// </summary>
    public static SealedRelease Read(string json)
    {
        ReleaseDto dto = ReceiptFile.Parse(json, ReleaseJson.Default.ReleaseDto, "Not a release seal", "Empty release seal.");
        if (dto.Format != ReleaseFormat.Format) throw new InvalidDataException($"Unknown release format {ReceiptFile.Short(dto.Format) ?? "(none)"}.");
        var release = new ReleaseStatement(Need(dto.Version, "version"), Need(dto.Commit, "commit"),
            [.. Items(dto.Packages, "packages").Select(p => new ReleasePackage(Need(p.Id, "package id"), Need(p.Size, "package size"), Digest(p.Sha256, "package sha256"),
                [.. Items(p.Files, "files").Select(f => new ReleaseEntry(Need(f.Path, "file path"), Need(f.Size, "file size"), Digest(f.Sha256, "file sha256")))]))]);
        if (ReleaseFormat.Problem(release) is string problem) throw new InvalidDataException(problem);
        if (!string.Equals(Need(dto.ReleaseSha256, "release_sha256"), ReleaseFormat.HashHex(release), StringComparison.Ordinal))
            throw new InvalidDataException("The stored release_sha256 differs from the release's contents.");

        SealDto sd = Need(dto.Seal, "seal");
        ReceiptPublicKey key = ReceiptFile.PublicKeyOf(Base64(sd.MlDsa65PublicKey, "ml_dsa_65_public_key"), Base64(sd.Ed25519PublicKey, "ed25519_public_key"));
        if (!string.Equals(Need(sd.KeyId, "key_id"), key.KeyIdHex, StringComparison.Ordinal)) throw new InvalidDataException("The seal's key_id differs from its public keys.");
        byte[] mlDsa = Base64(sd.MlDsa65Signature, "ml_dsa_65_signature"), ed = Base64(sd.Ed25519Signature, "ed25519_signature");
        if (mlDsa.Length != ReceiptSeal.MlDsa65SignatureSize)
            throw new InvalidDataException($"The seal's ML-DSA-65 signature is {mlDsa.Length} bytes; it must be {ReceiptSeal.MlDsa65SignatureSize}.");
        if (ed.Length != ReceiptSeal.Ed25519SignatureSize)
            throw new InvalidDataException($"The seal's Ed25519 signature is {ed.Length} bytes; it must be {ReceiptSeal.Ed25519SignatureSize}.");
        return new(release, new ReceiptSeal(key, mlDsa, ed));
    }

    private static T Need<T>(T? value, string name) where T : class => value ?? throw new InvalidDataException($"The release seal has no {name}.");
    private static long Need(long? value, string name) => value ?? throw new InvalidDataException($"The release seal has no {name}.");
    private static IEnumerable<T> Items<T>(T?[]? items, string name) where T : class => Need(items, name).Select(i => Need(i, $"item in {name}"));
    private static byte[] Digest(string? s, string name) => ReceiptFile.Digest(Need(s, name), name);
    private static byte[] Base64(string? s, string name) => ReceiptFile.Base64(Need(s, name), name);
}

internal sealed record ReleaseDto(
    [property: JsonPropertyName("format")] string? Format,
    [property: JsonPropertyName("version")] string? Version,
    [property: JsonPropertyName("commit")] string? Commit,
    [property: JsonPropertyName("packages")] PackageDto?[]? Packages,
    [property: JsonPropertyName("seal")] SealDto? Seal,
    [property: JsonPropertyName("release_sha256")] string? ReleaseSha256);

internal sealed record PackageDto(
    [property: JsonPropertyName("id")] string? Id,
    [property: JsonPropertyName("size")] long? Size,
    [property: JsonPropertyName("sha256")] string? Sha256,
    [property: JsonPropertyName("files")] PackageFileDto?[]? Files);

internal sealed record PackageFileDto(
    [property: JsonPropertyName("path")] string? Path,
    [property: JsonPropertyName("size")] long? Size,
    [property: JsonPropertyName("sha256")] string? Sha256);

// Unknown and repeated fields are refused, as in receipts.
[JsonSourceGenerationOptions(WriteIndented = true, UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow, AllowDuplicateProperties = false)]
[JsonSerializable(typeof(ReleaseDto))]
internal sealed partial class ReleaseJson : JsonSerializerContext;
