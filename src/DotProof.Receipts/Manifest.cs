using System.Text.Json;
using System.Text.Json.Serialization;
using DotProof.Model;

namespace DotProof.Receipts;

/// <summary>A model manifest with its seal: the signer's public key and both signatures over the manifest's hash.</summary>
public sealed record SealedManifest(ModelManifest Manifest, ReceiptSeal Seal);

/// <summary>
/// The signed manifest format. A manifest names a model (the SHA-256 of its checkpoint and tokenizer files and of
/// its integer weights), its config and tile size, and the SHA-256 of every tile, so a trusted manifest pins every
/// byte the model runs on while the tiles themselves can come from any store.
/// </summary>
/// <remarks>
/// Manifests are sealed like receipts, with both ML-DSA-65 and Ed25519 and the same keys, but over a different tag
/// and ML-DSA-65 context (<c>dotproof-manifest/1</c>), so a receipt's seal is never a valid manifest seal or the
/// other way round. Format 2 adds the model's settings, head size and stop tokens; the seal is the same, because the
/// hash it signs already differs between the formats.
/// </remarks>
public static class ManifestFormat
{
    /// <summary>Models with llama2.c's settings that stop at BOS.</summary>
    public const string Format = "dotproof-manifest/1";

    /// <summary>Every other model.</summary>
    public const string Format2 = "dotproof-manifest/2";

    /// <summary>
    /// The format a manifest is written in, which follows from the model it describes, as a receipt's does
    /// (<see cref="ReceiptHeader.Version"/>): 1 if that says everything, 2 otherwise.
    /// </summary>
    public static int Version(ModelManifest m) => m.Arithmetic is not (ModelSettings.Int2 or ModelSettings.Int3) && m.Config.Settings == ModelSettings.Llama2C
        && m.StopTokens.SequenceEqual(StopTokens.Llama2C) ? 1 : 2;

    /// <summary>The format's name for a manifest.</summary>
    public static string Name(ModelManifest m) => Version(m) == 1 ? Format : Format2;

    internal static string BodyTag(int version) => $"dotproof/manifest/{version}/body";
    internal const string SealTag = "dotproof/manifest/1/seal";
    internal static readonly byte[] MlDsaContext = "dotproof-manifest/1"u8.ToArray();

    /// <summary>
    /// The manifest's hash, which its seal signs: every field, in order, in the canonical encoding receipts use.
    /// Throws <see cref="ArgumentException"/> if a field can't be encoded (a name that isn't printable ASCII, a hash
    /// that isn't 32 bytes).
    /// </summary>
    public static byte[] Hash(ModelManifest m)
    {
        ArgumentNullException.ThrowIfNull(m);
        int version = Version(m);
        Canonical c = new Canonical(BodyTag(version))
            .Text(m.Arithmetic)
            .Digest(m.ModelSha256).Digest(m.TokenizerSha256).Digest(m.QuantizedSha256)
            .I32s(TileLayout.ConfigInts(m.Config));
        if (version != 1) c.I32(m.Config.HeadSize).Settings(m.Config.Settings).I32s([.. m.StopTokens]);
        c.I32(m.TileBytes).U32((uint)m.Tensors.Count);
        foreach (TensorTiles t in m.Tensors)
        {
            c.Text(t.Name).U8((byte)t.Kind).I32(t.Rows).I32(t.Cols).U32((uint)t.Tiles.Count);
            foreach (byte[] id in t.Tiles) c.Digest(id);
        }
        return c.Sha256();
    }

    public static string HashHex(ModelManifest m) => Convert.ToHexStringLower(Hash(m));
}

/// <summary>What to check a signed manifest against.</summary>
/// <param name="Trusted">The public keys whose seals are accepted. The key inside the manifest is used only if it is one of these.</param>
/// <param name="Store">If given, every tile is read from it, checked against its id, and the integer model's hash recomputed from them.</param>
public sealed record ManifestVerifyOptions(IReadOnlyList<ReceiptPublicKey> Trusted, ITileStore? Store = null);

/// <summary>
/// Checks a sealed manifest: a trusted key, both signatures, the arithmetic, a layout that matches the config, and,
/// with a tile store, that every tile is there and intact and that together they hash to the manifest's integer model.
/// </summary>
public static class ManifestVerifier
{
    public static VerifyResult Verify(SealedManifest sealedManifest, ManifestVerifyOptions options)
    {
        ArgumentNullException.ThrowIfNull(sealedManifest);
        ArgumentNullException.ThrowIfNull(options);
        var checks = new List<VerifyCheck>();
        void Add(string name, bool ok, string detail) => checks.Add(new VerifyCheck(name, ok, detail));
        ModelManifest m = sealedManifest.Manifest;

        byte[]? hash = null;
        try { hash = ManifestFormat.Hash(m); }
        catch (ArgumentException e) { Add("manifest encoding", false, e.Message); }
        if (hash is null) return new VerifyResult(checks);

        ReceiptSeal seal = sealedManifest.Seal;
        bool trusted = options.Trusted.Any(k => k.SameKey(seal.PublicKey));
        Add("trusted key", trusted, trusted ? $"key {seal.PublicKey.KeyIdHex[..16]}" : $"key {seal.PublicKey.KeyIdHex[..16]} is not one of the {options.Trusted.Count} trusted key(s)");
        bool mlDsa = Try(() => seal.MlDsa65Valid(SealDomain.Manifest, hash));
        Add("ML-DSA-65 signature", mlDsa, mlDsa ? "valid" : "INVALID for this manifest and key");
        bool ed = Try(() => seal.Ed25519Valid(SealDomain.Manifest, hash));
        Add("Ed25519 signature", ed, ed ? "valid" : "INVALID for this manifest and key");

        bool arithmetic = m.Arithmetic == m.Config.Settings.Arithmetic;
        Add("arithmetic", arithmetic, arithmetic ? $"{m.Arithmetic}, {Verifier.Describe(m.Config.Settings)}"
            : $"made for {m.Arithmetic}, but its settings ({Verifier.Describe(m.Config.Settings)}) belong to {m.Config.Settings.Arithmetic}");
        string? layout = m.CheckLayout();
        Add("layout", layout is null, layout ?? $"{m.Tensors.Count} tensors, {m.Tensors.Sum(t => t.Tiles.Count)} tiles of up to {m.TileBytes} bytes");
        if (options.Store is null || layout is not null) return new VerifyResult(checks);

        TileReader reader = m.Reader(options.Store);
        string quantized;
        try { quantized = m.HashTiles(reader); }
        catch (TileException e)
        {
            Add("tiles", false, e.Message);
            return new VerifyResult(checks);
        }
        Add("tiles", true, $"all {reader.TilesRead} tiles present and intact ({reader.BytesRead} bytes)");
        bool same = quantized == Convert.ToHexStringLower(m.QuantizedSha256);
        Add("integer model", same, same ? "the tiles hash to the manifest's quantized_sha256" : $"the tiles hash to {quantized[..16]}, not the manifest's quantized_sha256");
        return new VerifyResult(checks);
    }

    // A malformed key or signature makes the libraries throw; that is a failed check, not a crash.
    private static bool Try(Func<bool> check)
    {
        try { return check(); }
        catch (Exception e) when (e is ArgumentException or InvalidOperationException or FormatException
            or Org.BouncyCastle.Crypto.CryptoException or IndexOutOfRangeException) { return false; }
    }
}

/// <summary>
/// Reads and writes sealed manifests as JSON. Digests and tile ids are lowercase hex, keys and signatures base64.
/// The file also carries the manifest's hash for people reading it; reading recomputes the hash and rejects a file
/// whose stored hash differs, so the stored one is never trusted.
/// </summary>
public static class ManifestFile
{
    public static string Write(SealedManifest sealedManifest)
    {
        ArgumentNullException.ThrowIfNull(sealedManifest);
        ModelManifest m = sealedManifest.Manifest;
        ModelConfig c = m.Config;
        ReceiptSeal s = sealedManifest.Seal;
        bool v1 = ManifestFormat.Version(m) == 1;
        var dto = new ManifestDto(ManifestFormat.Name(m), m.Arithmetic, ReceiptFile.Hex(m.ModelSha256), ReceiptFile.Hex(m.TokenizerSha256),
            ReceiptFile.Hex(m.QuantizedSha256),
            new ConfigDto(c.Dim, c.HiddenDim, c.Layers, c.Heads, c.KvHeads, c.VocabSize, c.SeqLen, c.SharedClassifier,
                v1 ? null : c.HeadSize),
            v1 ? null : SettingsDto.Of(c.Settings), v1 ? null : [.. m.StopTokens],
            m.TileBytes,
            [.. m.Tensors.Select(t => new TensorDto(t.Name, KindName(t.Kind), t.Rows, t.Cols, [.. t.Tiles.Select(ReceiptFile.Hex)]))],
            ManifestFormat.HashHex(m),
            new SealDto(s.PublicKey.KeyIdHex, Convert.ToBase64String(s.PublicKey.MlDsa65), Convert.ToBase64String(s.PublicKey.Ed25519),
                Convert.ToBase64String(s.MlDsa65Signature), Convert.ToBase64String(s.Ed25519Signature)));
        return JsonSerializer.Serialize(dto, ManifestJson.Default.ManifestDto);
    }

    /// <summary>
    /// Parses a manifest file. Throws <see cref="InvalidDataException"/> if it is malformed or its stored hash differs
    /// from the hash of its fields. Doesn't check signatures or layout; <see cref="ManifestVerifier"/> does.
    /// </summary>
    public static SealedManifest Read(string json)
    {
        ManifestDto dto;
        try { dto = JsonSerializer.Deserialize(json, ManifestJson.Default.ManifestDto) ?? throw new InvalidDataException("Empty manifest."); }
        catch (JsonException e) { throw new InvalidDataException($"Not a manifest: {e.Message}", e); }
        if (dto.Format is not (ManifestFormat.Format or ManifestFormat.Format2)) throw new InvalidDataException($"Unknown manifest format {dto.Format ?? "(none)"}.");
        ConfigDto cd = Need(dto.Config, "config");
        var config = new ModelConfig(cd.Dim, cd.HiddenDim, cd.Layers, cd.Heads, cd.KvHeads, cd.VocabSize, cd.SeqLen, cd.SharedClassifier);
        // Each format has its own fields; one that belongs to the other format is an error, never ignored.
        IReadOnlyList<int> stopTokens = StopTokens.Llama2C;
        if (dto.Format == ManifestFormat.Format)
        {
            if (dto.Settings is not null || dto.StopTokens is not null || cd.HeadSize is not null)
                throw new InvalidDataException($"A {ManifestFormat.Format} manifest has no settings, stop_tokens or head_size.");
        }
        else
        {
            config = config with { Settings = Need(dto.Settings, "settings").Read(Need(dto.Arithmetic, "arithmetic")) };
            stopTokens = Need(dto.StopTokens, "stop_tokens");
            if (config.Heads <= 0 || cd.HeadSize != config.HeadSize)
                throw new InvalidDataException($"head_size is {cd.HeadSize?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "missing"}; only dim / heads is supported.");
        }
        var tensors = Need(dto.Tensors, "tensors").Select(t => new TensorTiles(Need(t.Name, "tensor name"), ParseKind(Need(t.Kind, "tensor kind")),
            t.Rows, t.Cols, [.. Need(t.Tiles, "tiles").Select(id => ReceiptFile.Digest(Need(id, "tile id"), "tile id"))])).ToArray();
        var manifest = new ModelManifest(Need(dto.Arithmetic, "arithmetic"), ReceiptFile.Digest(Need(dto.ModelSha256, "model_sha256"), "model_sha256"),
            ReceiptFile.Digest(Need(dto.TokenizerSha256, "tokenizer_sha256"), "tokenizer_sha256"),
            ReceiptFile.Digest(Need(dto.QuantizedSha256, "quantized_sha256"), "quantized_sha256"), config, dto.TileBytes, tensors)
        {
            StopTokens = stopTokens,
        };
        if (ManifestFormat.Name(manifest) != dto.Format) throw new InvalidDataException($"This model's manifest is written as {ManifestFormat.Name(manifest)}, not {dto.Format}.");

        string hash;
        try { hash = ManifestFormat.HashHex(manifest); }
        catch (ArgumentException e) { throw new InvalidDataException($"The manifest can't be encoded: {e.Message}", e); }
        if (!string.Equals(Need(dto.ManifestSha256, "manifest_sha256"), hash, StringComparison.Ordinal))
            throw new InvalidDataException("The stored manifest_sha256 differs from the manifest's contents.");

        SealDto sd = Need(dto.Seal, "seal");
        var key = new ReceiptPublicKey(ReceiptFile.Base64(sd.MlDsa65PublicKey, "ml_dsa_65_public_key"), ReceiptFile.Base64(sd.Ed25519PublicKey, "ed25519_public_key"));
        if (!string.Equals(Need(sd.KeyId, "key_id"), key.KeyIdHex, StringComparison.Ordinal))
            throw new InvalidDataException("The seal's key_id differs from its public keys.");
        return new SealedManifest(manifest, new ReceiptSeal(key, ReceiptFile.Base64(sd.MlDsa65Signature, "ml_dsa_65_signature"),
            ReceiptFile.Base64(sd.Ed25519Signature, "ed25519_signature")));
    }

    private static string KindName(TensorKind k) => k switch
    {
        TensorKind.Matrix => "matrix",
        TensorKind.Gains => "gains",
        _ => throw new ArgumentOutOfRangeException(nameof(k)),
    };

    private static TensorKind ParseKind(string s) => s switch
    {
        "matrix" => TensorKind.Matrix,
        "gains" => TensorKind.Gains,
        _ => throw new InvalidDataException($"Unknown tensor kind {s}."),
    };

    private static T Need<T>(T? value, string name) where T : class =>
        value ?? throw new InvalidDataException($"The manifest has no {name}.");
}

internal sealed record ManifestDto(
    [property: JsonPropertyName("format")] string? Format,
    [property: JsonPropertyName("arithmetic")] string? Arithmetic,
    [property: JsonPropertyName("model_sha256")] string? ModelSha256,
    [property: JsonPropertyName("tokenizer_sha256")] string? TokenizerSha256,
    [property: JsonPropertyName("quantized_sha256")] string? QuantizedSha256,
    [property: JsonPropertyName("config")] ConfigDto? Config,
    [property: JsonPropertyName("settings"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] SettingsDto? Settings, // format 2 only
    [property: JsonPropertyName("stop_tokens"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] int[]? StopTokens, // format 2 only
    [property: JsonPropertyName("tile_bytes")] int TileBytes,
    [property: JsonPropertyName("tensors")] TensorDto[]? Tensors,
    [property: JsonPropertyName("manifest_sha256")] string? ManifestSha256,
    [property: JsonPropertyName("seal")] SealDto? Seal);

internal sealed record ConfigDto(
    [property: JsonPropertyName("dim")] int Dim,
    [property: JsonPropertyName("hidden_dim")] int HiddenDim,
    [property: JsonPropertyName("layers")] int Layers,
    [property: JsonPropertyName("heads")] int Heads,
    [property: JsonPropertyName("kv_heads")] int KvHeads,
    [property: JsonPropertyName("vocab_size")] int VocabSize,
    [property: JsonPropertyName("seq_len")] int SeqLen,
    [property: JsonPropertyName("shared_classifier")] bool SharedClassifier,
    [property: JsonPropertyName("head_size"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] int? HeadSize); // format 2 only

internal sealed record TensorDto(
    [property: JsonPropertyName("name")] string? Name,
    [property: JsonPropertyName("kind")] string? Kind,
    [property: JsonPropertyName("rows")] int Rows,
    [property: JsonPropertyName("cols")] int Cols,
    [property: JsonPropertyName("tiles")] string?[]? Tiles);

// Source-generated, so the trimmed WebAssembly build can read and write manifests.
[JsonSourceGenerationOptions(WriteIndented = true, UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow)]
[JsonSerializable(typeof(ManifestDto))]
internal sealed partial class ManifestJson : JsonSerializerContext;
