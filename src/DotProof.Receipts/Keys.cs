using System.Security.Cryptography;
using DotProof.Model;
using Org.BouncyCastle.Crypto.Parameters;
using Org.BouncyCastle.Crypto.Signers;

namespace DotProof.Receipts;

/// <summary>
/// A signer's public key: an ML-DSA-65 key and an Ed25519 key, always used together. A seal is valid only if
/// both signatures verify, so a forger would have to break both ML-DSA-65 (post-quantum, FIPS 204) and Ed25519.
/// </summary>
public sealed class ReceiptPublicKey
{
    public const int MlDsa65PublicKeySize = 1952;
    public const int Ed25519PublicKeySize = 32;

    public byte[] MlDsa65 { get; }
    public byte[] Ed25519 { get; }

    /// <summary>SHA-256 over both public keys; what a verifier pins and what the seal signs.</summary>
    public byte[] KeyId { get; }

    public string KeyIdHex => Convert.ToHexStringLower(KeyId);

    public ReceiptPublicKey(byte[] mlDsa65, byte[] ed25519)
    {
        if (mlDsa65.Length != MlDsa65PublicKeySize) throw new ArgumentException($"An ML-DSA-65 public key is {MlDsa65PublicKeySize} bytes.", nameof(mlDsa65));
        if (ed25519.Length != Ed25519PublicKeySize) throw new ArgumentException($"An Ed25519 public key is {Ed25519PublicKeySize} bytes.", nameof(ed25519));
        (MlDsa65, Ed25519) = ([.. mlDsa65], [.. ed25519]);
        KeyId = new Canonical(ReceiptFormat.KeyIdTag).Text("ML-DSA-65").Bytes(MlDsa65).Text("Ed25519").Bytes(Ed25519).Sha256();
    }

    public bool SameKey(ReceiptPublicKey other) => CryptographicOperations.FixedTimeEquals(KeyId, other.KeyId);
}

/// <summary>
/// A signer's private key: a 32-byte ML-DSA-65 seed (FIPS 204 key generation input ξ) and a 32-byte Ed25519 private key.
/// </summary>
public sealed class ReceiptSigningKey
{
    private readonly byte[] _mlDsaSeed;
    private readonly byte[] _edSeed;
    private readonly MLDsaPrivateKeyParameters _mlDsa;
    private readonly Ed25519PrivateKeyParameters _ed;

    public ReceiptPublicKey PublicKey { get; }

    public ReceiptSigningKey(byte[] mlDsa65Seed, byte[] ed25519Seed)
    {
        if (mlDsa65Seed.Length != 32) throw new ArgumentException("The ML-DSA-65 seed is 32 bytes.", nameof(mlDsa65Seed));
        if (ed25519Seed.Length != 32) throw new ArgumentException("The Ed25519 private key is 32 bytes.", nameof(ed25519Seed));
        (_mlDsaSeed, _edSeed) = ([.. mlDsa65Seed], [.. ed25519Seed]);
        _mlDsa = MLDsaPrivateKeyParameters.FromSeed(MLDsaParameters.ml_dsa_65, _mlDsaSeed);
        _ed = new Ed25519PrivateKeyParameters(_edSeed);
        PublicKey = new ReceiptPublicKey(_mlDsa.GetPublicKeyEncoded(), _ed.GeneratePublicKey().GetEncoded());
    }

    /// <summary>A new key from the operating system's random number generator.</summary>
    public static ReceiptSigningKey Generate() => new(RandomNumberGenerator.GetBytes(32), RandomNumberGenerator.GetBytes(32));

    public byte[] MlDsa65Seed() => [.. _mlDsaSeed];
    public byte[] Ed25519Seed() => [.. _edSeed];

    /// <summary>Signs a receipt chain's head.</summary>
    public SealedReceipt Seal(ReceiptChain chain) => new(chain, Sign(SealDomain.Receipt, chain.HeadHash()));

    /// <summary>
    /// Signs a model manifest. Manifest seals sign a different tag and ML-DSA context from receipt seals, so neither
    /// kind of seal can be passed off as the other.
    /// </summary>
    public SealedManifest Seal(ModelManifest manifest) => new(manifest, Sign(SealDomain.Manifest, ManifestFormat.Hash(manifest)));

    /// <summary>
    /// Rotates trust from this key to <paramref name="newKey"/>: this key seals the rotation and the new key
    /// co-seals it, both in the rotation domain, so neither seal can be passed off as a receipt or manifest seal.
    /// </summary>
    public SealedRotation SealRotation(ReceiptSigningKey newKey)
    {
        ArgumentNullException.ThrowIfNull(newKey);
        var rotation = new KeyRotation(PublicKey, newKey.PublicKey);
        byte[] hash = RotationFormat.Hash(rotation);
        return new(rotation, Sign(SealDomain.Rotation, hash), newKey.Sign(SealDomain.Rotation, hash));
    }

    /// <summary>
    /// Seals a revocation statement issued by this key, in the revocation domain. Whether the revocation takes
    /// effect is the verifier's call (see <see cref="KeyRotationVerifier"/>); sealing only proves it is this
    /// key's statement.
    /// </summary>
    public SealedRevocation Seal(KeyRevocation revocation)
    {
        ArgumentNullException.ThrowIfNull(revocation);
        if (!revocation.Issuer.SameKey(PublicKey)) throw new ArgumentException("This key is not the revocation's issuer.", nameof(revocation));
        return new(revocation, Sign(SealDomain.Revocation, RevocationFormat.Hash(revocation)));
    }

    /// <summary>Seals a link between two receipts, in the link domain, asserting the next followed the previous.</summary>
    public SealedReceiptLink Seal(ReceiptLink link)
    {
        ArgumentNullException.ThrowIfNull(link);
        return new(link, Sign(SealDomain.Link, ReceiptLinkFormat.Hash(link)));
    }

    /// <summary>Seals the record of a contract's run, in the contract-run domain.</summary>
    public SealedContractRun Seal(ContractRun run)
    {
        ArgumentNullException.ThrowIfNull(run);
        return new(run, Sign(SealDomain.ContractRun, ContractRunFormat.Hash(run)));
    }

    /// <summary>Seals a release, in the release domain. Throws <see cref="ArgumentException"/> if it breaks a rule of the format.</summary>
    public SealedRelease Seal(ReleaseStatement release)
    {
        ArgumentNullException.ThrowIfNull(release);
        return new(release, Sign(SealDomain.Release, ReleaseFormat.Hash(release)));
    }

    /// <summary>Seals a receipt for vectors, in its own domain. Throws <see cref="ArgumentException"/> if it breaks a rule of the format.</summary>
    public SealedVectorReceipt Seal(VectorReceipt receipt)
    {
        ArgumentNullException.ThrowIfNull(receipt);
        return new(receipt, Sign(SealDomain.VectorReceipt, VectorReceiptFormat.Hash(receipt)));
    }

    internal ReceiptSeal Sign(SealDomain domain, byte[] digest)
    {
        byte[] message = ReceiptSeal.Message(domain, PublicKey.KeyId, digest);

        // Hedged ML-DSA (FIPS 204's default): fresh randomness in every signature, so signatures differ between runs.
        var mlDsa = new MLDsaSigner(MLDsaParameters.ml_dsa_65, deterministic: false);
        mlDsa.Init(true, new Org.BouncyCastle.Crypto.Parameters.ParametersWithContext(_mlDsa, domain.MlDsaContext));
        mlDsa.BlockUpdate(message);
        byte[] mlDsaSig = mlDsa.GenerateSignature();

        var ed = new Ed25519Signer();
        ed.Init(true, _ed);
        ed.BlockUpdate(message);
        byte[] edSig = ed.GenerateSignature();

        return new ReceiptSeal(PublicKey, mlDsaSig, edSig);
    }
}

/// <summary>What a seal is for: its tag in the signed message and its ML-DSA-65 context string.</summary>
internal sealed record SealDomain(string Tag, byte[] MlDsaContext)
{
    public static readonly SealDomain Receipt = new(ReceiptFormat.SealTag, ReceiptFormat.MlDsaContext);
    public static readonly SealDomain Manifest = new(ManifestFormat.SealTag, ManifestFormat.MlDsaContext);
    public static readonly SealDomain Rotation = new(RotationFormat.SealTag, RotationFormat.MlDsaContext);
    public static readonly SealDomain Revocation = new(RevocationFormat.SealTag, RevocationFormat.MlDsaContext);
    public static readonly SealDomain Link = new(ReceiptLinkFormat.SealTag, ReceiptLinkFormat.MlDsaContext);
    public static readonly SealDomain ContractRun = new(ContractRunFormat.SealTag, ContractRunFormat.MlDsaContext);
    public static readonly SealDomain Release = new(ReleaseFormat.SealTag, ReleaseFormat.MlDsaContext);
    public static readonly SealDomain VectorReceipt = new(VectorReceiptFormat.SealTag, VectorReceiptFormat.MlDsaContext);
}

/// <summary>Both signatures over a chain's head (or a manifest's hash), and the public key they claim.</summary>
public sealed record ReceiptSeal(ReceiptPublicKey PublicKey, byte[] MlDsa65Signature, byte[] Ed25519Signature)
{
    public const int MlDsa65SignatureSize = 3309;
    public const int Ed25519SignatureSize = 64;

    /// <summary>The bytes both algorithms sign: the seal's tag, the signer's key id and the digest (a head hash or a manifest hash).</summary>
    internal static byte[] Message(SealDomain domain, byte[] keyId, byte[] digest) =>
        new Canonical(domain.Tag).Digest(keyId).Digest(digest).ToArray();

    /// <summary>Whether the ML-DSA-65 signature verifies as a receipt seal for <paramref name="headHash"/>.</summary>
    public bool MlDsa65Valid(byte[] headHash) => MlDsa65Valid(SealDomain.Receipt, headHash);

    /// <summary>Whether the Ed25519 signature verifies as a receipt seal for <paramref name="headHash"/>.</summary>
    public bool Ed25519Valid(byte[] headHash) => Ed25519Valid(SealDomain.Receipt, headHash);

    /// <summary>Checks a seal over <paramref name="digest"/>: a trusted key and both signatures.</summary>
    /// <param name="what">What is sealed, for the messages.</param>
    internal List<VerifyCheck> Check(SealDomain domain, byte[] digest, IReadOnlyList<ReceiptPublicKey> trusted, string what)
    {
        string key = PublicKey.KeyIdHex[..16];
        bool known = trusted.Any(k => k.SameKey(PublicKey));
        bool mlDsa = Try(() => MlDsa65Valid(domain, digest)), ed = Try(() => Ed25519Valid(domain, digest));
        return
        [
            new("trusted key", known, known ? $"key {key}" : $"key {key} is not one of the {trusted.Count} trusted key(s)"),
            new("ML-DSA-65 signature", mlDsa, mlDsa ? "valid" : $"INVALID for this {what} and key"),
            new("Ed25519 signature", ed, ed ? "valid" : $"INVALID for this {what} and key"),
        ];
    }

    // A malformed key or signature makes the libraries throw; that is a failed check, not a crash.
    private static bool Try(Func<bool> check)
    {
        try { return check(); }
        catch (Exception e) when (e is ArgumentException or InvalidOperationException or FormatException
            or Org.BouncyCastle.Crypto.CryptoException or IndexOutOfRangeException) { return false; }
    }

    internal bool MlDsa65Valid(SealDomain domain, byte[] digest)
    {
        if (MlDsa65Signature.Length != MlDsa65SignatureSize) return false;
        byte[] message = Message(domain, PublicKey.KeyId, digest);
        var v = new MLDsaSigner(MLDsaParameters.ml_dsa_65, deterministic: false);
        v.Init(false, new Org.BouncyCastle.Crypto.Parameters.ParametersWithContext(
            MLDsaPublicKeyParameters.FromEncoding(MLDsaParameters.ml_dsa_65, PublicKey.MlDsa65), domain.MlDsaContext));
        v.BlockUpdate(message);
        return v.VerifySignature(MlDsa65Signature);
    }

    internal bool Ed25519Valid(SealDomain domain, byte[] digest)
    {
        if (Ed25519Signature.Length != Ed25519SignatureSize) return false;
        byte[] message = Message(domain, PublicKey.KeyId, digest);
        var v = new Ed25519Signer();
        v.Init(false, new Ed25519PublicKeyParameters(PublicKey.Ed25519));
        v.BlockUpdate(message);
        return v.VerifySignature(Ed25519Signature);
    }
}
