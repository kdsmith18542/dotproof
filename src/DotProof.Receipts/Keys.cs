using System.Security.Cryptography;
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
    public SealedReceipt Seal(ReceiptChain chain)
    {
        byte[] message = ReceiptSeal.Message(PublicKey.KeyId, chain.HeadHash());

        // Hedged ML-DSA (FIPS 204's default): fresh randomness in every signature, so signatures differ between runs.
        var mlDsa = new MLDsaSigner(MLDsaParameters.ml_dsa_65, deterministic: false);
        mlDsa.Init(true, new Org.BouncyCastle.Crypto.Parameters.ParametersWithContext(_mlDsa, ReceiptFormat.MlDsaContext));
        mlDsa.BlockUpdate(message);
        byte[] mlDsaSig = mlDsa.GenerateSignature();

        var ed = new Ed25519Signer();
        ed.Init(true, _ed);
        ed.BlockUpdate(message);
        byte[] edSig = ed.GenerateSignature();

        return new SealedReceipt(chain, new ReceiptSeal(PublicKey, mlDsaSig, edSig));
    }
}

/// <summary>Both signatures over a chain's head, and the public key they claim.</summary>
public sealed record ReceiptSeal(ReceiptPublicKey PublicKey, byte[] MlDsa65Signature, byte[] Ed25519Signature)
{
    public const int MlDsa65SignatureSize = 3309;
    public const int Ed25519SignatureSize = 64;

    /// <summary>The bytes both algorithms sign: a tag, the signer's key id and the head hash.</summary>
    internal static byte[] Message(byte[] keyId, byte[] headHash) =>
        new Canonical(ReceiptFormat.SealTag).Digest(keyId).Digest(headHash).ToArray();

    /// <summary>Whether the ML-DSA-65 signature verifies for <paramref name="headHash"/>.</summary>
    public bool MlDsa65Valid(byte[] headHash)
    {
        if (MlDsa65Signature.Length != MlDsa65SignatureSize) return false;
        byte[] message = Message(PublicKey.KeyId, headHash);
        var v = new MLDsaSigner(MLDsaParameters.ml_dsa_65, deterministic: false);
        v.Init(false, new Org.BouncyCastle.Crypto.Parameters.ParametersWithContext(
            MLDsaPublicKeyParameters.FromEncoding(MLDsaParameters.ml_dsa_65, PublicKey.MlDsa65), ReceiptFormat.MlDsaContext));
        v.BlockUpdate(message);
        return v.VerifySignature(MlDsa65Signature);
    }

    /// <summary>Whether the Ed25519 signature verifies for <paramref name="headHash"/>.</summary>
    public bool Ed25519Valid(byte[] headHash)
    {
        if (Ed25519Signature.Length != Ed25519SignatureSize) return false;
        byte[] message = Message(PublicKey.KeyId, headHash);
        var v = new Ed25519Signer();
        v.Init(false, new Ed25519PublicKeyParameters(PublicKey.Ed25519));
        v.BlockUpdate(message);
        return v.VerifySignature(Ed25519Signature);
    }
}
