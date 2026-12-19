using System.Security.Cryptography;

namespace DotProof.Receipts;

/// <summary>
/// A key rotation: one signing key hands trust to another. The old key seals the new key's public keys, and the
/// new key co-seals the same statement, so a rotation proves both that the old signer vouched for the new key and
/// that whoever holds the new private key agreed to it.
/// </summary>
public sealed record KeyRotation(ReceiptPublicKey OldKey, ReceiptPublicKey NewKey);

/// <summary>A key rotation with both keys' seals over its hash.</summary>
public sealed record SealedRotation(KeyRotation Rotation, ReceiptSeal OldSeal, ReceiptSeal NewSeal)
{
    /// <summary>Whether the old key's seal is valid for this rotation and made by the rotation's old key.</summary>
    public bool OldSealValid() => SealValid(OldSeal, Rotation.OldKey);

    /// <summary>Whether the new key's co-seal is valid for this rotation and made by the rotation's new key.</summary>
    public bool NewSealValid() => SealValid(NewSeal, Rotation.NewKey);

    private bool SealValid(ReceiptSeal seal, ReceiptPublicKey key)
    {
        if (!seal.PublicKey.SameKey(key)) return false;
        byte[] hash = RotationFormat.Hash(Rotation);
        return Try(() => seal.MlDsa65Valid(SealDomain.Rotation, hash)) && Try(() => seal.Ed25519Valid(SealDomain.Rotation, hash));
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
/// The key-rotation format. Rotations are sealed like receipts and manifests, with both ML-DSA-65 and Ed25519 and
/// the same keys, but over a different tag and ML-DSA-65 context (<c>dotproof-rotation/1</c>), so a receipt seal,
/// a manifest seal and a rotation seal are never interchangeable.
/// </summary>
public static class RotationFormat
{
    public const string Format = "dotproof-key-rotation/1";

    internal const string BodyTag = "dotproof/rotation/1/body";
    internal const string SealTag = "dotproof/rotation/1/seal";
    internal static readonly byte[] MlDsaContext = "dotproof-rotation/1"u8.ToArray();

    /// <summary>The rotation's hash, which both seals sign: both public keys, in order, in the canonical encoding.</summary>
    public static byte[] Hash(KeyRotation rotation)
    {
        ArgumentNullException.ThrowIfNull(rotation);
        return new Canonical(BodyTag)
            .Bytes(rotation.OldKey.MlDsa65).Bytes(rotation.OldKey.Ed25519)
            .Bytes(rotation.NewKey.MlDsa65).Bytes(rotation.NewKey.Ed25519)
            .Sha256();
    }

    public static string HashHex(KeyRotation rotation) => Convert.ToHexStringLower(Hash(rotation));
}

/// <summary>
/// Resolves which keys to trust from pinned roots through a set of sealed rotations: a new key is trusted when a
/// rotation from an already trusted key to it is validly sealed by both. Resolution runs to a fixpoint, so the
/// rotations may be given in any order and cycles terminate. The revocation-aware overload then removes exactly
/// the key ids a pinned root revoked in a validly sealed revocation; keys rotated-to from a revoked key are not
/// removed by that alone, so revoking a compromised subtree means listing its keys (or unpinning the root, which
/// drops the whole subtree, the compromised root included).
/// </summary>
public static class KeyRotationVerifier
{
    public static IReadOnlyList<ReceiptPublicKey> Resolve(IReadOnlyList<SealedRotation> rotations, IReadOnlyList<ReceiptPublicKey> trustedRoots) =>
        Resolve(rotations, trustedRoots, []);

    public static IReadOnlyList<ReceiptPublicKey> Resolve(IReadOnlyList<SealedRotation> rotations, IReadOnlyList<ReceiptPublicKey> trustedRoots, IReadOnlyList<SealedRevocation> revocations)
    {
        ArgumentNullException.ThrowIfNull(rotations);
        ArgumentNullException.ThrowIfNull(trustedRoots);
        ArgumentNullException.ThrowIfNull(revocations);
        var trusted = new List<ReceiptPublicKey>(trustedRoots);
        bool IsTrusted(ReceiptPublicKey key) => trusted.Any(k => k.SameKey(key));

        bool progressed = true;
        while (progressed)
        {
            progressed = false;
            foreach (SealedRotation rotation in rotations)
            {
                if (IsTrusted(rotation.Rotation.OldKey) && !IsTrusted(rotation.Rotation.NewKey)
                    && rotation.OldSealValid() && rotation.NewSealValid())
                {
                    trusted.Add(rotation.Rotation.NewKey);
                    progressed = true;
                }
            }
        }
        // Only a pinned root can revoke: a revocation from any other key (rotated-to, stranger, or the revoked
        // key itself) changes nothing, and a broken seal changes nothing either.
        var revoked = revocations
            .Where(r => trustedRoots.Any(root => root.SameKey(r.Revocation.Issuer)) && r.SealValid())
            .SelectMany(r => r.Revocation.RevokedKeyIds)
            .ToList();
        return [.. trusted.Where(key => !revoked.Any(id => CryptographicOperations.FixedTimeEquals(id, key.KeyId)))];
    }
}
