namespace DotProof.Receipts;

/// <summary>
/// A revocation statement: an issuer revokes the listed key ids. It takes effect in
/// <see cref="KeyRotationVerifier"/>
/// only when the issuer is one of the verifier's pinned roots, so a compromised rotated-to key cannot revoke the
/// root it was rotated from, and nobody else's revocation list has any effect at all.
/// </summary>
public sealed record KeyRevocation(ReceiptPublicKey Issuer, IReadOnlyList<byte[]> RevokedKeyIds);

/// <summary>A revocation statement with the issuer's seal over its hash.</summary>
public sealed record SealedRevocation(KeyRevocation Revocation, ReceiptSeal Seal)
{
    /// <summary>Whether the seal is valid for this revocation and made by its issuer.</summary>
    public bool SealValid()
    {
        if (!Seal.PublicKey.SameKey(Revocation.Issuer)) return false;
        byte[] hash;
        try { hash = RevocationFormat.Hash(Revocation); }
        catch (ArgumentException) { return false; }
        return Try(() => Seal.MlDsa65Valid(SealDomain.Revocation, hash)) && Try(() => Seal.Ed25519Valid(SealDomain.Revocation, hash));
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
/// The revocation format. Revocations are sealed like receipts and manifests, with both ML-DSA-65 and Ed25519 and
/// the same keys, but over a different tag and ML-DSA-65 context (<c>dotproof-revocation/1</c>), so no seal can be
/// passed off as another kind.
/// </summary>
public static class RevocationFormat
{
    public const string Format = "dotproof-key-revocations/1";

    internal const string BodyTag = "dotproof/revocation/1/body";
    internal const string SealTag = "dotproof/revocation/1/seal";
    internal static readonly byte[] MlDsaContext = "dotproof-revocation/1"u8.ToArray();

    /// <summary>
    /// The revocation's hash, which its seal signs: the issuer's public keys and every revoked key id, in order, in
    /// the canonical encoding. Throws <see cref="ArgumentException"/> if a key id isn't 32 bytes.
    /// </summary>
    public static byte[] Hash(KeyRevocation revocation)
    {
        ArgumentNullException.ThrowIfNull(revocation);
        Canonical c = new Canonical(BodyTag)
            .Bytes(revocation.Issuer.MlDsa65).Bytes(revocation.Issuer.Ed25519)
            .U32((uint)revocation.RevokedKeyIds.Count);
        foreach (byte[] id in revocation.RevokedKeyIds) c.Digest(id);
        return c.Sha256();
    }

    public static string HashHex(KeyRevocation revocation) => Convert.ToHexStringLower(Hash(revocation));
}
