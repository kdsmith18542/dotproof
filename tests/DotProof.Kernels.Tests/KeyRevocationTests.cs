using DotProof.Receipts;
using DotProof.Receipts.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>
/// Revocation: a pinned root can revoke listed key ids with a sealed statement, and resolution then drops
/// exactly those keys. A revocation by any other key, or with a broken seal, changes nothing; revoking a root
/// itself retires it while keys rotated-to from it stay (planned retirement); unpinning the root instead drops
/// the whole subtree.
/// </summary>
public class KeyRevocationTests
{
    private static SealedRevocation Revoke(ReceiptSigningKey issuer, params ReceiptSigningKey[] victims) =>
        issuer.Seal(new KeyRevocation(issuer.PublicKey, [.. victims.Select(v => v.PublicKey.KeyId)]));

    private static IReadOnlyList<ReceiptPublicKey> Resolve(ReceiptSigningKey root, SealedRotation[] rotations, params SealedRevocation[] revocations) =>
        KeyRotationVerifier.Resolve(rotations, [root.PublicKey], revocations);

    private static bool Trusted(IReadOnlyList<ReceiptPublicKey> keys, ReceiptSigningKey key) =>
        keys.Any(k => k.SameKey(key.PublicKey));

    private static byte[] Flip(byte[] b, int index)
    {
        byte[] c = [.. b];
        c[index] ^= 1;
        return c;
    }

    [Fact]
    public void A_root_can_revoke_a_rotated_key_and_its_receipts_stop_verifying()
    {
        var a = ReceiptSigningKey.Generate();
        var b = ReceiptSigningKey.Generate();
        SealedRotation ab = a.SealRotation(b);
        SealedReceipt byB = b.Seal(Gate3Check.SyntheticGreedy(DotProof.Kernels.IsaPath.Scalar));

        var trusted = Resolve(a, [ab], Revoke(a, b));
        Assert.True(Trusted(trusted, a));
        Assert.False(Trusted(trusted, b));
        Assert.False(Verifier.Verify(byB, new VerifyOptions(trusted, Replay: ReplayMode.None)).Passed);
        Assert.True(Verifier.Verify(byB, new VerifyOptions([a.PublicKey, b.PublicKey], Replay: ReplayMode.None)).Passed);
    }

    [Fact]
    public void A_root_revoking_itself_retires_it_but_keeps_keys_rotated_to_from_it()
    {
        var a = ReceiptSigningKey.Generate();
        var b = ReceiptSigningKey.Generate();
        var trusted = Resolve(a, [a.SealRotation(b)], Revoke(a, a));
        Assert.False(Trusted(trusted, a));
        Assert.True(Trusted(trusted, b));

        // Unpinning the root instead drops the subtree the root anchored.
        var unpinned = Resolve(b, [], Revoke(a, a));
        Assert.False(Trusted(unpinned, a));
        Assert.True(Trusted(unpinned, b));
    }

    [Fact]
    public void Revocations_by_non_roots_or_with_broken_seals_change_nothing()
    {
        var a = ReceiptSigningKey.Generate();
        var b = ReceiptSigningKey.Generate();
        var stranger = ReceiptSigningKey.Generate();
        SealedRotation ab = a.SealRotation(b);

        // The rotated-to key cannot revoke its root, and a stranger cannot revoke anyone.
        Assert.True(Trusted(Resolve(a, [ab], Revoke(b, a)), a));
        Assert.True(Trusted(Resolve(a, [ab], Revoke(stranger, b)), b));

        // A root's revocation with a broken seal (or listing some other key) revokes nothing.
        SealedRevocation good = Revoke(a, b);
        var broken = good with { Seal = good.Seal with { MlDsa65Signature = Flip(good.Seal.MlDsa65Signature, 7) } };
        Assert.True(Trusted(Resolve(a, [ab], broken), b));
        Assert.True(Trusted(Resolve(a, [ab], Revoke(a, stranger)), b));

        // Sealing someone else's revocation statement with your own key is refused.
        Assert.Throws<ArgumentException>(() => b.Seal(new KeyRevocation(a.PublicKey, [b.PublicKey.KeyId])));
    }

    [Fact]
    public void Revocation_files_round_trip_and_reject_tampering()
    {
        var a = ReceiptSigningKey.Generate();
        var b = ReceiptSigningKey.Generate();
        SealedRevocation good = Revoke(a, b);
        string json = ReceiptFile.WriteRevocation(good);

        SealedRevocation read = ReceiptFile.ReadRevocation(json);
        Assert.Equal(RevocationFormat.HashHex(good.Revocation), RevocationFormat.HashHex(read.Revocation));
        Assert.True(read.Revocation.Issuer.SameKey(a.PublicKey));
        Assert.Equal(new[] { b.PublicKey.KeyIdHex }, read.Revocation.RevokedKeyIds.Select(Convert.ToHexStringLower).ToArray());
        Assert.True(read.SealValid());
        Assert.Contains(RevocationFormat.Format, json);
        Assert.Equal(new[] { a.PublicKey.KeyIdHex }, new[] { read.Revocation.Issuer.KeyIdHex });

        // Stored hash left stale, unknown format, and a revoked id that isn't 64 hex digits.
        string otherHash = RevocationFormat.HashHex(Revoke(a, a).Revocation);
        Assert.Throws<InvalidDataException>(() => ReceiptFile.ReadRevocation(json.Replace(RevocationFormat.HashHex(good.Revocation), otherHash)));
        Assert.Throws<InvalidDataException>(() => ReceiptFile.ReadRevocation(json.Replace(RevocationFormat.Format, "dotproof-key-revocations/9")));
        Assert.Throws<InvalidDataException>(() => ReceiptFile.ReadRevocation(json.Replace(b.PublicKey.KeyIdHex, b.PublicKey.KeyIdHex[..62])));
    }
}
