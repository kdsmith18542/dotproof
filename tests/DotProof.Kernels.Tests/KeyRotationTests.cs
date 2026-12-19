using DotProof.Model;
using DotProof.Model.Conformance;
using DotProof.Receipts;
using DotProof.Receipts.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>
/// Key rotation: the old key seals the new key's public keys and the new key co-seals, in the rotation domain.
/// A verifier that pins an old root key resolves trust through the chain; anything else — a tampered seal, a
/// swapped key, a rotation by an untrusted signer, a seal from the wrong domain — extends no trust. Rotation
/// adds keys; it never revokes a pinned root.
/// </summary>
public class KeyRotationTests
{
    private static string[] Ids(IReadOnlyList<ReceiptPublicKey> keys) => [.. keys.Select(k => k.KeyIdHex)];

    private static byte[] Flip(byte[] b, int index)
    {
        byte[] c = [.. b];
        c[index] ^= 1;
        return c;
    }

    private static bool ResolvesTo(SealedRotation rotation, ReceiptPublicKey root, ReceiptPublicKey wanted) =>
        Ids(KeyRotationVerifier.Resolve([rotation], [root])).Contains(wanted.KeyIdHex);

    [Fact]
    public void Trust_resolves_from_a_pinned_root_through_a_chain_in_any_order()
    {
        var a = ReceiptSigningKey.Generate();
        var b = ReceiptSigningKey.Generate();
        var c = ReceiptSigningKey.Generate();
        SealedRotation ab = a.SealRotation(b), bc = b.SealRotation(c);

        // Given backwards, resolution still reaches C from A, and only from A (or B for C).
        IReadOnlyList<ReceiptPublicKey> fromA = KeyRotationVerifier.Resolve([bc, ab], [a.PublicKey]);
        Assert.Equal([a.PublicKey.KeyIdHex, b.PublicKey.KeyIdHex, c.PublicKey.KeyIdHex], Ids(fromA));
        Assert.Equal([c.PublicKey.KeyIdHex], Ids(KeyRotationVerifier.Resolve([bc, ab], [c.PublicKey])));
        Assert.Equal([b.PublicKey.KeyIdHex, c.PublicKey.KeyIdHex], Ids(KeyRotationVerifier.Resolve([bc, ab], [b.PublicKey])));
        Assert.Empty(KeyRotationVerifier.Resolve([bc, ab], []));

        // A self-rotation and a cycle add nothing and terminate.
        Assert.Equal(2, KeyRotationVerifier.Resolve([ab, b.SealRotation(a), a.SealRotation(a)], [a.PublicKey]).Count);
    }

    [Fact]
    public void Rotated_keys_verify_receipts_and_manifests_like_roots()
    {
        var a = ReceiptSigningKey.Generate();
        var b = ReceiptSigningKey.Generate();
        var c = ReceiptSigningKey.Generate();
        IReadOnlyList<ReceiptPublicKey> trusted = KeyRotationVerifier.Resolve([a.SealRotation(b), b.SealRotation(c)], [a.PublicKey]);

        SealedReceipt receiptByC = c.Seal(Gate3Check.SyntheticGreedy(IsaPath.Scalar));
        Assert.True(Verifier.Verify(receiptByC, new VerifyOptions(trusted, Replay: ReplayMode.None)).Passed);
        Assert.False(Verifier.Verify(receiptByC, new VerifyOptions([a.PublicKey], Replay: ReplayMode.None)).Passed);

        // The synthetic model from Gate 4's checks, sealed by the middle key.
        (ModelManifest m, _) = Gate4Check.Build(Gate4Check.Synthetic);
        Assert.True(ManifestVerifier.Verify(b.Seal(m), new ManifestVerifyOptions(trusted)).Passed);
        Assert.False(ManifestVerifier.Verify(b.Seal(m), new ManifestVerifyOptions([a.PublicKey])).Passed);
    }

    [Fact]
    public void Tampered_or_untrusted_rotations_extend_no_trust()
    {
        var a = ReceiptSigningKey.Generate();
        var b = ReceiptSigningKey.Generate();
        var c = ReceiptSigningKey.Generate();
        var d = ReceiptSigningKey.Generate();
        var e = ReceiptSigningKey.Generate();
        SealedRotation good = a.SealRotation(b);
        Assert.True(ResolvesTo(good, a.PublicKey, b.PublicKey));

        // Either seal broken.
        Assert.False(ResolvesTo(good with { OldSeal = good.OldSeal with { MlDsa65Signature = Flip(good.OldSeal.MlDsa65Signature, 100) } }, a.PublicKey, b.PublicKey));
        Assert.False(ResolvesTo(good with { NewSeal = good.NewSeal with { Ed25519Signature = Flip(good.NewSeal.Ed25519Signature, 3) } }, a.PublicKey, b.PublicKey));

        // The new key swapped after sealing: both seals are over the old hash, so neither verifies.
        var swapped = new SealedRotation(new KeyRotation(a.PublicKey, c.PublicKey), good.OldSeal, good.NewSeal);
        Assert.False(ResolvesTo(swapped, a.PublicKey, c.PublicKey));

        // Genuinely signed, but by a signer nobody pinned.
        Assert.False(ResolvesTo(d.SealRotation(e), a.PublicKey, e.PublicKey));

        // Co-signed by the wrong key entirely.
        byte[] hash = RotationFormat.Hash(good.Rotation);
        var wrongCoSeal = new SealedRotation(good.Rotation, good.OldSeal, c.Sign(SealDomain.Rotation, hash));
        Assert.False(ResolvesTo(wrongCoSeal, a.PublicKey, b.PublicKey));

        // A receipt-domain seal is not a rotation seal, even from the right key over the right hash.
        var crossed = new SealedRotation(good.Rotation, a.Sign(SealDomain.Receipt, hash), good.NewSeal);
        Assert.False(ResolvesTo(crossed, a.PublicKey, b.PublicKey));
    }

    [Fact]
    public void Rotation_files_round_trip_and_reject_tampering()
    {
        var a = ReceiptSigningKey.Generate();
        var b = ReceiptSigningKey.Generate();
        SealedRotation good = a.SealRotation(b);
        string json = ReceiptFile.WriteRotation(good);

        SealedRotation read = ReceiptFile.ReadRotation(json);
        Assert.Equal(RotationFormat.HashHex(good.Rotation), RotationFormat.HashHex(read.Rotation));
        Assert.True(read.Rotation.OldKey.SameKey(a.PublicKey) && read.Rotation.NewKey.SameKey(b.PublicKey));
        Assert.True(read.OldSealValid() && read.NewSealValid());
        Assert.Contains(RotationFormat.Format, json);

        // Stored hash left stale, unknown format, a key_id that doesn't match its keys, and a truncated signature.
        string otherHash = RotationFormat.HashHex(ReceiptSigningKey.Generate().SealRotation(ReceiptSigningKey.Generate()).Rotation);
        Assert.Throws<InvalidDataException>(() => ReceiptFile.ReadRotation(json.Replace(RotationFormat.HashHex(good.Rotation), otherHash)));
        Assert.Throws<InvalidDataException>(() => ReceiptFile.ReadRotation(json.Replace(RotationFormat.Format, "dotproof-key-rotation/9")));
        string otherId = ReceiptSigningKey.Generate().PublicKey.KeyIdHex;
        Assert.Throws<InvalidDataException>(() => ReceiptFile.ReadRotation(json.Replace(b.PublicKey.KeyIdHex, otherId)));
        // Truncate the old seal's ML-DSA-65 signature in the file text (spliced by position, because the JSON
        // writer escapes characters in the base64 value, so the raw value may not appear verbatim).
        const string marker = "\"ml_dsa_65_signature\": \"";
        int start = json.IndexOf(marker, StringComparison.Ordinal) + marker.Length;
        int end = json.IndexOf('"', start);
        string truncated = json[..start] + "AAAA" + json[end..];
        Assert.Throws<InvalidDataException>(() => ReceiptFile.ReadRotation(truncated));
    }
}
