using DotProof.Kernels;
using DotProof.Receipts;
using DotProof.Receipts.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>
/// Receipt links: a signer seals the head of one receipt followed by the head of the next, chaining receipts
/// without changing them. A chain verifies only with one trusted-sealed link between each consecutive pair, in
/// order; tampered seals, wrong heads, wrong order, untrusted linkers and cross-domain seals all fail.
/// </summary>
public class ReceiptLinkTests
{
    private static SealedReceipt[] SyntheticReceipts(ReceiptSigningKey key) =>
    [
        key.Seal(Gate3Check.SyntheticGreedy(IsaPath.Scalar)),
        key.Seal(Gate3Check.SyntheticSampled(IsaPath.Scalar)),
        key.Seal(Recorder.Record(Gate3Check.Synthetic, [1, 5, 77, 300], 4, stopAtBos: false)),
    ];

    private static SealedReceiptLink Link(ReceiptSigningKey by, SealedReceipt previous, SealedReceipt next) =>
        by.Seal(new ReceiptLink(previous.Chain.HeadHash(), next.Chain.HeadHash()));

    private static byte[] Flip(byte[] b, int index)
    {
        byte[] c = [.. b];
        c[index] ^= 1;
        return c;
    }

    [Fact]
    public void A_linked_chain_verifies_and_a_rotated_linker_counts_through_the_root()
    {
        var a = ReceiptSigningKey.Generate();
        var b = ReceiptSigningKey.Generate();
        SealedReceipt[] receipts = SyntheticReceipts(b);
        SealedReceiptLink[] links = [Link(b, receipts[0], receipts[1]), Link(b, receipts[1], receipts[2])];

        Assert.True(ReceiptLinkVerifier.Verify(receipts, links, [b.PublicKey]).Passed);
        Assert.False(ReceiptLinkVerifier.Verify(receipts, links, [a.PublicKey]).Passed);

        // The link does not have to be sealed by the receipts' signer — only by a trusted key. Through a
        // rotation from the pinned root, the successor's links count.
        var trusted = KeyRotationVerifier.Resolve([a.SealRotation(b)], [a.PublicKey]);
        Assert.True(ReceiptLinkVerifier.Verify(receipts, links, trusted).Passed);
    }

    [Fact]
    public void Broken_chains_are_rejected()
    {
        var a = ReceiptSigningKey.Generate();
        var stranger = ReceiptSigningKey.Generate();
        SealedReceipt[] receipts = SyntheticReceipts(a);
        SealedReceiptLink good = Link(a, receipts[0], receipts[1]);

        // Wrong order, a missing link, a self-link in place of the real one, and a stranger's link.
        Assert.False(ReceiptLinkVerifier.Verify([receipts[1], receipts[0]], [good], [a.PublicKey]).Passed);
        Assert.False(ReceiptLinkVerifier.Verify(receipts, [good], [a.PublicKey]).Passed);
        var self = a.Seal(new ReceiptLink(receipts[0].Chain.HeadHash(), receipts[0].Chain.HeadHash()));
        Assert.False(ReceiptLinkVerifier.Verify([receipts[0], receipts[1]], [self], [a.PublicKey]).Passed);
        Assert.False(ReceiptLinkVerifier.Verify([receipts[0], receipts[1]], [Link(stranger, receipts[0], receipts[1])], [a.PublicKey]).Passed);

        // A flipped signature, a head swapped after sealing, and a receipt seal reused as a link seal.
        Assert.False(ReceiptLinkVerifier.Verify([receipts[0], receipts[1]],
            [good with { Seal = good.Seal with { Ed25519Signature = Flip(good.Seal.Ed25519Signature, 5) } }], [a.PublicKey]).Passed);
        var swapped = good with { Link = new ReceiptLink(receipts[0].Chain.HeadHash(), receipts[2].Chain.HeadHash()) };
        Assert.False(ReceiptLinkVerifier.Verify([receipts[0], receipts[1]], [swapped], [a.PublicKey]).Passed);
        var crossed = new SealedReceiptLink(good.Link, a.Seal(receipts[0].Chain).Seal);
        Assert.False(ReceiptLinkVerifier.Verify([receipts[0], receipts[1]], [crossed], [a.PublicKey]).Passed);
    }

    [Fact]
    public void Link_files_round_trip_and_reject_tampering()
    {
        var a = ReceiptSigningKey.Generate();
        SealedReceipt[] receipts = SyntheticReceipts(a);
        SealedReceiptLink good = Link(a, receipts[0], receipts[1]);
        string json = ReceiptFile.WriteReceiptLink(good);

        SealedReceiptLink read = ReceiptFile.ReadReceiptLink(json);
        Assert.Equal(ReceiptLinkFormat.HashHex(good.Link), ReceiptLinkFormat.HashHex(read.Link));
        Assert.True(read.SealValid());
        Assert.Contains(ReceiptLinkFormat.Format, json);

        // Stored hash left stale, unknown format, and a head that isn't 64 hex digits.
        string otherHash = ReceiptLinkFormat.HashHex(new ReceiptLink(receipts[1].Chain.HeadHash(), receipts[0].Chain.HeadHash()));
        Assert.Throws<InvalidDataException>(() => ReceiptFile.ReadReceiptLink(json.Replace(ReceiptLinkFormat.HashHex(good.Link), otherHash)));
        Assert.Throws<InvalidDataException>(() => ReceiptFile.ReadReceiptLink(json.Replace(ReceiptLinkFormat.Format, "dotproof-receipt-link/9")));
        string head = Convert.ToHexStringLower(receipts[0].Chain.HeadHash());
        Assert.Throws<InvalidDataException>(() => ReceiptFile.ReadReceiptLink(json.Replace(head, head[..62])));
    }
}
