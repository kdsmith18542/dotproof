using System.Security.Cryptography;

namespace DotProof.Receipts;

/// <summary>
/// A link between two receipts: the head hash of the previous receipt and the head hash of the next one. Sealed
/// by a signer, it asserts that the next receipt was issued after the previous one in that signer's sequence.
/// Receipts themselves are unchanged — chaining is this separate statement, so old receipts link as well as new.
/// </summary>
public sealed record ReceiptLink(byte[] PreviousHead, byte[] NextHead);

/// <summary>A receipt link with its seal (both signatures, in the link domain).</summary>
public sealed record SealedReceiptLink(ReceiptLink Link, ReceiptSeal Seal)
{
    /// <summary>Whether the seal is valid for this link.</summary>
    public bool SealValid()
    {
        byte[] hash;
        try { hash = ReceiptLinkFormat.Hash(Link); }
        catch (ArgumentException) { return false; }
        return Try(() => Seal.MlDsa65Valid(SealDomain.Link, hash)) && Try(() => Seal.Ed25519Valid(SealDomain.Link, hash));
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
/// The receipt-link format. Links are sealed like receipts, manifests, rotations and revocations, with both
/// ML-DSA-65 and Ed25519 and the same keys, but over a different tag and ML-DSA-65 context
/// (<c>dotproof-receipt-link/1</c>), so no seal can be passed off as another kind.
/// </summary>
public static class ReceiptLinkFormat
{
    public const string Format = "dotproof-receipt-link/1";

    internal const string BodyTag = "dotproof/receipt-link/1/body";
    internal const string SealTag = "dotproof/receipt-link/1/seal";
    internal static readonly byte[] MlDsaContext = "dotproof-receipt-link/1"u8.ToArray();

    /// <summary>The link's hash, which its seal signs: both receipt heads, in order. Throws if a head isn't 32 bytes.</summary>
    public static byte[] Hash(ReceiptLink link)
    {
        ArgumentNullException.ThrowIfNull(link);
        return new Canonical(BodyTag).Digest(link.PreviousHead).Digest(link.NextHead).Sha256();
    }

    public static string HashHex(ReceiptLink link) => Convert.ToHexStringLower(Hash(link));
}

/// <summary>
/// Checks a chain of receipts against their links: there is one link between each consecutive pair (in the order
/// given), every link is sealed by a trusted key, and every link's heads are exactly those receipts' heads. This
/// proves the linking signer asserted this order; it does not prove when, and the signer could seal a competing
/// link elsewhere — it proves no one without the key can forge or quietly re-order the chain.
/// </summary>
public static class ReceiptLinkVerifier
{
    public static VerifyResult Verify(IReadOnlyList<SealedReceipt> receipts, IReadOnlyList<SealedReceiptLink> links, IReadOnlyList<ReceiptPublicKey> trusted)
    {
        ArgumentNullException.ThrowIfNull(receipts);
        ArgumentNullException.ThrowIfNull(links);
        ArgumentNullException.ThrowIfNull(trusted);
        var checks = new List<VerifyCheck>();
        void Add(string name, bool ok, string detail) => checks.Add(new VerifyCheck(name, ok, detail));

        bool countOk = receipts.Count >= 2 && links.Count == receipts.Count - 1;
        Add("link count", countOk, countOk
            ? $"{links.Count} link(s) for {receipts.Count} receipts"
            : $"{links.Count} link(s) for {receipts.Count} receipts; a chain needs at least two receipts and one link between each consecutive pair");

        int pairs = Math.Min(links.Count, Math.Max(0, receipts.Count - 1));
        for (int i = 0; i < pairs; i++)
        {
            SealedReceiptLink link = links[i];
            bool trustedSeal = trusted.Any(k => k.SameKey(link.Seal.PublicKey));
            Add($"link {i} trusted seal", trustedSeal, trustedSeal
                ? $"key {link.Seal.PublicKey.KeyIdHex[..16]}"
                : $"key {link.Seal.PublicKey.KeyIdHex[..16]} is not trusted");
            bool valid = link.SealValid();
            Add($"link {i} seal", valid, valid ? "valid" : "INVALID for this link");
            bool connects = CryptographicOperations.FixedTimeEquals(link.Link.PreviousHead, receipts[i].Chain.HeadHash())
                && CryptographicOperations.FixedTimeEquals(link.Link.NextHead, receipts[i + 1].Chain.HeadHash());
            Add($"link {i} connects receipts {i} and {i + 1}", connects, connects
                ? "both heads match"
                : "the link's heads are not these receipts' heads, in this order");
        }
        return new VerifyResult(checks);
    }
}
