using DotProof.Receipts;

namespace DotProof.Tools;

internal sealed partial class Commands
{
    private int KeyGen()
    {
        string dir = Need("--out", "the directory to write the keys to");
        string? password = Password();
        Directory.CreateDirectory(dir);
        string secret = Path.Combine(dir, "signing-key.json"), pub = Path.Combine(dir, "public-key.json");
        if (File.Exists(secret) || File.Exists(pub)) throw new IOException($"{dir} already has a key; not overwriting it.");
        var key = ReceiptSigningKey.Generate();
        var secretFile = new FileStreamOptions { Mode = FileMode.CreateNew, Access = FileAccess.Write };
        if (!OperatingSystem.IsWindows() && !OperatingSystem.IsBrowser()) secretFile.UnixCreateMode = UnixFileMode.UserRead | UnixFileMode.UserWrite;
        using (var w = new StreamWriter(secret, secretFile)) w.Write(password is null ? ReceiptFile.WriteSigningKey(key) : ReceiptFile.WriteSigningKey(key, password));
        File.WriteAllText(pub, ReceiptFile.WritePublicKey(key.PublicKey));
        _out.WriteLine($"Key id {key.PublicKey.KeyIdHex}");
        _out.WriteLine(password is null
            ? $"Wrote {secret} (keep it secret; it is not encrypted) and {pub} (give it to verifiers)."
            : $"Wrote {secret} (encrypted under the password from the environment; keep both secret) and {pub} (give it to verifiers).");
        return 0;
    }

    private int Rotate()
    {
        string output = Output("--out", "the rotation file to write");
        ReceiptSigningKey oldKey = SigningKey("--old-key"), newKey = SigningKey("--new-key");
        WriteOutput(output, ReceiptFile.WriteRotation(oldKey.SealRotation(newKey)));
        _out.WriteLine($"Wrote {output}: {oldKey.PublicKey.KeyIdHex[..16]} -> {newKey.PublicKey.KeyIdHex[..16]} (sealed by both keys)");
        return 0;
    }

    private int Revoke()
    {
        string output = Output("--out", "the revocation file to write");
        Need("--revoke", "the key ids to revoke");
        byte[][] ids = [.. _options.List("--revoke").Order().Select(ParseKeyId)];
        ReceiptSigningKey key = SigningKey();
        WriteOutput(output, ReceiptFile.WriteRevocation(key.Seal(new KeyRevocation(key.PublicKey, ids))));
        _out.WriteLine($"Wrote {output}: {key.PublicKey.KeyIdHex[..16]} revokes {ids.Length} key(s) ({string.Join(", ", ids.Select(id => Convert.ToHexStringLower(id)[..12]))})");
        return 0;
    }

    private static byte[] ParseKeyId(string s) =>
        s.Length == 64 && s.All(char.IsAsciiHexDigit) ? Convert.FromHexString(s)
            : throw new ArgumentException($"--revoke value {s} is not a key id (64 hex digits).");

    private int Link()
    {
        string output = Output("--out", "the link file to write");
        SealedReceipt previous = ReadFile(Need("--previous", "the earlier receipt"), ReceiptFile.Read, MaxLargeFile), next = ReadFile(Need("--next", "the later receipt"), ReceiptFile.Read, MaxLargeFile);
        ReceiptSigningKey key = SigningKey();
        SealedReceiptLink link = key.Seal(new ReceiptLink(previous.Chain.HeadHash(), next.Chain.HeadHash()));
        WriteOutput(output, ReceiptFile.WriteReceiptLink(link));
        _out.WriteLine($"Wrote {output}: {Convert.ToHexStringLower(previous.Chain.HeadHash())[..16]} -> {Convert.ToHexStringLower(next.Chain.HeadHash())[..16]} sealed by {key.PublicKey.KeyIdHex[..16]}");
        return 0;
    }
}
