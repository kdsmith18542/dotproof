using System.Globalization;
using System.Security.Cryptography;
using DotProof.Receipts;

namespace DotProof.Tools;

internal sealed partial class Commands
{
    private int Stamp()
    {
        if (OperatingSystem.IsBrowser()) throw new ArgumentException("stamp needs the network; run it outside WebAssembly.");
        if (_options.Files.Count == 0) throw new ArgumentException("stamp needs at least one file.");
        foreach (string file in _options.Files)
            if (File.Exists(file + ".ots")) throw new IOException($"{file}.ots already exists; not overwriting it.");
        using var calendars = new Calendars(_options.List("--calendars"));
        foreach (string file in _options.Files)
        {
            byte[] hash = SHA256.HashData(File.ReadAllBytes(file));
            _out.WriteLine($"{file}: SHA-256 {Convert.ToHexStringLower(hash)}");
            OtsProof proof = calendars.Stamp(hash, _out.WriteLine);
            using (var f = new FileStream(file + ".ots", FileMode.CreateNew)) f.Write(proof.ToArray());
            _out.WriteLine($"Wrote {file}.ots. It proves nothing yet: run upgrade on it in a few hours, and keep {file} exactly as it is.");
        }
        return 0;
    }

    private int Upgrade()
    {
        if (OperatingSystem.IsBrowser()) throw new ArgumentException("upgrade needs the network; run it outside WebAssembly.");
        if (_options.Files.Count == 0) throw new ArgumentException("upgrade needs at least one .ots file.");
        using var calendars = new Calendars(_options.List("--calendars"));
        int waiting = 0;
        foreach (string file in _options.Files)
        {
            OtsProof proof = ReadProof(file);
            _out.WriteLine(file);
            bool wasFinished = proof.Root.Attestations().Any(a => a.Attestation.BitcoinHeight is not null);
            if (!wasFinished && !calendars.Upgrade(proof, _out.WriteLine)) { waiting++; continue; }
            if (!wasFinished)
            {
                // Read the new proof back before it replaces the old one, and replace it in one step.
                byte[] bytes = proof.ToArray();
                OtsProof.Parse(bytes);
                string part = file + ".part";
                File.WriteAllBytes(part, bytes);
                File.Move(part, file, overwrite: true);
            }
            IEnumerable<uint> heights = proof.Root.Attestations().Where(a => a.Attestation.BitcoinHeight is not null).Select(a => a.Attestation.BitcoinHeight!.Value).Distinct().Order();
            _out.WriteLine($"  Finished: Bitcoin block {string.Join(" or ", heights)}. To check it, verify needs that block's header (--blocks).");
        }
        return waiting == 0 ? 0 : 1;
    }

    private static OtsProof ReadProof(string file)
    {
        byte[] bytes = File.ReadAllBytes(file);
        try { return OtsProof.Parse(bytes); }
        catch (Exception e) when (e is InvalidDataException or ArgumentException) { throw new InvalidDataException($"{file}: {e.Message}", e); }
    }

    // Checks that every receipt has a timestamp and every timestamp is for one of the receipts. Returns how many aren't so.
    private int CheckTimestamps(IReadOnlyList<string> files, List<byte[]> receipts, List<(string File, OtsProof Proof)> stamps,
        IReadOnlyDictionary<uint, BitcoinHeader> blocks, ulong minDifficulty)
    {
        int bad = 0;
        var used = new HashSet<string>();
        for (int i = 0; i < files.Count; i++)
        {
            byte[] hash = SHA256.HashData(receipts[i]);
            var mine = stamps.Where(s => s.Proof.FileSha256.AsSpan().SequenceEqual(hash)).ToList();
            if (mine.Count == 0)
            {
                bad++;
                _out.WriteLine($"FAIL timestamp of {files[i]}: none of the timestamps is for this file, or it was changed or saved again since");
            }
            foreach (var (stampFile, proof) in mine)
            {
                used.Add(stampFile);
                TimestampResult t = TimestampVerifier.Verify(receipts[i], proof, blocks, minDifficulty);
                if (!t.Result.Passed) bad++;
                Report($"timestamp of {files[i]}", t.Result, t.Result.Passed
                    ? $": it existed by {t.ExistedBy!.Value.UtcDateTime.ToString("yyyy-MM-dd HH:mm", CultureInfo.InvariantCulture)} UTC, give or take two hours (Bitcoin block {t.Height})" : "");
            }
        }
        foreach (var (stampFile, _) in stamps.Where(s => !used.Contains(s.File)))
        {
            bad++;
            _out.WriteLine($"FAIL {stampFile}: it is for none of these receipts");
        }
        return bad;
    }
}
