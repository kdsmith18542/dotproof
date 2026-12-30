using System.Buffers.Binary;
using System.Globalization;
using System.Numerics;
using System.Security.Cryptography;

namespace DotProof.Receipts;

/// <summary>A Bitcoin block header: 80 bytes, of which a timestamp needs the Merkle root, the time and the proof of work.</summary>
public sealed class BitcoinHeader
{
    public const int Size = 80;

    // Difficulty 1: the easiest target Bitcoin's main chain allows.
    private static readonly BigInteger Difficulty1Target = new BigInteger(0xffff) << 208;

    private readonly byte[] _hash;

    /// <summary>The Merkle root, in the byte order the header holds it (block explorers show it reversed).</summary>
    public byte[] MerkleRoot { get; }

    /// <summary>When the miner says it made the block. Bitcoin's rules keep this within about two hours of the real time.</summary>
    public DateTimeOffset Time { get; }

    private readonly uint _bits;

    /// <summary>The block hash as block explorers and Bitcoin Core show it.</summary>
    public string HashHex => Convert.ToHexStringLower([.. _hash.Reverse()]);

    public BitcoinHeader(byte[] header)
    {
        ArgumentNullException.ThrowIfNull(header);
        if (header.Length != Size) throw new ArgumentException($"A Bitcoin block header is {Size} bytes.", nameof(header));
        _hash = SHA256.HashData(SHA256.HashData(header));
        MerkleRoot = header[36..68];
        Time = DateTimeOffset.FromUnixTimeSeconds(BinaryPrimitives.ReadUInt32LittleEndian(header.AsSpan(68)));
        _bits = BinaryPrimitives.ReadUInt32LittleEndian(header.AsSpan(72));
    }

    /// <summary>
    /// Whether the header's hash meets the target the header states, and that target is at least
    /// <paramref name="minDifficulty"/> times as hard as Bitcoin's easiest.
    /// </summary>
    public bool HasWork(ulong minDifficulty)
    {
        // The target is a floating-point number: a 23-bit mantissa, a sign bit that must be clear and a power of 256.
        int exponent = (int)(_bits >> 24);
        uint mantissa = _bits & 0x7fffff;
        if ((_bits & 0x800000) != 0 || mantissa == 0 || exponent is < 3 or > 32) return false;
        BigInteger target = new BigInteger(mantissa) << (8 * (exponent - 3));
        return new BigInteger(_hash, isUnsigned: true, isBigEndian: false) <= target && target * minDifficulty <= Difficulty1Target;
    }

    /// <summary>
    /// Reads a list of block headers: one per line, the block's height and the header as 160 hex digits. Empty lines and
    /// lines starting with # are skipped. The list is a trust input, like a public key: whoever gives it decides which
    /// blocks count.
    /// </summary>
    public static IReadOnlyDictionary<uint, BitcoinHeader> ReadList(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        var headers = new Dictionary<uint, BitcoinHeader>();
        int number = 0;
        foreach (string raw in text.Split('\n'))
        {
            number++;
            string line = raw.Trim();
            if (line.Length == 0 || line[0] == '#') continue;
            string[] parts = line.Split([' ', '\t'], StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length != 2 || !uint.TryParse(parts[0], NumberStyles.None, CultureInfo.InvariantCulture, out uint height)
                || parts[1].Length != 2 * Size || !parts[1].All(char.IsAsciiHexDigit))
                throw new InvalidDataException($"Line {number} of the block headers isn't a height and {2 * Size} hex digits.");
            if (!headers.TryAdd(height, new BitcoinHeader(Convert.FromHexString(parts[1]))))
                throw new InvalidDataException($"The block headers list block {height} twice.");
        }
        return headers;
    }
}

/// <summary>What checking a timestamp found.</summary>
/// <param name="ExistedBy">The block's time, by which the file existed; null if the check failed.</param>
/// <param name="Height">That block's height; null if the check failed.</param>
public sealed record TimestampResult(VerifyResult Result, DateTimeOffset? ExistedBy, uint? Height);

/// <summary>
/// Checks that a file existed by the time of a Bitcoin block: the proof starts from this file's SHA-256 and its steps end
/// at the Merkle root of a block header the verifier trusts. It proves the latest time the file can have been made, not
/// the earliest, and nothing about who made it; for a receipt, <see cref="Verifier"/> checks that. Since the file holds
/// the seal, the signatures existed by then too.
/// </summary>
public static class TimestampVerifier
{
    /// <summary>
    /// The least difficulty a block header must show. Bitcoin's main chain has been above this since late 2019, so it accepts every
    /// block DotProof can have been timestamped in, and makes a header invented for a false time cost real mining.
    /// </summary>
    public const ulong DefaultMinDifficulty = 10_000_000_000_000;

    public static TimestampResult Verify(byte[] file, OtsProof proof, IReadOnlyDictionary<uint, BitcoinHeader> headers, ulong minDifficulty = DefaultMinDifficulty)
    {
        ArgumentNullException.ThrowIfNull(file);
        ArgumentNullException.ThrowIfNull(proof);
        ArgumentNullException.ThrowIfNull(headers);
        var checks = new List<VerifyCheck>();
        bool covers = CryptographicOperations.FixedTimeEquals(SHA256.HashData(file), proof.FileSha256);
        checks.Add(new("timestamp covers this file", covers, covers ? "SHA-256 matches"
            : "the timestamp is for another file, or the file was changed or saved again since"));

        (BitcoinHeader Header, uint Height)? best = null;
        var problems = new List<string>();
        bool pending = false;
        foreach (var (node, attestation) in proof.Root.Attestations())
        {
            pending |= attestation.CalendarUri is not null;
            if (attestation.BitcoinHeight is not uint height) continue;
            if (!headers.TryGetValue(height, out BitcoinHeader? header)) problems.Add($"the header of Bitcoin block {height} is needed and wasn't given");
            else if (!header.MerkleRoot.AsSpan().SequenceEqual(node.Message)) problems.Add($"the proof doesn't lead to the header given for block {height}");
            else if (!header.HasWork(minDifficulty)) problems.Add($"the header given for block {height} lacks the proof of work of a Bitcoin block");
            else if (best is null || header.Time < best.Value.Header.Time) best = (header, height);
        }
        checks.Add(new("Bitcoin block", best is not null,
            best is { } b ? $"in block {b.Height} ({b.Header.HashHex}), {b.Header.Time.UtcDateTime.ToString("yyyy-MM-dd HH:mm", CultureInfo.InvariantCulture)} UTC"
            : problems.Count > 0 ? string.Join("; ", problems.Distinct())
            : pending ? "not in a Bitcoin block yet; upgrade it once it is" : "the proof leads to no Bitcoin block"));
        var result = new VerifyResult(checks);
        return result.Passed ? new(result, best!.Value.Header.Time, best.Value.Height) : new(result, null, null);
    }
}
