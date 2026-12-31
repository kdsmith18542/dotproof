using System.Security.Cryptography;
using System.Text;

namespace DotProof.Receipts;

/// <summary>
/// A standard OpenTimestamps proof (an <c>.ots</c> file): steps that lead from a file's SHA-256 to values that a
/// calendar server or the Bitcoin blockchain has recorded. A finished proof ends at the Merkle root in a Bitcoin block
/// header, so the file existed before that block was mined. There is no signature anywhere in it: a false proof needs a
/// break of SHA-256, or a Bitcoin block mined to fit. Any OpenTimestamps client can make, finish and check these files.
/// </summary>
/// <remarks>
/// The format is python-opentimestamps' <c>DetachedTimestampFile</c>, version 1. This reader accepts SHA-256 as the only
/// hash. The format also has SHA-1, RIPEMD-160 and Keccak-256 steps, which calendars don't use; a proof through a hash
/// with known collisions could be made to fit two files, so a file with such a step is refused.
/// </remarks>
public sealed class OtsProof
{
    /// <summary>The largest file read. Real proofs are a few KB.</summary>
    public const int MaxFileSize = 1 << 20;

    private static readonly byte[] Magic = [0, .. "OpenTimestamps"u8, 0, 0, .. "Proof"u8, 0, 0xbf, 0x89, 0xe2, 0xe8, 0x84, 0xe8, 0x92, 0x94];
    private const byte MajorVersion = 1;

    /// <summary>The proof's steps, starting from the file's SHA-256.</summary>
    public OtsNode Root { get; }

    /// <summary>SHA-256 of the file this proof is for.</summary>
    public byte[] FileSha256 => Root.Message;

    public OtsProof(OtsNode root)
    {
        ArgumentNullException.ThrowIfNull(root);
        if (root.Message.Length != 32) throw new ArgumentException("A proof starts from a 32-byte SHA-256.", nameof(root));
        Root = root;
    }

    /// <summary>
    /// Parses an <c>.ots</c> file. Throws <see cref="InvalidDataException"/> if it is malformed. Computes every step, but
    /// doesn't check any block; <see cref="TimestampVerifier"/> does.
    /// </summary>
    public static OtsProof Parse(byte[] file)
    {
        ArgumentNullException.ThrowIfNull(file);
        if (file.Length > MaxFileSize) throw new InvalidDataException($"The timestamp is {file.Length} bytes; the most read is {MaxFileSize}.");
        if (!file.AsSpan().StartsWith(Magic)) throw new InvalidDataException("Not an OpenTimestamps file.");
        var r = new OtsReader(file, Magic.Length);
        byte version = r.Byte();
        if (version != MajorVersion) throw new InvalidDataException($"Unknown OpenTimestamps file version {version}.");
        byte hash = r.Byte();
        if (hash != OtsOp.Sha256Tag) throw new InvalidDataException($"The timestamp is over a hash of the file that isn't SHA-256 ({OtsOp.Name(hash)}).");
        OtsNode root = OtsNode.Read(r, r.Bytes(32), 0);
        r.End();
        return new OtsProof(root);
    }

    public byte[] ToArray()
    {
        var ms = new MemoryStream();
        ms.Write(Magic);
        ms.WriteByte(MajorVersion);
        ms.WriteByte(OtsOp.Sha256Tag);
        ms.Write(Root.Message);
        Root.Write(ms);
        return ms.ToArray();
    }
}

/// <summary>
/// One value in a proof, with the claims made about it and the steps that lead on from it. A proof is a tree of these.
/// </summary>
public sealed class OtsNode
{
    // The limits python-opentimestamps sets, so that every proof read here can be read there and the other way round.
    private const int MaxDepth = 256;
    private const int MaxMessage = 4096;

    // Every value of a proof is kept, and a 3-byte step can make one of 4 KB. This is hundreds of times what a real proof takes.
    private const long MaxTotal = 1 << 26;
    private const byte Fork = 0xff, AttestationTag = 0x00;

    private readonly List<(OtsAttestation? Attestation, OtsOp? Op, OtsNode? Next)> _branches = [];

    /// <summary>The value: what the attestations here attest to.</summary>
    public byte[] Message { get; }

    public OtsNode(byte[] message)
    {
        ArgumentNullException.ThrowIfNull(message);
        if (message.Length > MaxMessage) throw new InvalidDataException($"A timestamp step gives {message.Length} bytes; the most allowed is {MaxMessage}.");
        Message = [.. message];
    }

    // Steps from the start of the proof to here.
    private int Depth { get; init; }

    /// <summary>Follows a step from here, adding it if it isn't there yet.</summary>
    public OtsNode Then(OtsOp op)
    {
        ArgumentNullException.ThrowIfNull(op);
        foreach (var b in _branches)
            if (b.Op is not null && b.Op.Same(op)) return b.Next!;
        var next = new OtsNode(op.Apply(Message)) { Depth = Depth + 1 };
        _branches.Add((null, op, next));
        return next;
    }

    /// <summary>Adds a claim about this value, if it isn't there yet.</summary>
    public void Add(OtsAttestation attestation)
    {
        ArgumentNullException.ThrowIfNull(attestation);
        if (!_branches.Any(b => b.Attestation is not null && b.Attestation.Same(attestation))) _branches.Add((attestation, null, null));
    }

    /// <summary>
    /// Adds everything another proof says about the same value. Throws <see cref="InvalidDataException"/>, and adds nothing, if
    /// that would make more steps in a row than a file may have, because the result could not be read again.
    /// </summary>
    public void Merge(OtsNode other)
    {
        ArgumentNullException.ThrowIfNull(other);
        if (!Message.AsSpan().SequenceEqual(other.Message)) throw new ArgumentException("The two proofs are about different values.", nameof(other));
        if (Depth + other.Height() >= MaxDepth) throw new InvalidDataException($"The timestamp would have more than {MaxDepth} steps in a row.");
        Add(other);
    }

    // The most steps in a row that lead on from here.
    private int Height() => _branches.Max(b => b.Next is null ? (int?)0 : 1 + b.Next.Height()) ?? 0;

    private void Add(OtsNode other)
    {
        foreach (var (attestation, op, next) in other._branches)
        {
            if (attestation is not null) Add(attestation);
            else Then(op!).Add(next!);
        }
    }

    /// <summary>Every claim in the proof from here on, with the value it is about.</summary>
    public IEnumerable<(OtsNode Node, OtsAttestation Attestation)> Attestations()
    {
        foreach (var (attestation, _, next) in _branches)
        {
            if (attestation is not null) yield return (this, attestation);
            else foreach (var a in next!.Attestations()) yield return a;
        }
    }

    /// <summary>Parses a calendar server's answer: the steps and claims that lead on from <paramref name="message"/>.</summary>
    public static OtsNode Parse(byte[] bytes, byte[] message)
    {
        ArgumentNullException.ThrowIfNull(bytes);
        var r = new OtsReader(bytes, 0);
        OtsNode node = Read(r, message, 0);
        r.End();
        return node;
    }

    internal static OtsNode Read(OtsReader r, byte[] message, int depth)
    {
        if (depth >= MaxDepth) throw new InvalidDataException($"The timestamp has more than {MaxDepth} steps in a row.");
        if ((r.Expanded += message.Length) > MaxTotal) throw new InvalidDataException($"The timestamp's steps give more than {MaxTotal} bytes in all.");
        var node = new OtsNode(message) { Depth = depth };
        HashSet<(byte, string)>? seen = null; // the steps from here, once there is more than one
        while (true)
        {
            byte tag = r.Byte();
            bool more = tag == Fork;
            if (more) tag = r.Byte();
            if (tag == AttestationTag) node._branches.Add((OtsAttestation.Read(r), null, null));
            else
            {
                OtsOp op = OtsOp.Read(r, tag);
                if ((more || seen is not null) && !(seen ??= []).Add(op.Key)) throw new InvalidDataException("The timestamp repeats a step.");
                node._branches.Add((null, op, Read(r, op.Apply(message), depth + 1)));
            }
            if (!more) return node;
        }
    }

    internal void Write(MemoryStream ms)
    {
        if (_branches.Count == 0) throw new InvalidOperationException("A timestamp whose steps lead to no claim can't be written.");
        for (int i = 0; i < _branches.Count; i++)
        {
            if (i < _branches.Count - 1) ms.WriteByte(Fork);
            var (attestation, op, next) = _branches[i];
            if (attestation is not null)
            {
                ms.WriteByte(AttestationTag);
                attestation.Write(ms);
            }
            else
            {
                op!.Write(ms);
                next!.Write(ms);
            }
        }
    }
}

/// <summary>One step of a proof: hash the value, or put bytes before or after it.</summary>
public sealed class OtsOp
{
    internal const byte Sha256Tag = 0x08;
    private const byte AppendTag = 0xf0, PrependTag = 0xf1;
    private const int MaxArgument = 4096;

    private readonly byte _tag;
    private readonly byte[] _argument;

    private OtsOp(byte tag, byte[] argument) => (_tag, _argument) = (tag, argument);

    public static OtsOp Sha256 { get; } = new(Sha256Tag, []);
    public static OtsOp Append(byte[] bytes) => new(AppendTag, Argument(bytes));
    public static OtsOp Prepend(byte[] bytes) => new(PrependTag, Argument(bytes));

    private static byte[] Argument(byte[] bytes) =>
        bytes.Length is > 0 and <= MaxArgument ? [.. bytes] : throw new ArgumentException($"A step adds 1 to {MaxArgument} bytes.", nameof(bytes));

    /// <summary>Equal for equal steps.</summary>
    internal (byte, string) Key => (_tag, Convert.ToHexString(_argument));

    internal bool Same(OtsOp other) => _tag == other._tag && _argument.AsSpan().SequenceEqual(other._argument);

    internal byte[] Apply(byte[] message) => _tag switch
    {
        Sha256Tag => SHA256.HashData(message),
        AppendTag => [.. message, .. _argument],
        _ => [.. _argument, .. message],
    };

    internal static OtsOp Read(OtsReader r, byte tag) => tag switch
    {
        Sha256Tag => Sha256,
        AppendTag or PrependTag => new OtsOp(tag, r.VarBytes(1, MaxArgument)),
        _ => throw new InvalidDataException($"The timestamp has a step DotProof doesn't accept ({Name(tag)})."),
    };

    internal void Write(MemoryStream ms)
    {
        ms.WriteByte(_tag);
        if (_tag != Sha256Tag) OtsReader.WriteVarBytes(ms, _argument);
    }

    internal static string Name(byte tag) => tag switch
    {
        0x02 => "SHA-1",
        0x03 => "RIPEMD-160",
        0x67 => "Keccak-256",
        0xf2 => "reverse",
        0xf3 => "hexlify",
        _ => $"unknown, 0x{tag:x2}",
    };
}

/// <summary>
/// A claim about when a value existed: recorded in a Bitcoin block, or still waiting at a calendar server. Claims of any
/// other kind (the format is open, and other blockchains have one) are kept when a file is rewritten and prove nothing here.
/// </summary>
public sealed class OtsAttestation
{
    private const int MaxPayload = 8192, MaxUri = 1000;
    private static readonly byte[] BitcoinTag = [0x05, 0x88, 0x96, 0x0d, 0x73, 0xd7, 0x19, 0x01];
    private static readonly byte[] PendingTag = [0x83, 0xdf, 0xe3, 0x0d, 0x2e, 0xf9, 0x0c, 0x8e];

    private readonly byte[] _tag;
    private readonly byte[] _payload;

    /// <summary>The Bitcoin block whose Merkle root the value is, or null for another kind of claim.</summary>
    public uint? BitcoinHeight { get; }

    /// <summary>The calendar server that will know the rest of the proof, or null for another kind of claim.</summary>
    public string? CalendarUri { get; }

    private OtsAttestation(byte[] tag, byte[] payload)
    {
        (_tag, _payload) = (tag, payload);
        var r = new OtsReader(payload, 0);
        if (tag.AsSpan().SequenceEqual(BitcoinTag))
        {
            ulong height = r.VarUInt();
            BitcoinHeight = height <= uint.MaxValue ? (uint)height : throw new InvalidDataException($"The timestamp names block {height}, which is too large.");
            r.End();
        }
        else if (tag.AsSpan().SequenceEqual(PendingTag))
        {
            byte[] uri = r.VarBytes(0, MaxUri);
            // The characters OpenTimestamps allows: enough for a host and a path, and none that could hide what a URL does.
            if (!uri.All(b => char.IsAsciiLetterOrDigit((char)b) || "-._/:".Contains((char)b)))
                throw new InvalidDataException("The timestamp's calendar address has a character that isn't allowed.");
            CalendarUri = Encoding.ASCII.GetString(uri);
            r.End();
        }
    }

    public static OtsAttestation Bitcoin(uint height)
    {
        var ms = new MemoryStream();
        OtsReader.WriteVarUInt(ms, height);
        return new(BitcoinTag, ms.ToArray());
    }

    public static OtsAttestation Pending(string calendarUri)
    {
        var ms = new MemoryStream();
        OtsReader.WriteVarBytes(ms, Encoding.UTF8.GetBytes(calendarUri));
        return new(PendingTag, ms.ToArray());
    }

    internal bool Same(OtsAttestation other) => _tag.AsSpan().SequenceEqual(other._tag) && _payload.AsSpan().SequenceEqual(other._payload);

    internal static OtsAttestation Read(OtsReader r) => new(r.Bytes(8), r.VarBytes(0, MaxPayload));

    internal void Write(MemoryStream ms)
    {
        ms.Write(_tag);
        OtsReader.WriteVarBytes(ms, _payload);
    }
}

/// <summary>Reads the format's bytes, LEB128 numbers and length-prefixed strings; anything cut short is an error.</summary>
internal sealed class OtsReader(byte[] data, int position)
{
    private int _position = position;

    /// <summary>Total length of the values computed from these bytes so far.</summary>
    public long Expanded { get; set; }

    public byte Byte() => _position < data.Length ? data[_position++] : throw CutShort();

    public byte[] Bytes(int count)
    {
        if (count > data.Length - _position) throw CutShort();
        _position += count;
        return data[(_position - count).._position];
    }

    public ulong VarUInt()
    {
        ulong value = 0;
        for (int shift = 0; shift < 63; shift += 7)
        {
            byte b = Byte();
            value |= (ulong)(b & 0x7f) << shift;
            if ((b & 0x80) == 0) return value;
        }
        throw new InvalidDataException("The timestamp has a number that is too long.");
    }

    public byte[] VarBytes(int min, int max)
    {
        ulong length = VarUInt();
        if (length < (ulong)min || length > (ulong)max) throw new InvalidDataException($"The timestamp has a field of {length} bytes where {min} to {max} are allowed.");
        return Bytes((int)length);
    }

    public void End()
    {
        if (_position != data.Length) throw new InvalidDataException("The timestamp has extra bytes at the end.");
    }

    public static void WriteVarUInt(MemoryStream ms, ulong value)
    {
        for (; value > 0x7f; value >>= 7) ms.WriteByte((byte)(value | 0x80));
        ms.WriteByte((byte)value);
    }

    public static void WriteVarBytes(MemoryStream ms, byte[] bytes)
    {
        WriteVarUInt(ms, (ulong)bytes.Length);
        ms.Write(bytes);
    }

    private static InvalidDataException CutShort() => new("The timestamp is cut short.");
}
