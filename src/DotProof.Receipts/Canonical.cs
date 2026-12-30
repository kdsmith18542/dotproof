using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using DotProof.Model;

namespace DotProof.Receipts;

/// <summary>
/// The byte encoding that receipt hashes and signatures are computed over. Every field has a fixed width or a
/// 32-bit length prefix, integers are little-endian, and each encoding starts with a length-prefixed ASCII tag
/// naming what it is, so no two different records (or a record and a seal) can encode to the same bytes.
/// </summary>
internal sealed class Canonical
{
    private readonly MemoryStream _ms = new();

    public Canonical(string tag) => Text(tag);

    public Canonical Text(string ascii)
    {
        foreach (char c in ascii) if (c > 0x7e || c < 0x20) throw new ArgumentException("Tags are printable ASCII.", nameof(ascii));
        return Bytes(Encoding.ASCII.GetBytes(ascii));
    }

    /// <summary>A length-prefixed byte string.</summary>
    public Canonical Bytes(ReadOnlySpan<byte> bytes)
    {
        U32((uint)bytes.Length);
        _ms.Write(bytes);
        return this;
    }

    /// <summary>A SHA-256 digest: exactly 32 bytes, no prefix.</summary>
    public Canonical Digest(ReadOnlySpan<byte> digest)
    {
        if (digest.Length != 32) throw new ArgumentException("A digest is 32 bytes.", nameof(digest));
        _ms.Write(digest);
        return this;
    }

    public Canonical U8(byte v) { _ms.WriteByte(v); return this; }

    public Canonical U32(uint v)
    {
        Span<byte> b = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32LittleEndian(b, v);
        _ms.Write(b);
        return this;
    }

    public Canonical I32(int v) => U32((uint)v);

    public Canonical U64(ulong v)
    {
        Span<byte> b = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(b, v);
        _ms.Write(b);
        return this;
    }

    /// <summary>A length-prefixed array of int32.</summary>
    public Canonical I32s(ReadOnlySpan<int> values)
    {
        U32((uint)values.Length);
        foreach (int v in values) I32(v);
        return this;
    }

    /// <summary>A model's settings: rotary base (int32), pair layout (one byte), ε (int64) and QK norm (one byte).</summary>
    public Canonical Settings(ModelSettings s) =>
        I32(s.RopeBase).U8(ModelSettings.LayoutCode(s.RopeLayout)).U64((ulong)s.NormEpsilonQ32).U8(s.QkNorm ? (byte)1 : (byte)0);

    public byte[] ToArray() => _ms.ToArray();

    public byte[] Sha256() => SHA256.HashData(_ms.GetBuffer().AsSpan(0, (int)_ms.Length));
}
