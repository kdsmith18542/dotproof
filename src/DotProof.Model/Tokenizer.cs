using System.Buffers.Binary;
using System.Text;

namespace DotProof.Model;

/// <summary>
/// The byte-pair tokenizer of llama2.c (its tokenizer.bin / tok512.bin format), with the same encode and decode rules.
/// </summary>
/// <remarks>
/// File: int32 max token length, then per token a float32 merge score, an int32 byte length and the bytes.
/// Encoding starts from one token per UTF-8 character (or one per byte, as &lt;0xXX&gt; tokens 3..258, when a
/// character has no token), then repeatedly merges the adjacent pair whose merged string has the highest score.
/// Scores are compared through an integer key made from their bits, which orders finite floats exactly as their
/// values; no floating-point instruction is used.
/// </remarks>
public sealed class Tokenizer
{
    /// <summary>Beginning-of-sequence token; llama2.c also stops generating when the model produces it.</summary>
    public const int Bos = 1;

    /// <summary>End-of-sequence token.</summary>
    public const int Eos = 2;

    private readonly byte[][] _pieces;
    private readonly int[] _scoreKeys;
    private readonly Dictionary<string, int> _lookup = new(StringComparer.Ordinal);

    public int VocabSize => _pieces.Length;

    private Tokenizer(byte[][] pieces, int[] scoreKeys)
    {
        _pieces = pieces;
        _scoreKeys = scoreKeys;
        for (int i = 0; i < pieces.Length; i++) _lookup.TryAdd(Key(pieces[i]), i); // first id wins on duplicates
    }

    /// <summary>Parses a llama2.c tokenizer file for a vocabulary of <paramref name="vocabSize"/> tokens.</summary>
    public static Tokenizer Parse(ReadOnlySpan<byte> file, int vocabSize)
    {
        int offset = 4; // max token length, not needed
        var pieces = new byte[vocabSize][];
        var keys = new int[vocabSize];
        for (int i = 0; i < vocabSize; i++)
        {
            if (offset + 8 > file.Length) throw new InvalidDataException("The tokenizer file ends early.");
            uint scoreBits = BinaryPrimitives.ReadUInt32LittleEndian(file[offset..]);
            int len = BinaryPrimitives.ReadInt32LittleEndian(file[(offset + 4)..]);
            offset += 8;
            if (len < 0 || offset + len > file.Length) throw new InvalidDataException("The tokenizer file ends early.");
            pieces[i] = file.Slice(offset, len).ToArray();
            offset += len;
            if (((scoreBits >> 23) & 0xFF) == 0xFF) throw new InvalidDataException("A merge score is infinite or NaN.");
            keys[i] = ScoreKey(scoreBits);
        }
        if (offset != file.Length) throw new InvalidDataException("The tokenizer file has bytes after the last token.");
        return new Tokenizer(pieces, keys);
    }

    // Orders finite float32 values by their bits: larger key means larger value; +0 and −0 are equal.
    internal static int ScoreKey(uint bits) => (bits >> 31) == 0 ? (int)bits : -(int)(bits & 0x7FFF_FFFF);

    private static string Key(ReadOnlySpan<byte> bytes) => Encoding.Latin1.GetString(bytes);

    /// <summary>Encodes text as llama2.c does with bos = true, eos = false (a leading space is added to non-empty text).</summary>
    public int[] Encode(string text)
    {
        var tokens = new List<int> { Bos };
        byte[] utf8 = Encoding.UTF8.GetBytes(text);
        if (utf8.Length > 0) tokens.Add(Lookup(" "u8) ?? throw new InvalidDataException("The vocabulary has no space token."));

        for (int i = 0; i < utf8.Length;)
        {
            int n = 1;
            while (n < 4 && i + n < utf8.Length && (utf8[i + n] & 0xC0) == 0x80) n++; // lead byte plus continuation bytes
            ReadOnlySpan<byte> ch = utf8.AsSpan(i, n);
            if (Lookup(ch) is int id) tokens.Add(id);
            else foreach (byte b in ch) tokens.Add(b + 3 < VocabSize ? b + 3 : throw new InvalidDataException($"The vocabulary has no token for byte 0x{b:X2}.")); // byte fallback: <0x00> is token 3
            i += n;
        }

        while (true)
        {
            int bestKey = MergeFloorKey, bestId = -1, bestIndex = -1;
            for (int i = 0; i + 1 < tokens.Count; i++)
            {
                byte[] merged = [.. _pieces[tokens[i]], .. _pieces[tokens[i + 1]]];
                if (Lookup(merged) is int id && _scoreKeys[id] > bestKey)
                {
                    (bestKey, bestId, bestIndex) = (_scoreKeys[id], id, i);
                }
            }
            if (bestIndex < 0) break;
            tokens[bestIndex] = bestId;
            tokens.RemoveAt(bestIndex + 1);
        }
        return [.. tokens];
    }

    // llama2.c starts its search for the best merge at a score of -1e10, so pairs scoring no more than that never merge.
    private static readonly int MergeFloorKey = ScoreKey(0xD01502F9); // -1e10f

    private int? Lookup(ReadOnlySpan<byte> bytes) => _lookup.TryGetValue(Key(bytes), out int id) ? id : null;

    /// <summary>The bytes token <paramref name="token"/> prints after <paramref name="previous"/>, as llama2.c's decode.</summary>
    public byte[] DecodeBytes(int previous, int token)
    {
        byte[] piece = _pieces[token];
        if (previous == Bos && piece.Length > 0 && piece[0] == (byte)' ') piece = piece[1..];
        // <0xXX> raw-byte tokens
        if (piece.Length == 6 && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && piece[5] == '>'
            && byte.TryParse(Encoding.ASCII.GetString(piece, 3, 2), System.Globalization.NumberStyles.HexNumber, null, out byte b))
        {
            return [b];
        }
        return piece;
    }

    /// <summary>Decodes generated tokens (each after the one before it, starting after <paramref name="first"/>) to text.</summary>
    public string Decode(int first, IEnumerable<int> tokens)
    {
        var bytes = new List<byte>();
        int prev = first;
        foreach (int t in tokens)
        {
            bytes.AddRange(DecodeBytes(prev, t));
            prev = t;
        }
        return Encoding.UTF8.GetString([.. bytes]);
    }
}
