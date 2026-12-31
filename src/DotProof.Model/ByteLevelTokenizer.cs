using System.Globalization;
using System.Text;
using System.Text.Json;

namespace DotProof.Model;

/// <summary>
/// The byte-level byte-pair tokenizer SmolLM2 uses, read from its Hugging Face tokenizer.json. It gives the token ids
/// Hugging Face's own tokenizers library gives.
/// </summary>
/// <remarks>
/// <para>
/// Encoding: special tokens written in the text become their own ids; every number character stands alone; the rest is
/// split by GPT-2's pattern into contractions, words, runs of symbols and runs of whitespace (a word or run of symbols
/// takes one space before it along); and each piece starts as one token per UTF-8 byte and merges the adjacent pair
/// that comes first in the file's merge list, leftmost first, until none is left. Nothing is added at the start.
/// </para>
/// <para>
/// Letters, numbers and whitespace are as .NET classifies them, which in .NET 10 and .NET 11 is exactly how tokenizers 0.22.1 does.
/// Library versions differ on characters newly added to Unicode: 1.0.1 counts 336 more as numbers, all in rare scripts.
/// </para>
/// <para>
/// The file is not trusted. Anything broken, and any setting that would change the ids and that isn't SmolLM2's, gives
/// <see cref="InvalidDataException"/>.
/// </para>
/// </remarks>
public sealed class ByteLevelTokenizer
{
    internal enum Kind { Letter, Number, Space, Other }

    // GPT-2 writes each byte as one printable character: itself for the visible Latin-1 ones, U+0100 and up for the others in order.
    private static readonly char[] ByteToChar = MakeByteToChar();
    private static readonly Dictionary<char, byte> CharToByte = Enumerable.Range(0, 256).ToDictionary(b => ByteToChar[b], b => (byte)b);
    private static readonly string[] Contractions = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];

    private readonly Dictionary<int, byte[]> _pieces = []; // by id
    private readonly int[] _byteIds = new int[256]; // -1 for a byte without a token
    private readonly Dictionary<(int Left, int Right), (int Rank, int Id)> _merges = [];
    private readonly Dictionary<(int Node, char Next), int> _trie = []; // the added tokens' text; node 0 is the start
    private readonly Dictionary<int, int> _trieIds = []; // the id of the added token that ends at a node
    private readonly HashSet<int> _special = [];

    private ByteLevelTokenizer(JsonElement root, int vocabSize)
    {
        Dictionary<string, JsonElement> top = Fields(root, "tokenizer", "version", "truncation", "padding", "added_tokens", "normalizer", "pre_tokenizer", "post_processor", "decoder", "model");
        Require(top, "tokenizer", "version", v => StrictJson.Text(v) == "1.0", "\"1.0\"");
        foreach (string name in new[] { "truncation", "padding", "normalizer", "post_processor" }) Absent(top, "tokenizer", name);

        Dictionary<string, JsonElement> pre = Fields(Need(top, "tokenizer", "pre_tokenizer"), "pre_tokenizer", "type", "pretokenizers");
        Require(pre, "pre_tokenizer", "type", v => StrictJson.Text(v) == "Sequence", "\"Sequence\"");
        JsonElement[] steps = Items(Need(pre, "pre_tokenizer", "pretokenizers"), "pretokenizers");
        if (steps.Length != 2) throw new InvalidDataException("pre_tokenizer must be Digits and then ByteLevel.");
        Dictionary<string, JsonElement> digits = Fields(steps[0], "Digits", "type", "individual_digits");
        Require(digits, "the first pre-tokenizer", "type", v => StrictJson.Text(v) == "Digits", "\"Digits\"");
        Require(digits, "Digits", "individual_digits", v => v.ValueKind == JsonValueKind.True, "true");
        Dictionary<string, JsonElement> split = Fields(steps[1], "ByteLevel", "type", "add_prefix_space", "trim_offsets", "use_regex");
        Require(split, "the second pre-tokenizer", "type", v => StrictJson.Text(v) == "ByteLevel", "\"ByteLevel\"");
        Require(split, "ByteLevel", "add_prefix_space", v => v.ValueKind == JsonValueKind.False, "false");
        if (split.ContainsKey("use_regex")) Require(split, "ByteLevel", "use_regex", v => v.ValueKind == JsonValueKind.True, "true");

        // The decoder has the same fields, but none of them changes what it does.
        Require(Fields(Need(top, "tokenizer", "decoder"), "decoder", "type", "add_prefix_space", "trim_offsets", "use_regex"),
            "decoder", "type", v => StrictJson.Text(v) == "ByteLevel", "\"ByteLevel\"");

        Dictionary<string, JsonElement> model = Fields(Need(top, "tokenizer", "model"), "model", "type", "dropout", "unk_token",
            "continuing_subword_prefix", "end_of_word_suffix", "fuse_unk", "byte_fallback", "ignore_merges", "vocab", "merges");
        Require(model, "model", "type", v => StrictJson.Text(v) == "BPE", "\"BPE\"");
        foreach (string name in new[] { "dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix" }) Absent(model, "model", name);
        foreach (string name in new[] { "byte_fallback", "ignore_merges" })
            if (model.ContainsKey(name)) Require(model, "model", name, v => v.ValueKind == JsonValueKind.False, "false");

        Dictionary<string, int> vocab = ReadVocab(Need(model, "model", "vocab"), vocabSize);
        foreach ((string text, int id) in vocab)
        {
            byte[] bytes = text.All(CharToByte.ContainsKey) ? [.. text.Select(c => CharToByte[c])] : Encoding.UTF8.GetBytes(text);
            if (!_pieces.TryAdd(id, bytes)) throw new InvalidDataException($"vocab has id {id} twice.");
        }
        for (int b = 0; b < 256; b++) _byteIds[b] = vocab.GetValueOrDefault(ByteToChar[b].ToString(), -1);

        int rank = 0;
        foreach (JsonElement merge in Items(Need(model, "model", "merges"), "merges"))
        {
            (string left, string right) = ReadMerge(merge, rank);
            if (!vocab.TryGetValue(left, out int l) || !vocab.TryGetValue(right, out int r) || !vocab.TryGetValue(left + right, out int id))
                throw new InvalidDataException($"merges[{rank}] uses a token that is not in vocab.");
            _merges[(l, r)] = (rank++, id); // a repeated pair takes its last rank, as in Hugging Face's library
        }

        if (top.TryGetValue("added_tokens", out JsonElement added))
            foreach (JsonElement token in Items(added, "added_tokens")) AddToken(token, vocab);
    }

    /// <summary>Reads a tokenizer.json for a model with <paramref name="vocabSize"/> tokens. The file may define fewer, but no id past them.</summary>
    public static ByteLevelTokenizer Parse(ReadOnlyMemory<byte> json, int vocabSize)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vocabSize);
        using JsonDocument doc = StrictJson.Parse(json, "tokenizer", maxDepth: 64);
        return new ByteLevelTokenizer(doc.RootElement, vocabSize);
    }

    /// <summary>
    /// The text's token ids. Special tokens written in the text, such as &lt;|im_start|&gt;, become their own ids, so
    /// don't pass text from someone you don't trust where that matters.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// The text has half of a surrogate pair, or a character the vocabulary has no bytes for. SmolLM2's lacks a few control
    /// characters and unassigned planes; Hugging Face's library drops them without saying so.
    /// </exception>
    public int[] Encode(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        var ids = new List<int>();
        int start = 0;
        for (int i = 0; i < text.Length;)
        {
            (int length, int id) = AddedTokenAt(text, i);
            if (length == 0)
            {
                i++;
                continue;
            }
            EncodeText(text, start, i, ids);
            ids.Add(id);
            start = i += length;
        }
        EncodeText(text, start, text.Length, ids);
        return [.. ids];
    }

    /// <summary>The bytes a token stands for. They can be part of a UTF-8 character, and an id the file doesn't define has none.</summary>
    public ReadOnlySpan<byte> TokenBytes(int token) => _pieces.GetValueOrDefault(token);

    /// <summary>The tokens' text. Bytes that aren't valid UTF-8 come out as U+FFFD.</summary>
    /// <param name="skipSpecial">Whether special tokens are left out, as Hugging Face's library does by default.</param>
    public string Decode(IEnumerable<int> tokens, bool skipSpecial = true)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        var bytes = new List<byte>();
        foreach (int t in tokens)
            if (!skipSpecial || !_special.Contains(t)) bytes.AddRange(TokenBytes(t));
        return Encoding.UTF8.GetString([.. bytes]);
    }

    // The longest added token that starts at i, or length 0.
    private (int Length, int Id) AddedTokenAt(string text, int i)
    {
        (int, int) best = default;
        int node = 0;
        for (int j = i; j < text.Length && _trie.TryGetValue((node, text[j]), out node); j++)
            if (_trieIds.TryGetValue(node, out int id)) best = (j + 1 - i, id);
        return best;
    }

    // Text between added tokens. A number character is a piece by itself, and the text on each side of it is split as if it were alone.
    private void EncodeText(string text, int start, int end, List<int> ids)
    {
        while (start < end)
        {
            int stop = start;
            while (stop < end && KindAt(text, stop, out int n) != Kind.Number) stop += n;
            while (start < stop)
            {
                int length = PieceLength(text, start, stop);
                EncodePiece(text, start, length, ids);
                start += length;
            }
            if (stop < end)
            {
                KindAt(text, stop, out int n);
                EncodePiece(text, stop, n, ids);
                start = stop + n;
            }
        }
    }

    // GPT-2's pattern on text without numbers: 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
    private static int PieceLength(string text, int start, int end)
    {
        foreach (string c in Contractions)
            if (string.CompareOrdinal(text, start, c, 0, c.Length) == 0 && start + c.Length <= end) return c.Length;

        int i = start;
        if (text[i] == ' ' && i + 1 < end && KindAt(text, i + 1, out _) != Kind.Space) i++; // the space goes with what follows
        Kind kind = KindAt(text, i, out int n);
        for (i += n; i < end && KindAt(text, i, out n) == kind; i += n) { }
        // Whitespace before a word leaves its last character for that word. Every whitespace character is one char long.
        if (kind == Kind.Space && i < end && i - start > 1) i--;
        return i - start;
    }

    internal static Kind KindAt(string text, int i, out int length)
    {
        if (!Rune.TryGetRuneAt(text, i, out Rune rune)) throw new ArgumentException($"The text has half of a surrogate pair at index {i}.", nameof(text));
        length = rune.Utf16SequenceLength;
        return Rune.GetUnicodeCategory(rune) switch
        {
            <= UnicodeCategory.OtherLetter => Kind.Letter,
            UnicodeCategory.DecimalDigitNumber or UnicodeCategory.LetterNumber or UnicodeCategory.OtherNumber => Kind.Number,
            _ => Rune.IsWhiteSpace(rune) ? Kind.Space : Kind.Other,
        };
    }

    private void EncodePiece(string text, int start, int length, List<int> ids)
    {
        byte[] utf8 = Encoding.UTF8.GetBytes(text, start, length);
        int count = utf8.Length;
        // A linked list of tokens: merging gives the left one the new id and unlinks the right one (id -1).
        var id = new int[count];
        var next = new int[count];
        var previous = new int[count];
        for (int i = 0; i < count; i++)
        {
            (id[i], previous[i], next[i]) = (_byteIds[utf8[i]], i - 1, i + 1);
            if (id[i] < 0) throw new ArgumentException($"The text from index {start} has byte 0x{utf8[i]:X2}, which has no token in this vocabulary.", nameof(text));
        }

        var queue = new PriorityQueue<int, long>(); // where the pair starts, by rank and then position
        void Queue(int at)
        {
            if (next[at] < count && _merges.TryGetValue((id[at], id[next[at]]), out (int Rank, int Id) m)) queue.Enqueue(at, ((long)m.Rank << 32) | (uint)at);
        }
        for (int i = 0; i < count; i++) Queue(i);
        while (queue.TryDequeue(out int at, out long priority))
        {
            // Skip an entry whose pair has changed since it was queued.
            if (id[at] < 0 || next[at] >= count || !_merges.TryGetValue((id[at], id[next[at]]), out (int Rank, int Id) m) || m.Rank != (int)(priority >> 32)) continue;
            int gone = next[at];
            (id[at], id[gone], next[at]) = (m.Id, -1, next[gone]);
            if (next[at] < count) previous[next[at]] = at;
            Queue(at);
            if (previous[at] >= 0) Queue(previous[at]);
        }
        for (int i = 0; i < count; i = next[i]) ids.Add(id[i]);
    }

    private void AddToken(JsonElement token, Dictionary<string, int> vocab)
    {
        Dictionary<string, JsonElement> f = Fields(token, "an added token", "id", "content", "single_word", "lstrip", "rstrip", "normalized", "special");
        if (StrictJson.Text(Need(f, "an added token", "content")) is not { Length: > 0 } content) throw new InvalidDataException("An added token's content must be text.");
        foreach (string flag in new[] { "single_word", "lstrip", "rstrip", "normalized" })
            Require(f, "an added token", flag, v => v.ValueKind == JsonValueKind.False, "false");
        Require(f, "an added token", "special", v => v.ValueKind is JsonValueKind.True or JsonValueKind.False, "true or false");
        if (!vocab.TryGetValue(content, out int id)) throw new InvalidDataException("An added token is not in vocab.");
        Require(f, "an added token", "id", v => v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out int n) && n == id, $"{id}, as in vocab");

        int node = 0;
        foreach (char c in content)
        {
            if (!_trie.TryGetValue((node, c), out int child)) _trie.Add((node, c), child = _trie.Count + 1);
            node = child;
        }
        if (!_trieIds.TryAdd(node, id)) throw new InvalidDataException($"Added token {id} is listed twice.");
        if (f["special"].ValueKind == JsonValueKind.True) _special.Add(id);
    }

    private static Dictionary<string, int> ReadVocab(JsonElement value, int vocabSize)
    {
        var vocab = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach ((string text, JsonElement v) in StrictJson.Properties(value, "vocab"))
        {
            if (v.ValueKind != JsonValueKind.Number || !v.TryGetInt32(out int id) || id < 0 || id >= vocabSize)
                throw new InvalidDataException($"vocab has an id that is not a whole number from 0 to {vocabSize - 1}.");
            if (text.Length == 0) throw new InvalidDataException("vocab has an empty token.");
            vocab.Add(text, id);
        }
        return vocab;
    }

    // ["left", "right"], or "left right" as older files write it.
    private static (string Left, string Right) ReadMerge(JsonElement value, int index)
    {
        IEnumerable<string?> parts = value.ValueKind == JsonValueKind.Array ? value.EnumerateArray().Select(StrictJson.Text) : StrictJson.Text(value)?.Split(' ') ?? [];
        if (parts.ToArray() is [{ Length: > 0 } left, { Length: > 0 } right]) return (left, right);
        throw new InvalidDataException($"merges[{index}] is not a pair of tokens.");
    }

    private static char[] MakeByteToChar()
    {
        var map = new char[256];
        int others = 0;
        for (int b = 0; b < 256; b++) map[b] = (char)(b is (>= 33 and <= 126) or (>= 161 and <= 172) or >= 174 ? b : 256 + others++);
        return map;
    }

    // An object's fields; one this class doesn't know could change the ids, so it is refused.
    private static Dictionary<string, JsonElement> Fields(JsonElement value, string what, params string[] known)
    {
        var fields = StrictJson.Properties(value, what).ToDictionary(p => p.Name, p => p.Value);
        return fields.Keys.Any(k => !known.Contains(k)) ? throw new InvalidDataException($"{what} has a field other than {string.Join(", ", known)}.") : fields;
    }

    private static JsonElement Need(Dictionary<string, JsonElement> fields, string what, string name) =>
        fields.TryGetValue(name, out JsonElement v) ? v : throw new InvalidDataException($"{what} has no {name}.");

    private static void Require(Dictionary<string, JsonElement> fields, string what, string name, Func<JsonElement, bool> ok, string expected)
    {
        if (!ok(Need(fields, what, name))) throw new InvalidDataException($"{what}: {name} must be {expected}.");
    }

    private static void Absent(Dictionary<string, JsonElement> fields, string what, string name)
    {
        if (fields.TryGetValue(name, out JsonElement v) && v.ValueKind != JsonValueKind.Null) throw new InvalidDataException($"{what}: {name} is not supported; it must be null.");
    }

    private static JsonElement[] Items(JsonElement value, string what) =>
        value.ValueKind == JsonValueKind.Array ? [.. value.EnumerateArray()] : throw new InvalidDataException($"{what} is not a list.");
}
