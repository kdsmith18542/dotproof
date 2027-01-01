using System.Globalization;
using System.Text;
using System.Text.Json;

namespace DotProof.Model;

/// <summary>
/// A byte-pair tokenizer read from a Hugging Face tokenizer.json, of one of the kinds that Llama and Qwen models use. It
/// gives the token ids Hugging Face's own tokenizers library gives.
/// </summary>
/// <remarks>
/// <para>
/// Encoding: special tokens written in the text become their own ids, and the text between them is split into pieces.
/// Each piece starts as one token per character or byte and merges the adjacent pair that comes first in the file's merge
/// list, leftmost first, until none is left. Then the file's start token is added, if it names one. The kinds differ
/// in how they split:
/// </para>
/// <list type="bullet">
/// <item>SmolLM and SmolLM2: every number character stands alone; the rest is split by GPT-2's pattern into contractions,
/// words, runs of symbols and runs of whitespace (a word or run of symbols takes one space before it along).</item>
/// <item>Llama 3: its own pattern, which is similar but keeps up to three number characters together, lets a word take any one
/// symbol or space before it along, and ends a piece after line breaks. A piece that is a token as a whole isn't merged.</item>
/// <item>Qwen2 and Qwen3: Llama 3's pattern, except that every number character stands alone. The text is put into Unicode's
/// composed form (NFC) first.</item>
/// <item>Llama 2 and TinyLlama, converted from SentencePiece: no splitting. Spaces become U+2581, usually with one
/// more in front, and a character without a token becomes one token per UTF-8 byte.</item>
/// </list>
/// <para>
/// Letters, numbers and whitespace are as .NET classifies them, which in .NET 10 and .NET 11 is exactly how tokenizers 0.22.1 does.
/// Library versions differ on characters newly added to Unicode: 1.0.1 counts 336 more as numbers, all in rare scripts.
/// </para>
/// <para>
/// The file is not trusted. Anything broken, and any setting that would change the ids and that isn't one of these kinds',
/// gives <see cref="InvalidDataException"/>.
/// </para>
/// </remarks>
public sealed class HuggingFaceTokenizer
{
    internal enum Kind { Letter, Number, Space, Other }

    private enum Splitting { DigitsAndGpt2, Llama3, Qwen, None }

    private const string Llama3Pattern = @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    private static readonly string QwenPattern = Llama3Pattern.Replace("{1,3}", "");

    // SentencePiece's visible space.
    private const char Block = '\u2581';

    // GPT-2 writes each byte as one printable character: itself for the visible Latin-1 ones, U+0100 and up for the others in order.
    private static readonly char[] ByteToChar = MakeByteToChar();
    private static readonly Dictionary<char, byte> CharToByte = Enumerable.Range(0, 256).ToDictionary(b => ByteToChar[b], b => (byte)b);
    private static readonly string[] Contractions = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];

    private readonly Splitting _splitting;
    private readonly bool _blockInFront; // only without splitting
    private readonly bool _nfc; // only with splitting
    private readonly Dictionary<int, byte[]> _pieces = []; // by id
    private readonly int[] _byteIds = new int[256]; // -1 for a byte without a token
    private readonly Dictionary<int, int> _characterIds = []; // by code point, only without splitting
    private readonly HashSet<int> _byteTokens = []; // the ids of <0x00> to <0xFF>, only without splitting
    private readonly Dictionary<string, int>? _whole; // the vocabulary, if a piece that is in it isn't merged
    private readonly Dictionary<(int Left, int Right), (int Rank, int Id)> _merges = [];
    private readonly AddedTokens _added = new(), _addedNormalized = new(); // found in the text as given, and after the normalizer
    private readonly HashSet<int> _special = [];
    private readonly int[] _before = [], _after = []; // what the file adds around a text

    private HuggingFaceTokenizer(JsonElement root, int vocabSize)
    {
        Dictionary<string, JsonElement> top = Fields(root, "tokenizer", "version", "truncation", "padding", "added_tokens", "normalizer", "pre_tokenizer", "post_processor", "decoder", "model");
        Require(top, "tokenizer", "version", v => StrictJson.Text(v) == "1.0", "\"1.0\"");
        foreach (string name in new[] { "truncation", "padding" }) Absent(top, "tokenizer", name);

        JsonElement pre = Need(top, "tokenizer", "pre_tokenizer"), decoder = Need(top, "tokenizer", "decoder");
        if (pre.ValueKind == JsonValueKind.Null)
        {
            _splitting = Splitting.None;
            _blockInFront = ReadBlockNormalizer(Need(top, "tokenizer", "normalizer"));
            CheckBlockDecoder(decoder);
        }
        else
        {
            _splitting = ReadSplitting(pre);
            if (top.TryGetValue("normalizer", out JsonElement normalizer) && normalizer.ValueKind != JsonValueKind.Null)
            {
                Require(Fields(normalizer, "normalizer", "type"), "normalizer", "type", v => StrictJson.Text(v) == "NFC", "\"NFC\"");
                _nfc = true;
            }
            // The decoder has the same fields as the pre-tokenizer, but none of them changes what it does.
            CheckByteLevel(decoder, "decoder");
        }

        bool bytes = _splitting != Splitting.None;
        Dictionary<string, JsonElement> model = Fields(Need(top, "tokenizer", "model"), "model", "type", "dropout", "unk_token",
            "continuing_subword_prefix", "end_of_word_suffix", "fuse_unk", "byte_fallback", "ignore_merges", "vocab", "merges");
        Require(model, "model", "type", v => StrictJson.Text(v) == "BPE", "\"BPE\"");
        Absent(model, "model", "dropout");
        foreach (string name in new[] { "continuing_subword_prefix", "end_of_word_suffix" })
            if (!model.TryGetValue(name, out JsonElement affix) || StrictJson.Text(affix) != "") Absent(model, "model", name); // Qwen writes none as ""
        // With byte tokens to fall back on, the unknown token is never used: a missing one makes Encode refuse the text.
        if (bytes) Absent(model, "model", "unk_token");
        if (!bytes || model.ContainsKey("byte_fallback")) Require(model, "model", "byte_fallback", v => v.ValueKind == (bytes ? JsonValueKind.False : JsonValueKind.True), bytes ? "false" : "true");
        bool ignoreMerges = false;
        if (model.TryGetValue("ignore_merges", out JsonElement ignore))
        {
            Require(model, "model", "ignore_merges", v => v.ValueKind == JsonValueKind.False || (bytes && v.ValueKind == JsonValueKind.True), bytes ? "true or false" : "false");
            ignoreMerges = ignore.ValueKind == JsonValueKind.True;
        }

        Dictionary<string, int> vocab = ReadVocab(Need(model, "model", "vocab"), vocabSize);
        foreach ((string text, int id) in vocab)
            if (!_pieces.TryAdd(id, TextBytes(text, id))) throw new InvalidDataException($"vocab has id {id} twice.");
        if (ignoreMerges) _whole = vocab;
        for (int b = 0; b < 256; b++) _byteIds[b] = vocab.GetValueOrDefault(bytes ? ByteToChar[b].ToString() : $"<0x{b:X2}>", -1);
        if (!bytes)
            foreach ((string text, int id) in vocab)
                if (Rune.TryGetRuneAt(text, 0, out Rune r) && r.Utf16SequenceLength == text.Length) _characterIds.Add(r.Value, id);

        int rank = 0;
        foreach (JsonElement merge in Items(Need(model, "model", "merges"), "merges"))
        {
            (string left, string right) = ReadMerge(merge, rank);
            if (!vocab.TryGetValue(left, out int l) || !vocab.TryGetValue(right, out int r) || !vocab.TryGetValue(left + right, out int id))
                throw new InvalidDataException($"merges[{rank}] uses a token that is not in vocab.");
            _merges[(l, r)] = (rank++, id); // a repeated pair takes its last rank, as in Hugging Face's library
        }

        if (top.TryGetValue("added_tokens", out JsonElement added))
        {
            int next = vocab.Count;
            var seen = new Dictionary<string, (bool, bool)>();
            foreach (JsonElement token in Items(added, "added_tokens")) next = Math.Max(next, AddToken(token, vocab, next, vocabSize, seen) + 1);
        }
        if (top.TryGetValue("post_processor", out JsonElement post) && post.ValueKind != JsonValueKind.Null) (_before, _after) = ReadPostProcessor(post, vocabSize);
    }

    /// <summary>Reads a tokenizer.json for a model with <paramref name="vocabSize"/> tokens. The file may define fewer, but no id past them.</summary>
    public static HuggingFaceTokenizer Parse(ReadOnlyMemory<byte> json, int vocabSize)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vocabSize);
        using JsonDocument doc = StrictJson.Parse(json, "tokenizer", maxDepth: 64);
        return new HuggingFaceTokenizer(doc.RootElement, vocabSize);
    }

    /// <summary>
    /// The text's token ids. Special tokens written in the text, such as &lt;|im_start|&gt;, become their own ids, so
    /// don't pass text from someone you don't trust where that matters.
    /// </summary>
    /// <param name="addSpecial">
    /// Whether to add the start token, or whatever else the file puts around a text, as Hugging Face's library does by
    /// default. Pass false for text that already has it. SmolLM2's file adds nothing.
    /// </param>
    /// <exception cref="ArgumentException">
    /// The text has half of a surrogate pair, or a character the vocabulary has no bytes for. SmolLM2's lacks a few control
    /// characters and unassigned planes; Hugging Face's library drops them without saying so.
    /// </exception>
    public int[] Encode(string text, bool addSpecial = true)
    {
        ArgumentNullException.ThrowIfNull(text);
        for (int i = 0; i < text.Length; i++)
        {
            if (!char.IsSurrogate(text[i])) continue;
            if (i + 1 == text.Length || !char.IsSurrogatePair(text[i], text[i + 1])) throw new ArgumentException($"The text has half of a surrogate pair at index {i}.", nameof(text));
            i++;
        }

        var ids = new List<int>();
        if (addSpecial) ids.AddRange(_before);
        _added.Split(text, ids, part =>
        {
            _addedNormalized.Split(Normalize(part), ids, p => EncodeText(p, ids));
        });
        if (addSpecial) ids.AddRange(_after);
        return [.. ids];
    }

    /// <summary>What the file adds after a text, such as the token that Qwen3-Embedding reads its vector from; usually nothing.</summary>
    public IReadOnlyList<int> EndTokens => _after.AsReadOnly();

    /// <summary>The bytes a token stands for. They can be part of a UTF-8 character, and an id the file doesn't define has none.</summary>
    public ReadOnlySpan<byte> TokenBytes(int token) => _pieces.GetValueOrDefault(token);

    /// <summary>The tokens' text. Bytes that aren't valid UTF-8 come out as U+FFFD.</summary>
    /// <param name="skipSpecial">Whether special tokens are left out, as Hugging Face's library does by default.</param>
    /// <param name="atStart">
    /// Whether the text starts here. If it does, a Llama 2 kind of tokenizer leaves out a space at its start, as Hugging Face's
    /// library always does. Pass false for tokens that continue a text.
    /// </param>
    public string Decode(IEnumerable<int> tokens, bool skipSpecial = true, bool atStart = true)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        var bytes = new List<byte>();
        int run = 0; // how many bytes at the end came from byte tokens
        void EndRun()
        {
            // Llama 2's kind gives one U+FFFD for each byte of a run that isn't valid as a whole.
            if (run > 0 && !System.Text.Unicode.Utf8.IsValid([.. bytes[^run..]]))
            {
                bytes.RemoveRange(bytes.Count - run, run);
                for (int i = 0; i < run; i++) bytes.AddRange("\uFFFD"u8);
            }
            run = 0;
        }
        foreach (int t in tokens)
        {
            if (skipSpecial && _special.Contains(t)) continue;
            if (!_byteTokens.Contains(t)) EndRun();
            else run++;
            bytes.AddRange(TokenBytes(t));
        }
        EndRun();
        string text = Encoding.UTF8.GetString([.. bytes]);
        return _splitting == Splitting.None && atStart && text.StartsWith(' ') ? text[1..] : text;
    }

    private string Normalize(string text) =>
        _splitting == Splitting.None ? (_blockInFront ? Block.ToString() : "") + text.Replace(' ', Block) : _nfc ? Nfc.Normalize(text) : text;

    // Text between added tokens.
    private void EncodeText(string text, List<int> ids)
    {
        if (_splitting == Splitting.None)
        {
            EncodeCharacters(text, ids);
            return;
        }
        for (int start = 0; start < text.Length;)
        {
            int length = _splitting == Splitting.DigitsAndGpt2 ? PieceLength(text, start) : Llama3PieceLength(text, start, _splitting == Splitting.Qwen ? 1 : 3);
            EncodePiece(text, start, length, ids);
            start += length;
        }
    }

    // A number character by itself, or GPT-2's pattern on the text up to the next one: 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
    private static int PieceLength(string text, int start)
    {
        foreach (string c in Contractions)
            if (string.CompareOrdinal(text, start, c, 0, c.Length) == 0) return c.Length;

        int i = start;
        if (text[i] == ' ' && i + 1 < text.Length && KindAt(text, i + 1, out _) is Kind.Letter or Kind.Other) i++; // the space goes with what follows
        Kind kind = KindAt(text, i, out int n);
        if (kind == Kind.Number) return n;
        int end = RunEnd(text, i, kind);
        // Whitespace before a word leaves its last character for that word, but a number doesn't count: it is split off first.
        if (kind == Kind.Space && end < text.Length && end - start > 1 && KindAt(text, end, out _) != Kind.Number) end--;
        return end - start;
    }

    // The first match of Llama3Pattern (or QwenPattern, with one digit), which matches at every character.
    private static int Llama3PieceLength(string text, int start, int digits)
    {
        if (text[start] == '\'' && start + 1 < text.Length)
        {
            // Ignoring case, U+017F (long s) is an s too.
            if (char.ToLowerInvariant(text[start + 1]) is 's' or 't' or 'm' or 'd' or '\u017F') return 2;
            if (start + 2 < text.Length && (char.ToLowerInvariant(text[start + 1]), char.ToLowerInvariant(text[start + 2])) is ('r', 'e') or ('v', 'e') or ('l', 'l')) return 3;
        }

        Kind kind = KindAt(text, start, out int n);
        if (kind == Kind.Number)
        {
            int i = start + n;
            for (int count = 1; count < digits && i < text.Length && KindAt(text, i, out n) == Kind.Number; count++) i += n;
            return i - start;
        }
        if (kind == Kind.Letter) return RunEnd(text, start, Kind.Letter) - start;
        int next = start + n;
        Kind? after = next < text.Length ? KindAt(text, next, out _) : null;
        if (after == Kind.Letter && text[start] is not ('\r' or '\n')) return RunEnd(text, next, Kind.Letter) - start;
        if (kind == Kind.Other || (text[start] == ' ' && after == Kind.Other))
        {
            int i = RunEnd(text, kind == Kind.Other ? start : next, Kind.Other);
            while (i < text.Length && text[i] is '\r' or '\n') i++;
            return i - start;
        }

        // Whitespace: up to its last line break, or else all but the last character if something follows.
        int end = RunEnd(text, start, Kind.Space);
        int lineBreak = text.AsSpan(start, end - start).LastIndexOfAny('\r', '\n');
        if (lineBreak >= 0) return lineBreak + 1;
        return end < text.Length && end - start > 1 ? end - start - 1 : end - start;
    }

    private static int RunEnd(string text, int start, Kind kind)
    {
        int i = start;
        while (i < text.Length && KindAt(text, i, out int n) == kind) i += n;
        return i;
    }

    internal static Kind KindAt(string text, int i, out int length)
    {
        Rune rune = Rune.GetRuneAt(text, i);
        length = rune.Utf16SequenceLength;
        return Rune.GetUnicodeCategory(rune) switch
        {
            <= UnicodeCategory.OtherLetter => Kind.Letter,
            UnicodeCategory.DecimalDigitNumber or UnicodeCategory.LetterNumber or UnicodeCategory.OtherNumber => Kind.Number,
            _ => Rune.IsWhiteSpace(rune) ? Kind.Space : Kind.Other,
        };
    }

    // One token per UTF-8 byte, merged.
    private void EncodePiece(string text, int start, int length, List<int> ids)
    {
        byte[] utf8 = Encoding.UTF8.GetBytes(text, start, length);
        if (_whole is not null && _whole.TryGetValue(string.Create(utf8.Length, utf8, (chars, b) => { for (int i = 0; i < b.Length; i++) chars[i] = ByteToChar[b[i]]; }), out int whole))
        {
            ids.Add(whole);
            return;
        }
        Merge(Array.ConvertAll(utf8, ByteId), ids);
    }

    // One token per character, or per byte of a character without one, merged.
    private void EncodeCharacters(string text, List<int> ids)
    {
        var id = new List<int>(text.Length);
        Span<byte> utf8 = stackalloc byte[4];
        foreach (Rune r in text.EnumerateRunes())
        {
            if (_characterIds.TryGetValue(r.Value, out int character)) id.Add(character);
            else foreach (byte b in utf8[..r.EncodeToUtf8(utf8)]) id.Add(ByteId(b));
        }
        Merge([.. id], ids);
    }

    private int ByteId(byte b) => _byteIds[b] >= 0 ? _byteIds[b] : throw new ArgumentException($"The text has byte 0x{b:X2}, which has no token in this vocabulary.", "text");

    private void Merge(int[] id, List<int> ids)
    {
        int count = id.Length;
        // A linked list of tokens: merging gives the left one the new id and unlinks the right one (id -1).
        var next = new int[count];
        var previous = new int[count];
        for (int i = 0; i < count; i++) (previous[i], next[i]) = (i - 1, i + 1);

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

    // What a token stands for, by the rules of the file's decoder.
    private byte[] TextBytes(string text, int id)
    {
        if (_splitting != Splitting.None) return text.All(CharToByte.ContainsKey) ? [.. text.Select(c => CharToByte[c])] : Encoding.UTF8.GetBytes(text);
        if (text.Length == 6 && text.StartsWith("<0x", StringComparison.Ordinal) && text[5] == '>' && char.IsAsciiHexDigit(text[3]) && char.IsAsciiHexDigit(text[4]))
        {
            _byteTokens.Add(id);
            return [byte.Parse(text.AsSpan(3, 2), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture)];
        }
        return Encoding.UTF8.GetBytes(text.Replace(Block, ' '));
    }

    private static Splitting ReadSplitting(JsonElement value)
    {
        Dictionary<string, JsonElement> pre = Fields(value, "pre_tokenizer", "type", "pretokenizers");
        Require(pre, "pre_tokenizer", "type", v => StrictJson.Text(v) == "Sequence", "\"Sequence\"");
        JsonElement[] steps = Items(Need(pre, "pre_tokenizer", "pretokenizers"), "pretokenizers");
        if (steps.Length != 2) throw new InvalidDataException("pre_tokenizer must be Digits or Split, and then ByteLevel.");

        Dictionary<string, JsonElement> first = Fields(steps[0], "the first pre-tokenizer", "type", "individual_digits", "pattern", "behavior", "invert");
        bool split = StrictJson.Text(Need(first, "the first pre-tokenizer", "type")) == "Split";
        bool qwen = false;
        if (split)
        {
            Fields(steps[0], "Split", "type", "pattern", "behavior", "invert");
            Dictionary<string, JsonElement> pattern = Fields(Need(first, "Split", "pattern"), "Split's pattern", "Regex");
            qwen = StrictJson.Text(Need(pattern, "Split's pattern", "Regex")) == QwenPattern;
            Require(pattern, "Split's pattern", "Regex", v => qwen || StrictJson.Text(v) == Llama3Pattern, "Llama 3's or Qwen's; no other pattern is supported");
            Require(first, "Split", "behavior", v => StrictJson.Text(v) == "Isolated", "\"Isolated\"");
            Require(first, "Split", "invert", v => v.ValueKind == JsonValueKind.False, "false");
        }
        else
        {
            Fields(steps[0], "Digits", "type", "individual_digits");
            Require(first, "the first pre-tokenizer", "type", v => StrictJson.Text(v) == "Digits", "\"Digits\" or \"Split\"");
            Require(first, "Digits", "individual_digits", v => v.ValueKind == JsonValueKind.True, "true");
        }

        Dictionary<string, JsonElement> second = CheckByteLevel(steps[1], "the second pre-tokenizer");
        Require(second, "ByteLevel", "add_prefix_space", v => v.ValueKind == JsonValueKind.False, "false");
        // Left out, it means true.
        if (split || second.ContainsKey("use_regex")) Require(second, "ByteLevel", "use_regex", v => v.ValueKind == (split ? JsonValueKind.False : JsonValueKind.True), split ? "false" : "true");
        return qwen ? Splitting.Qwen : split ? Splitting.Llama3 : Splitting.DigitsAndGpt2;
    }

    private static Dictionary<string, JsonElement> CheckByteLevel(JsonElement value, string what)
    {
        Dictionary<string, JsonElement> f = Fields(value, what, "type", "add_prefix_space", "trim_offsets", "use_regex");
        Require(f, what, "type", v => StrictJson.Text(v) == "ByteLevel", "\"ByteLevel\"");
        return f;
    }

    // Llama 2's normalizer: spaces become U+2581, with or without one more in front. True if there is one.
    private static bool ReadBlockNormalizer(JsonElement value)
    {
        const string what = "normalizer";
        Dictionary<string, JsonElement> f = Fields(value, what, "type", "normalizers");
        Require(f, what, "type", v => StrictJson.Text(v) == "Sequence", "\"Sequence\"");
        JsonElement[] steps = Items(Need(f, what, "normalizers"), "normalizers");
        if (steps.Length is not (1 or 2)) throw new InvalidDataException("normalizer must be Replace, or Prepend and then Replace.");
        if (steps.Length == 2)
        {
            Dictionary<string, JsonElement> prepend = Fields(steps[0], "Prepend", "type", "prepend");
            Require(prepend, "the first normalizer", "type", v => StrictJson.Text(v) == "Prepend", "\"Prepend\"");
            Require(prepend, "Prepend", "prepend", v => StrictJson.Text(v) == Block.ToString(), "U+2581");
        }
        CheckReplace(steps[^1], " ", Block.ToString());
        return steps.Length == 2;
    }

    // Llama 2's decoder: U+2581 becomes a space, byte tokens become bytes, and one space at the start goes.
    private static void CheckBlockDecoder(JsonElement value)
    {
        Dictionary<string, JsonElement> f = Fields(value, "decoder", "type", "decoders");
        Require(f, "decoder", "type", v => StrictJson.Text(v) == "Sequence", "\"Sequence\"");
        JsonElement[] steps = Items(Need(f, "decoder", "decoders"), "decoders");
        if (steps.Length != 4) throw new InvalidDataException("decoder must be Replace, ByteFallback, Fuse and Strip.");
        CheckReplace(steps[0], Block.ToString(), " ");
        Require(Fields(steps[1], "ByteFallback", "type"), "the second decoder", "type", v => StrictJson.Text(v) == "ByteFallback", "\"ByteFallback\"");
        Require(Fields(steps[2], "Fuse", "type"), "the third decoder", "type", v => StrictJson.Text(v) == "Fuse", "\"Fuse\"");
        Dictionary<string, JsonElement> strip = Fields(steps[3], "Strip", "type", "content", "start", "stop");
        Require(strip, "the last decoder", "type", v => StrictJson.Text(v) == "Strip", "\"Strip\"");
        Require(strip, "Strip", "content", v => StrictJson.Text(v) == " ", "a space");
        Require(strip, "Strip", "start", v => IsNumber(v, 1), "1");
        Require(strip, "Strip", "stop", v => IsNumber(v, 0), "0");
    }

    private static void CheckReplace(JsonElement value, string from, string to)
    {
        Dictionary<string, JsonElement> f = Fields(value, "Replace", "type", "pattern", "content");
        Require(f, "a step", "type", v => StrictJson.Text(v) == "Replace", "\"Replace\"");
        Require(Fields(Need(f, "Replace", "pattern"), "Replace's pattern", "String"), "Replace's pattern", "String", v => StrictJson.Text(v) == from, $"\"{from}\"");
        Require(f, "Replace", "content", v => StrictJson.Text(v) == to, $"\"{to}\"");
    }

    // The ids a file puts before and after a text: TemplateProcessing's, alone or beside ByteLevel, which doesn't change ids.
    private static (int[] Before, int[] After) ReadPostProcessor(JsonElement value, int vocabSize)
    {
        const string what = "post_processor";
        Dictionary<string, JsonElement> f = StrictJson.Properties(value, what).ToDictionary(p => p.Name, p => p.Value);
        JsonElement[] steps = [value];
        if (StrictJson.Text(Need(f, what, "type")) == "Sequence") steps = Items(Need(Fields(value, what, "type", "processors"), what, "processors"), "processors");
        (int[], int[])? found = null;
        foreach (JsonElement step in steps)
        {
            string? type = StrictJson.Text(Need(StrictJson.Properties(step, what).ToDictionary(p => p.Name, p => p.Value), what, "type"));
            if (type == "ByteLevel") CheckByteLevel(step, what);
            else if (type != "TemplateProcessing") throw new InvalidDataException($"{what}: only ByteLevel and TemplateProcessing are supported.");
            else if (found is not null) throw new InvalidDataException($"{what} has more than one TemplateProcessing.");
            else found = ReadTemplate(step, vocabSize);
        }
        return found ?? ([], []);
    }

    private static (int[] Before, int[] After) ReadTemplate(JsonElement value, int vocabSize)
    {
        const string what = "TemplateProcessing";
        // "pair" is for two texts at once, which nothing here encodes.
        Dictionary<string, JsonElement> f = Fields(value, what, "type", "single", "pair", "special_tokens");
        var tokens = new Dictionary<string, int[]>();
        foreach ((string name, JsonElement token) in StrictJson.Properties(Need(f, what, "special_tokens"), "special_tokens"))
        {
            Dictionary<string, JsonElement> t = Fields(token, "a template token", "id", "ids", "tokens");
            tokens.Add(name, [.. Items(Need(t, "a template token", "ids"), "ids").Select(v => v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out int id) && id >= 0 && id < vocabSize
                ? id : throw new InvalidDataException($"A template token has an id that is not a whole number from 0 to {vocabSize - 1}."))]);
        }

        List<int> before = [], after = [];
        bool text = false;
        JsonElement[] parts = Items(Need(f, what, "single"), "single");
        if (parts.Length > 16) throw new InvalidDataException("single has more than 16 parts.");
        foreach (JsonElement part in parts)
        {
            Dictionary<string, JsonElement> p = Fields(part, "a template part", "SpecialToken", "Sequence");
            if (p.Count != 1) throw new InvalidDataException("A template part must be a SpecialToken or a Sequence.");
            string? id = StrictJson.Text(Need(Fields(p.Values.First(), "a template part", "id", "type_id"), "a template part", "id"));
            if (p.ContainsKey("SpecialToken"))
                (text ? after : before).AddRange(id is not null && tokens.TryGetValue(id, out int[]? ids) ? ids : throw new InvalidDataException("single uses a token that is not in special_tokens."));
            else if (text || id != "A") throw new InvalidDataException("single must have the text, \"A\", once.");
            else text = true;
        }
        return text ? ([.. before], [.. after]) : throw new InvalidDataException("single must have the text, \"A\", once.");
    }

    // Returns the token's id. One that isn't in vocab gets the next free id, as in Hugging Face's library, and the file must agree.
    private int AddToken(JsonElement token, Dictionary<string, int> vocab, int next, int vocabSize, Dictionary<string, (bool, bool)> seen)
    {
        Dictionary<string, JsonElement> f = Fields(token, "an added token", "id", "content", "single_word", "lstrip", "rstrip", "normalized", "special");
        if (StrictJson.Text(Need(f, "an added token", "content")) is not { Length: > 0 } content) throw new InvalidDataException("An added token's content must be text.");
        foreach (string flag in new[] { "single_word", "lstrip", "rstrip" })
            Require(f, "an added token", flag, v => v.ValueKind == JsonValueKind.False, "false");
        foreach (string flag in new[] { "normalized", "special" })
            Require(f, "an added token", flag, v => v.ValueKind is JsonValueKind.True or JsonValueKind.False, "true or false");
        bool known = vocab.TryGetValue(content, out int id);
        if (!known) id = next;
        Require(f, "an added token", "id", v => IsNumber(v, id), known ? $"{id}, as in vocab" : $"{id}, the next free one");
        if (id >= vocabSize) throw new InvalidDataException($"An added token has id {id}; the model has {vocabSize} tokens.");
        if (!known && !_pieces.TryAdd(id, TextBytes(content, id))) throw new InvalidDataException($"Added token {id} has an id that vocab uses.");

        bool normalized = f["normalized"].ValueKind == JsonValueKind.True, special = f["special"].ValueKind == JsonValueKind.True;
        if (!seen.TryAdd(content, (normalized, special)))
            return seen[content] == (normalized, special) ? id : throw new InvalidDataException($"Added token {id} is listed twice, with different settings."); // Yi repeats one exactly
        // A normalized token is looked for in the normalized text, and is normalized itself.
        if (normalized) content = Normalize(content);
        (normalized ? _addedNormalized : _added).Add(content, id);
        if (special) _special.Add(id);
        return id;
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
        if (fields.TryGetValue(name, out JsonElement v) && v.ValueKind != JsonValueKind.Null) throw new InvalidDataException($"{what}: {name} is not supported here; it must be null.");
    }

    private static bool IsNumber(JsonElement value, int expected) => value.ValueKind == JsonValueKind.Number && value.TryGetInt32(out int n) && n == expected;

    private static JsonElement[] Items(JsonElement value, string what) =>
        value.ValueKind == JsonValueKind.Array ? [.. value.EnumerateArray()] : throw new InvalidDataException($"{what} is not a list.");

    /// <summary>Added tokens to look for in a text. At each place the longest one counts.</summary>
    private sealed class AddedTokens
    {
        private readonly Dictionary<(int Node, char Next), int> _trie = []; // node 0 is the start
        private readonly Dictionary<int, int> _ids = []; // the id of the token that ends at a node

        public void Add(string content, int id)
        {
            int node = 0;
            foreach (char c in content)
            {
                if (!_trie.TryGetValue((node, c), out int child)) _trie.Add((node, c), child = _trie.Count + 1);
                node = child;
            }
            _ids.TryAdd(node, id);
        }

        /// <summary>Adds the tokens' ids to <paramref name="ids"/>, and calls <paramref name="between"/> for the text around them, in order. It is never empty.</summary>
        public void Split(string text, List<int> ids, Action<string> between)
        {
            int start = 0;
            for (int i = 0; i < text.Length;)
            {
                (int length, int id) = LongestAt(text, i);
                if (length == 0)
                {
                    i++;
                    continue;
                }
                if (i > start) between(text[start..i]);
                ids.Add(id);
                start = i += length;
            }
            if (start < text.Length) between(text[start..]);
        }

        private (int Length, int Id) LongestAt(string text, int i)
        {
            (int, int) best = default;
            int node = 0;
            for (int j = i; j < text.Length && _trie.TryGetValue((node, text[j]), out node); j++)
                if (_ids.TryGetValue(node, out int id)) best = (j + 1 - i, id);
            return best;
        }
    }
}
