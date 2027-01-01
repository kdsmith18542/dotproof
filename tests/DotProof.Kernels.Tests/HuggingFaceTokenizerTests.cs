using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using DotProof.Model;
using DotProof.Model.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>
/// The tokenizers of SmolLM2 ("byte-level"), Llama 3, Qwen and Llama 2 ("block"): the same ids as Hugging Face's own library, and a
/// tokenizer.json that is broken, or asks for something these don't do, is refused. tokenizer-cases.py makes the expected ids.
/// </summary>
public class HuggingFaceTokenizerTests
{
    private static byte[] Read(string name) => File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, name));

    private static readonly byte[] Json = Read("byte-level-tokenizer.json");
    private static readonly HuggingFaceTokenizer Tok = HuggingFaceTokenizer.Parse(Json, 512);

    // A checked-in tokenizer.json after a change.
    private static HuggingFaceTokenizer Changed(Action<JsonNode> change, int vocabSize = 512, string kind = "byte-level")
    {
        JsonNode root = JsonNode.Parse(Read(kind + "-tokenizer.json"))!;
        change(root);
        return HuggingFaceTokenizer.Parse(Encoding.UTF8.GetBytes(root.ToJsonString()), vocabSize);
    }

    private static string Refused(Action<JsonNode> change, string kind = "byte-level") => Assert.Throws<InvalidDataException>(() => Changed(change, kind: kind)).Message;

    // Puts a JSON value at a path such as added_tokens/0/id.
    private static Action<JsonNode> Set(string path, string value) => r =>
    {
        string[] parts = path.Split('/');
        JsonNode at = parts[..^1].Aggregate(r, (n, p) => int.TryParse(p, out int i) ? n[i]! : n[p]!);
        if (int.TryParse(parts[^1], out int index)) at[index] = JsonNode.Parse(value);
        else at[parts[^1]] = JsonNode.Parse(value);
    };

    // Only these tokens, no added ones.
    private static HuggingFaceTokenizer Small(string vocab, string merges) => Changed(r =>
    {
        r["added_tokens"] = new JsonArray();
        r["model"]!["vocab"] = JsonNode.Parse(vocab);
        r["model"]!["merges"] = JsonNode.Parse(merges);
    });

    [Theory]
    [InlineData("byte-level")]
    [InlineData("llama3")]
    [InlineData("qwen")]
    [InlineData("block")]
    public void Ids_and_text_are_the_ones_hugging_face_gives(string kind)
    {
        HuggingFaceTokenizer tok = HuggingFaceTokenizer.Parse(Read(kind + "-tokenizer.json"), 512);
        using JsonDocument cases = JsonDocument.Parse(Read(kind + "-cases.json"));
        Assert.True(cases.RootElement.GetArrayLength() > 50);
        foreach (JsonElement c in cases.RootElement.EnumerateArray())
        {
            string text = c.GetProperty("text").GetString()!;
            int[] expected = [.. c.GetProperty("ids").EnumerateArray().Select(i => i.GetInt32())];
            int[] ids = tok.Encode(text);
            Assert.True(expected.SequenceEqual(ids), $"{JsonSerializer.Serialize(text)}: expected {string.Join(' ', expected)}, got {string.Join(' ', ids)}");
            Assert.Equal(c.GetProperty("decoded").GetString(), tok.Decode(ids));
            int[] alone = tok.Encode(text, addSpecial: false);
            Assert.Equal(kind is "byte-level" or "qwen" ? ids : ids[1..], alone);
            string back = tok.Decode(alone, skipSpecial: false);
            if (kind == "qwen") Assert.Equal(Nfc.Normalize(text), Nfc.Normalize(back)); // an added token comes back as the file writes it
            else if (kind != "block") Assert.Equal(text, back); // block writes U+2581 as a space
        }
    }

    // SHA-256 of one byte per code point (0 letter, 1 number, 2 whitespace, 3 other), found by asking tokenizers 0.22.1 about
    // each one. If a new .NET fails this, its Unicode tables moved: some text would get other ids than before.
    [Fact]
    public void Every_character_counts_as_hugging_face_counts_it()
    {
        var kinds = new List<byte>();
        for (int c = 0; c <= 0x10FFFF; c++)
        {
            if (c is >= 0xD800 and <= 0xDFFF) continue;
            kinds.Add((byte)HuggingFaceTokenizer.KindAt(char.ConvertFromUtf32(c), 0, out _));
        }
        Assert.Equal("562ca6e0ec89cf525200be0fdd955e912286cdeca59f40bf04057b1e0cad8572", Convert.ToHexStringLower(SHA256.HashData(kinds.ToArray())));
    }

    // SHA-256 of what NFC makes of each code point, alone and between an "e" and two accents of other classes, as nfc-data.py --hash
    // gets it from tokenizers 0.22.1.
    [Fact]
    public void Every_character_is_composed_as_hugging_face_composes_it()
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        for (int c = 0; c <= 0x10FFFF; c++)
        {
            if (c is >= 0xD800 and <= 0xDFFF) continue;
            string s = char.ConvertFromUtf32(c);
            hash.AppendData(Encoding.UTF8.GetBytes(Nfc.Normalize(s) + Nfc.Normalize("e" + s + "\u0334\u0301")));
        }
        Assert.Equal("2e6aaa331cc0c17c5478643efee86445935f0db8a1dd0ba4410c22868f629de4", Convert.ToHexStringLower(hash.GetHashAndReset()));
    }

    [Fact]
    public void A_long_run_of_accents_is_composed_quickly()
    {
        string accents = string.Concat(Enumerable.Repeat("\u0301\u0323", 200_000));
        Assert.Equal("\u1eb9" + new string('\u0323', 199_999) + new string('\u0301', 200_000), Nfc.Normalize("e" + accents));
    }

    [Fact]
    public void Merges_go_by_rank_and_then_from_the_left()
    {
        const string vocab = """{"a":0,"b":1,"c":2,"ab":3,"bc":4,"aa":5}""";
        Assert.Equal([0, 4], Small(vocab, """[["b","c"],["a","b"]]""").Encode("abc"));
        Assert.Equal([3, 2], Small(vocab, """[["a","b"],["b","c"]]""").Encode("abc"));
        Assert.Equal([5, 0], Small(vocab, """[["a","a"]]""").Encode("aaa"));
        Assert.Equal([0, 4], Small(vocab, """["b c","a b"]""").Encode("abc")); // as older files write merges
        Assert.Equal([0, 4], Small(vocab, """[["a","b"],["b","c"],["a","b"]]""").Encode("abc")); // the last rank counts
    }

    [Fact]
    public void A_long_run_of_one_character_is_encoded_quickly()
    {
        int[] ids = Tok.Encode(new string('=', 1_000_000));
        Assert.Equal(1_000_000, ids.Sum(i => Tok.TokenBytes(i).Length));
    }

    [Fact]
    public void The_longest_special_token_wins_and_only_special_ones_are_left_out_of_the_text()
    {
        HuggingFaceTokenizer tok = Changed(r =>
        {
            foreach ((string text, int id, bool special) in new[] { ("<|im_end|>\n", 512, true), ("[x]", 513, false) })
            {
                r["model"]!["vocab"]![text] = id;
                JsonNode added = r["added_tokens"]![0]!.DeepClone();
                (added["id"], added["content"], added["special"]) = (id, text, special);
                r["added_tokens"]!.AsArray().Add(added);
            }
        }, vocabSize: 514);
        Assert.Equal([512, 2, 513], tok.Encode("<|im_end|>\n<|im_end|>[x]"));
        Assert.Equal("[x]", tok.Decode([512, 2, 513]));
        Assert.Equal("<|im_end|>\n<|im_end|>[x]", tok.Decode([512, 2, 513], skipSpecial: false));
    }

    [Fact]
    public void Text_that_cannot_be_encoded_is_refused_instead_of_shortened()
    {
        Assert.Contains("0x04", Assert.Throws<ArgumentException>(() => Tok.Encode("a\u0004b")).Message); // SmolLM2 has no token for this byte
        Assert.Contains("index 1", Assert.Throws<ArgumentException>(() => Tok.Encode("a\ud83d")).Message);
        Assert.Contains("index 0", Assert.Throws<ArgumentException>(() => Tok.Encode("\ude42")).Message);
    }

    [Fact]
    public void Decoding_takes_any_ids()
    {
        int[] smile = Tok.Encode("🙂");
        Assert.True(smile.Length > 1);
        Assert.Equal("\uFFFD", Tok.Decode(smile[..^1]));
        Assert.Equal("a", Tok.Decode([.. Tok.Encode("a"), 512, -1, int.MaxValue]));
        Assert.Equal("", Tok.Decode([]));
    }

    [Fact]
    public void It_feeds_a_hugging_face_model()
    {
        QuantizedModel model = SyntheticSafetensors.Load("F32");
        GenerationResult r = Generator.Run(new Transformer(model, IsaPath.Scalar), Tok.Encode("Once upon a time"), 4, new Sampler(), [0]);
        Assert.InRange(r.Tokens.Length, 1, 4);
        Assert.NotNull(Tok.Decode(r.Tokens));
    }

    [Theory]
    [InlineData("version", "\"2.0\"")]
    [InlineData("truncation", "{\"max_length\":8}")]
    [InlineData("padding", "{}")]
    [InlineData("normalizer", "{\"type\":\"NFKC\"}")]
    [InlineData("normalizer", "{\"type\":\"NFC\",\"surprise\":1}")]
    [InlineData("post_processor", "{\"type\":\"TemplateProcessing\"}")]
    [InlineData("post_processor", "{\"type\":\"Sequence\",\"processors\":[],\"surprise\":1}")]
    [InlineData("pre_tokenizer", "null")]
    [InlineData("pre_tokenizer/type", "\"Split\"")]
    [InlineData("pre_tokenizer/pretokenizers", "[]")]
    [InlineData("pre_tokenizer/pretokenizers/0/type", "\"Punctuation\"")]
    [InlineData("pre_tokenizer/pretokenizers/0/individual_digits", "false")]
    [InlineData("pre_tokenizer/pretokenizers/1/type", "\"Metaspace\"")]
    [InlineData("pre_tokenizer/pretokenizers/1/add_prefix_space", "true")]
    [InlineData("pre_tokenizer/pretokenizers/1/use_regex", "false")]
    [InlineData("decoder", "null")]
    [InlineData("decoder/type", "\"WordPiece\"")]
    [InlineData("model", "[]")]
    [InlineData("model/type", "\"Unigram\"")]
    [InlineData("model/dropout", "0.1")]
    [InlineData("model/unk_token", "\"<|endoftext|>\"")]
    [InlineData("model/continuing_subword_prefix", "\"##\"")]
    [InlineData("model/end_of_word_suffix", "\"</w>\"")]
    [InlineData("model/byte_fallback", "true")]
    [InlineData("model/vocab", "[]")]
    [InlineData("model/merges", "{}")]
    [InlineData("model/merges/0", "[\"a\"]")]
    [InlineData("model/merges/0", "[\"a\",\"b\",\"c\"]")]
    [InlineData("model/merges/0", "[\"a\",1]")]
    [InlineData("model/merges/0", "[\"\",\"a\"]")]
    [InlineData("model/merges/0", "\"ab\"")]
    [InlineData("model/merges/0", "[\"a\",\"nope\"]")]
    [InlineData("model/merges/0", "[\"q\",\"q\"]")]
    [InlineData("added_tokens", "null")]
    [InlineData("added_tokens/0/id", "1")]
    [InlineData("added_tokens/0/id", "0.5")]
    [InlineData("added_tokens/0/content", "\"\"")]
    [InlineData("added_tokens/0/content", "\"<|not in vocab|>\"")]
    [InlineData("added_tokens/0/single_word", "true")]
    [InlineData("added_tokens/0/lstrip", "true")]
    [InlineData("added_tokens/0/rstrip", "true")]
    [InlineData("added_tokens/0/normalized", "1")]
    [InlineData("added_tokens/0/special", "1")]
    [InlineData("surprise", "1")]
    [InlineData("model/surprise", "1")]
    [InlineData("added_tokens/0/surprise", "1")]
    [InlineData("pre_tokenizer/pretokenizers/1/surprise", "1")]
    public void A_setting_that_would_change_the_ids_is_refused(string path, string value) => Refused(Set(path, value));

    [Theory]
    [InlineData("normalizer", "{\"type\":\"NFKC\"}")]
    [InlineData("normalizer", "{\"type\":\"NFC\",\"surprise\":1}")]
    [InlineData("pre_tokenizer", "null")]
    [InlineData("pre_tokenizer/pretokenizers/0/pattern/Regex", "\"\\\\s+\"")]
    [InlineData("pre_tokenizer/pretokenizers/0/pattern", "{\"String\":\" \"}")]
    [InlineData("pre_tokenizer/pretokenizers/0/behavior", "\"Removed\"")]
    [InlineData("pre_tokenizer/pretokenizers/0/invert", "true")]
    [InlineData("pre_tokenizer/pretokenizers/0/individual_digits", "true")]
    [InlineData("pre_tokenizer/pretokenizers/1/use_regex", "true")]
    [InlineData("pre_tokenizer/pretokenizers/1/add_prefix_space", "true")]
    [InlineData("model/ignore_merges", "1")]
    [InlineData("added_tokens/0/id", "504")] // not the next free one
    [InlineData("added_tokens/3/id", "512")]
    [InlineData("post_processor", "{}")]
    [InlineData("post_processor/type", "\"BertProcessing\"")]
    [InlineData("post_processor/processors", "null")]
    [InlineData("post_processor/processors/0/type", "\"RobertaProcessing\"")]
    [InlineData("post_processor/processors/0", "{\"type\":\"TemplateProcessing\",\"single\":[{\"Sequence\":{\"id\":\"A\",\"type_id\":0}}],\"special_tokens\":{}}")] // a second one
    [InlineData("post_processor/processors/1/surprise", "1")]
    [InlineData("post_processor/processors/1/single", "[]")]
    [InlineData("post_processor/processors/1/single", "[{\"Sequence\":{\"id\":\"B\",\"type_id\":0}}]")]
    [InlineData("post_processor/processors/1/single", "[{\"Sequence\":{\"id\":\"A\",\"type_id\":0}},{\"Sequence\":{\"id\":\"A\",\"type_id\":0}}]")]
    [InlineData("post_processor/processors/1/single/0", "{\"SpecialToken\":{\"id\":\"<|other|>\",\"type_id\":0}}")]
    [InlineData("post_processor/processors/1/single/0", "{\"SpecialToken\":{\"id\":7,\"type_id\":0}}")]
    [InlineData("post_processor/processors/1/single/0", "{}")]
    [InlineData("post_processor/processors/1/single/0", "3")]
    [InlineData("post_processor/processors/1/special_tokens/<|begin|>/ids", "[512]")]
    [InlineData("post_processor/processors/1/special_tokens/<|begin|>/ids", "[-1]")]
    [InlineData("post_processor/processors/1/special_tokens/<|begin|>/ids", "[\"1\"]")]
    public void A_llama_3_file_with_another_setting_is_refused(string path, string value) => Refused(Set(path, value), "llama3");

    [Theory]
    [InlineData("normalizer", "null")]
    [InlineData("normalizer/normalizers", "[]")]
    [InlineData("normalizer/normalizers/0/type", "\"Strip\"")]
    [InlineData("normalizer/normalizers/0/prepend", "\"_\"")]
    [InlineData("normalizer/normalizers/1/content", "\"_\"")]
    [InlineData("normalizer/normalizers/1/pattern", "{\"Regex\":\" \"}")]
    [InlineData("pre_tokenizer", "{\"type\":\"Metaspace\",\"replacement\":\"\u2581\",\"prepend_scheme\":\"first\",\"split\":false}")]
    [InlineData("decoder", "{\"type\":\"ByteLevel\"}")]
    [InlineData("decoder/decoders/0/content", "\"\"")]
    [InlineData("decoder/decoders/1/type", "\"Fuse\"")]
    [InlineData("decoder/decoders/3/start", "0")]
    [InlineData("decoder/decoders/3/stop", "1")]
    [InlineData("decoder/decoders/3/content", "\"_\"")]
    [InlineData("model/byte_fallback", "false")]
    [InlineData("model/ignore_merges", "true")]
    [InlineData("model/dropout", "0.1")]
    [InlineData("post_processor/special_tokens", "{}")]
    [InlineData("added_tokens/1/lstrip", "true")]
    public void A_llama_2_file_with_another_setting_is_refused(string path, string value) => Refused(Set(path, value), "block");

    [Fact]
    public void A_template_can_put_tokens_after_the_text_too()
    {
        HuggingFaceTokenizer tok = Changed(r => r["post_processor"]!["single"]!.AsArray().Add(JsonNode.Parse("{\"SpecialToken\":{\"id\":\"<s>\",\"type_id\":0}}")), kind: "block");
        Assert.Equal([1, .. tok.Encode("hi", addSpecial: false), 1], tok.Encode("hi"));
        Assert.Equal([1, 1], tok.Encode(""));
        Assert.Equal([1], tok.EndTokens);
        Assert.Empty(tok.Encode("", addSpecial: false));
    }

    [Fact]
    public void Only_the_start_of_a_llama_2_text_loses_a_space()
    {
        HuggingFaceTokenizer tok = HuggingFaceTokenizer.Parse(Read("block-tokenizer.json"), 512);
        int[] ids = tok.Encode("word", addSpecial: false);
        Assert.Equal(("word", " word"), (tok.Decode(ids), tok.Decode(ids, atStart: false)));
        // A model can produce bytes that aren't text: each byte of such a run gives one U+FFFD.
        int first = tok.Encode("\u00e9", addSpecial: false)[^2];
        Assert.Equal("\uFFFD\uFFFDword", tok.Decode([first, first, .. ids]).Replace(" ", ""));
    }

    [Fact]
    public void A_character_without_byte_tokens_is_refused_instead_of_becoming_unknown()
    {
        HuggingFaceTokenizer tok = Changed(r =>
        {
            r["model"]!["vocab"]!.AsObject().Remove("<0xC3>");
        }, kind: "block");
        Assert.Contains("0xC3", Assert.Throws<ArgumentException>(() => tok.Encode("caf\u00e9")).Message);
    }

    [Theory]
    [InlineData("llama3")]
    [InlineData("qwen")]
    [InlineData("block")]
    public void The_other_kinds_are_quick_on_long_text_and_never_fail_on_a_broken_file(string kind)
    {
        byte[] json = Read(kind + "-tokenizer.json");
        HuggingFaceTokenizer tok = HuggingFaceTokenizer.Parse(json, 512);
        foreach (string unit in new[] { "=", " ", "a", "\n", " \n", "the ", "7", "'", "\u00e9" })
        {
            string text = string.Concat(Enumerable.Repeat(unit, 300_000 / unit.Length));
            Assert.Equal(text, tok.Decode(tok.Encode(text, addSpecial: false)));
        }

        for (int n = 0; n < json.Length; n += 97) Assert.Throws<InvalidDataException>(() => HuggingFaceTokenizer.Parse(json[..n], 512));
        var random = new Random(1);
        for (int i = 0; i < 1000; i++)
        {
            byte[] file = [.. json];
            file[random.Next(file.Length)] = (byte)random.Next(256);
            try
            {
                HuggingFaceTokenizer t = HuggingFaceTokenizer.Parse(file, 512);
                t.Decode(t.Encode("Hello <s> 42 <|end|>\n caf\u00e9"));
            }
            catch (Exception e) when (e is InvalidDataException or ArgumentException)
            {
            }
        }
    }

    [Theory]
    [InlineData("512")]
    [InlineData("-1")]
    [InlineData("1.5")]
    [InlineData("\"3\"")]
    [InlineData("99999999999")]
    [InlineData("17")] // taken by "!"
    public void A_vocabulary_id_must_be_a_new_one_inside_the_model(string id) => Refused(r => r["model"]!["vocab"]!["zzz"] = JsonNode.Parse(id));

    [Fact]
    public void Broken_files_are_refused()
    {
        void Bad(byte[] file) => Assert.Throws<InvalidDataException>(() => HuggingFaceTokenizer.Parse(file, 512));
        string text = Encoding.UTF8.GetString(Json);
        Bad([]);
        Bad("null"u8.ToArray());
        Bad("{}"u8.ToArray());
        Bad([.. Json, (byte)'x']);
        Bad(Encoding.UTF8.GetBytes(new string('[', 1000)));
        Bad(Encoding.UTF8.GetBytes(text.Replace("\"version\"", "\"version\": \"1.0\", \"version\"")));
        Bad(Encoding.UTF8.GetBytes(text.Replace("\"\\u0120p\": ", "\"\\ud800\": ")));
        Refused(r => r["model"]!["vocab"]![""] = 511);
        Assert.Contains("listed twice", Refused(r =>
        {
            JsonNode again = r["added_tokens"]![0]!.DeepClone();
            again["special"] = false;
            r["added_tokens"]!.AsArray().Add(again);
        }));
        Changed(r => r["added_tokens"]!.AsArray().Add(r["added_tokens"]![0]!.DeepClone())); // the same one again changes nothing
        foreach (string name in new[] { "version", "pre_tokenizer", "decoder", "model" }) Refused(r => r.AsObject().Remove(name));

        // Cut anywhere, or with any byte changed, a file is refused or read, and never fails in another way.
        for (int n = 0; n < Json.Length; n += 97) Bad(Json[..n]);
        var random = new Random(1);
        for (int i = 0; i < 1000; i++)
        {
            byte[] file = [.. Json];
            file[random.Next(file.Length)] = (byte)random.Next(256);
            try
            {
                HuggingFaceTokenizer.Parse(file, 512).Encode("Hello <|im_end|> 42");
            }
            catch (Exception e) when (e is InvalidDataException or ArgumentException)
            {
            }
        }
    }
}
