using System.Buffers.Binary;
using System.Text;
using DotProof.Model;
using DotProof.Model.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>
/// Hugging Face models: the same weights give the same integer model whichever file they come from, and a file or
/// config that is broken, or describes a model DotProof doesn't run, is refused.
/// </summary>
public class SafetensorsTests
{
    private static SafetensorsFile Open(byte[] file) => new(new MemoryStream(file));

    private static SafetensorsFile Open(string header, int dataBytes = 0) => Open(SyntheticSafetensors.Assemble(header, new byte[dataBytes]));

    private static string Refused(string header, int dataBytes = 0) => Assert.Throws<InvalidDataException>(() => Open(header, dataBytes)).Message;

    private static HuggingFaceLlama Config(string json) => HuggingFaceLlama.ParseConfig(Encoding.UTF8.GetBytes(json), activationBits: 8);

    private static string Tensor(string name, string dtype, string shape, long begin, long end) =>
        $"\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":{shape},\"data_offsets\":[{begin},{end}]}}";

    [Theory]
    [InlineData("F32")]
    [InlineData("BF16")]
    public void Safetensors_weights_give_the_pinned_integer_model(string dtype) =>
        Assert.Equal(SyntheticSafetensors.QuantizedSha256(dtype), SyntheticSafetensors.Load(dtype).Sha256());

    [Fact]
    public void A_bf16_file_gives_the_same_model_as_its_values_written_as_float32()
    {
        byte[] file = SyntheticModel.ModelFile(SyntheticSettingsCheck.Seed, sharedClassifier: false);
        for (int i = 28; i < file.Length; i += 4) file[i] = file[i + 1] = 0; // the bits a bfloat16 doesn't have
        QuantizedModel cut = QuantizedModel.FromCheckpoint(Llama2Checkpoint.Parse(file), SyntheticSettingsCheck.Settings);
        Assert.Equal(cut.Sha256(), SyntheticSafetensors.Load("BF16").Sha256());
    }

    [Fact]
    public void A_shared_classifier_is_the_embedding()
    {
        byte[] full = SyntheticSafetensors.ModelFile("F32");
        ModelConfig tied = Config(SyntheticSafetensors.Config.Replace("\"tie_word_embeddings\": false", "\"tie_word_embeddings\": true")).Config;
        using (SafetensorsFile f = Open(full))
            Assert.Contains("lm_head.weight differs from model.embed_tokens.weight", Assert.Throws<InvalidDataException>(() => QuantizedModel.FromSafetensors(f, tied)).Message);

        // lm_head.weight sorts first, so its bytes are the first 4 × 512 × 64 of the data.
        using SafetensorsFile all = Open(full);
        const int cls = 4 * 512 * 64;
        Assert.Equal(all.Tensors["lm_head.weight"].Offset + cls, all.Tensors["model.embed_tokens.weight"].Offset);
        string header = "{" + string.Join(',', all.Tensors.Values.Where(t => t.Name != "lm_head.weight").Select(t =>
        {
            long begin = t.Offset - all.Tensors["model.embed_tokens.weight"].Offset;
            return Tensor(t.Name, t.DType, $"[{string.Join(',', t.Shape)}]", begin, begin + t.Bytes);
        })) + "}";
        using SafetensorsFile shared = Open(SyntheticSafetensors.Assemble(header, full[(int)all.Tensors["model.embed_tokens.weight"].Offset..]));
        QuantizedModel m = QuantizedModel.FromSafetensors(shared, tied);
        Assert.Same(m.Embedding, m.Classifier);
        Assert.Equal(SyntheticSettingsCheck.Model.Embedding.Values, m.Embedding.Values);
        Assert.Contains("lm_head.weight is missing", Assert.Throws<InvalidDataException>(() => QuantizedModel.FromSafetensors(shared, tied with { SharedClassifier = false })).Message);
    }

    [Fact]
    public void Tensors_past_2_GB_are_found_and_read()
    {
        // A stream that is zeros except for the header and the last tensor, so nothing that size is allocated.
        const long big = 3L << 30;
        byte[] header = SyntheticSafetensors.Assemble("{" + Tensor("big", "U8", $"[{big}]", 0, big) + "," + Tensor("w", "BF16", "[2,2]", big, big + 8) + "}", []);
        byte[] last = [0x80, 0x3F, 0x00, 0xC0, 0x01, 0x00, 0x00, 0x80]; // 1, −2, the smallest subnormal, −0
        using var f = new SafetensorsFile(new SparseStream(header, big, last));
        var bits = new uint[4];
        f.ReadFloatBits(f.Tensors["w"], 0, bits);
        Assert.Equal([0x3F80_0000u, 0xC000_0000u, 0x0001_0000u, 0x8000_0000u], bits);
        f.ReadFloatBits(f.Tensors["w"], 1, bits.AsSpan(0, 1));
        Assert.Equal(0xC000_0000u, bits[0]);
        Assert.Throws<ArgumentOutOfRangeException>(() => f.ReadFloatBits(f.Tensors["w"], 1, bits));
        Assert.Throws<ArgumentOutOfRangeException>(() => f.ReadFloatBits(f.Tensors["w"], -1, bits));
        Assert.Contains("only BF16 and F32", Assert.Throws<InvalidDataException>(() => f.ReadFloatBits(f.Tensors["big"], 0, bits)).Message);
    }

    [Fact]
    public void Loading_never_holds_the_float_weights_together()
    {
        // The largest read is a megabyte of float32 however large the tensor, here 4 MB.
        const int rows = 4096, cols = 256;
        var stream = new SparseStream(SyntheticSafetensors.Assemble("{" + Tensor("w", "F32", $"[{rows},{cols}]", 0, 4L * rows * cols) + "}", []), 4L * rows * cols, []);
        using var f = new SafetensorsFile(stream);
        long before = GC.GetAllocatedBytesForCurrentThread();
        QuantMatrix m = QuantMatrix.FromSafetensors(f, f.Tensors["w"]);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.All(m.Scales, s => Assert.Equal(0, s));
        Assert.True(allocated < rows * (cols + 8) + (1 << 20) + 65536, $"allocated {allocated} bytes");
    }

    [Fact]
    public void A_file_on_disk_is_hashed_whole_and_stays_readable()
    {
        byte[] bytes = SyntheticSafetensors.ModelFile("BF16");
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllBytes(path, bytes);
            using (SafetensorsFile f = SafetensorsFile.Open(path))
            {
                Assert.Equal(System.Security.Cryptography.SHA256.HashData(bytes), f.Sha256());
                Assert.Equal(SyntheticSafetensors.QuantizedSha256("BF16"), QuantizedModel.FromSafetensors(f, Config(SyntheticSafetensors.Config).Config).Sha256());
            }
            File.WriteAllBytes(path, bytes[..100]);
            Assert.Throws<InvalidDataException>(() => SafetensorsFile.Open(path));
        }
        finally
        {
            File.Delete(path); // also shows that a refused file was closed, on Windows
        }
    }

    [Fact]
    public void What_the_format_allows_is_accepted()
    {
        Assert.Empty(Open("{}").Tensors);
        Assert.Empty(Open("{\"__metadata__\":{\"note\":\"any text\"}}").Tensors);
        // Header order doesn't matter, a tensor may be empty or a scalar, and other types may sit beside the weights.
        using SafetensorsFile f = Open("{" + string.Join(',', Tensor("b", "I64", "[]", 4, 12), Tensor("e", "F32", "[0,7]", 4, 4), Tensor("a", "BF16", "[2]", 0, 4),
            Tensor("z", "F32", "[9223372036854775807,9223372036854775807,0]", 12, 12)) + "}", 12);
        Assert.Equal((4, 8L, 0L), (f.Tensors.Count, f.Tensors["b"].Bytes, f.Tensors["z"].Bytes));
    }

    [Fact]
    public void Broken_headers_are_refused()
    {
        Assert.Throws<InvalidDataException>(() => Open([]));
        Assert.Throws<InvalidDataException>(() => Open([1, 0, 0, 0, 0, 0, 0]));
        Assert.Throws<InvalidDataException>(() => Open(new byte[8]));
        foreach (ulong length in new[] { 3ul, 100_000_001ul, 1ul << 63, ulong.MaxValue })
        {
            byte[] file = [0, 0, 0, 0, 0, 0, 0, 0, (byte)'{', (byte)'}'];
            BinaryPrimitives.WriteUInt64LittleEndian(file, length);
            Assert.Contains("header claims", Assert.Throws<InvalidDataException>(() => Open(file)).Message);
        }

        string good = Tensor("a", "F32", "[2]", 0, 8);
        Assert.Single(Open("{" + good + "}", 8).Tensors);
        Assert.Contains("doesn't start with", Refused(" {}"));
        Assert.Contains("doesn't start with", Refused("[]"));
        Assert.Contains("not valid JSON", Refused("{" + good, 8));
        Assert.Contains("not valid JSON", Refused("{" + good + ",}", 8));
        Assert.Contains("not valid JSON", Refused("{" + good + "} x", 8));
        Assert.Contains("not valid JSON", Refused("{/**/" + good + "}", 8));
        Assert.Contains("not valid JSON", Refused("{\"a\":" + new string('[', 100_000) + new string(']', 100_000) + "}"));
        Assert.Contains("not valid UTF-8", Assert.Throws<InvalidDataException>(() => Open([2, 0, 0, 0, 0, 0, 0, 0, (byte)'{', 0xFF])).Message);
        Assert.Contains("not valid text", Refused("{" + Tensor("\\ud800", "F32", "[2]", 0, 8) + "}", 8));
        Assert.Contains("twice", Refused("{" + Tensor("a", "F32", "[1]", 0, 4) + "," + Tensor("\\u0061", "F32", "[1]", 4, 8) + "}", 8));
        Assert.Contains("twice", Refused("{\"a\":{\"dtype\":\"F32\",\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}", 8));
        Assert.Contains("not a string", Refused("{\"__metadata__\":{\"n\":1}}"));
        Assert.Contains("not a JSON object", Refused("{\"__metadata__\":\"text\"}"));
        Assert.Contains("not a JSON object", Refused("{\"a\":1}"));
    }

    [Theory]
    [InlineData("{\"shape\":[2],\"data_offsets\":[0,8]}", "needs dtype")]
    [InlineData("{\"dtype\":\"F32\",\"data_offsets\":[0,8]}", "needs dtype")]
    [InlineData("{\"dtype\":\"F32\",\"shape\":[2]}", "needs dtype")]
    [InlineData("{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8],\"extra\":0}", "unknown field")]
    [InlineData("{\"dtype\":4,\"shape\":[2],\"data_offsets\":[0,8]}", "dtype is not a string")]
    [InlineData("{\"dtype\":\"F33\",\"shape\":[2],\"data_offsets\":[0,8]}", "unsupported dtype")]
    [InlineData("{\"dtype\":\"F32\",\"shape\":2,\"data_offsets\":[0,8]}", "shape is not a list")]
    [InlineData("{\"dtype\":\"F32\",\"shape\":[-2],\"data_offsets\":[0,8]}", "whole number")]
    [InlineData("{\"dtype\":\"F32\",\"shape\":[2.5],\"data_offsets\":[0,8]}", "whole number")]
    [InlineData("{\"dtype\":\"F32\",\"shape\":[\"2\"],\"data_offsets\":[0,8]}", "whole number")]
    [InlineData("{\"dtype\":\"F32\",\"shape\":[9223372036854775808],\"data_offsets\":[0,8]}", "whole number")]
    [InlineData("{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[0,8]}", "more bytes than the file has")]
    [InlineData("{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,8]}", "its shape needs 4 bytes")]
    [InlineData("{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,8]}", "its shape needs 0 bytes")]
    // 2^62 × 4 bytes wraps to 0, and 2^32 × 2^32 × 4 + 8 to 8, in 64 bits.
    [InlineData("{\"dtype\":\"F32\",\"shape\":[4611686018427387904],\"data_offsets\":[0,0]}", "more bytes than the file has")]
    [InlineData("{\"dtype\":\"F32\",\"shape\":[4294967296,4294967296],\"data_offsets\":[0,8]}", "more bytes than the file has")]
    [InlineData("{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[8,0]}", "a begin and an end")]
    [InlineData("{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8,8]}", "a begin and an end")]
    [InlineData("{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[1,9]}", "a begin and an end")]
    [InlineData("{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[-8,0]}", "whole number")]
    public void Broken_tensor_entries_are_refused(string entry, string reason) => Assert.Contains(reason, Refused("{\"a\":" + entry + "}", 8));

    [Fact]
    public void Tensors_must_cover_the_data_exactly_once()
    {
        string a = Tensor("a", "F32", "[1]", 0, 4);
        Assert.Contains("starts at data byte 8", Refused("{" + a + "," + Tensor("b", "F32", "[1]", 8, 12) + "}", 12)); // gap
        Assert.Contains("starts at data byte 0", Refused("{" + a + "," + Tensor("b", "F32", "[1]", 0, 4) + "}", 4)); // overlap
        Assert.Contains("starts at data byte 2", Refused("{" + a + "," + Tensor("b", "BF16", "[2]", 2, 6) + "}", 6)); // partial overlap
        Assert.Contains("starts at data byte 2", Refused("{" + a + "," + Tensor("b", "F32", "[0]", 2, 2) + "}", 4)); // empty, inside another
        Assert.Contains("starts at data byte 4", Refused("{" + Tensor("b", "F32", "[1]", 4, 8) + "}", 8)); // unused start
        Assert.Contains("the file has 5", Refused("{" + a + "}", 5)); // unused end
        Assert.Contains("the file has 1", Refused("{}", 1));
    }

    [Fact]
    public void Every_cut_or_changed_file_loads_as_a_valid_file_or_is_refused_cleanly()
    {
        byte[] good = SyntheticSafetensors.Assemble("{" + Tensor("a", "BF16", "[2,3]", 0, 12) + "," + Tensor("b", "F32", "[]", 12, 16) + "}", new byte[16]);
        for (int n = 0; n < good.Length; n++) Assert.Throws<InvalidDataException>(() => Open(good[..n]));
        int headerEnd = good.Length - 16, accepted = 0;
        for (int i = 0; i < headerEnd; i++)
        {
            for (int v = 0; v < 256; v++)
            {
                byte[] bad = [.. good];
                bad[i] = (byte)v;
                try
                {
                    using SafetensorsFile f = Open(bad);
                    // A change that is let through, such as another letter in a name, still has to describe the file exactly.
                    Assert.Equal(f.Length, f.Tensors.Values.Sum(t => t.Bytes) + f.Tensors.Values.Min(t => t.Offset));
                    foreach (SafetensorsTensor t in f.Tensors.Values.Where(t => t.DType is "BF16")) f.ReadFloatBits(t, 0, new uint[t.Bytes / 2]);
                    accepted++;
                }
                catch (InvalidDataException) { }
            }
        }
        Assert.InRange(accepted, headerEnd, 256 * headerEnd / 2);
    }

    [Fact]
    public void A_file_that_does_not_hold_the_model_is_refused()
    {
        ModelConfig c = Config(SyntheticSafetensors.Config).Config;
        byte[] good = SyntheticSafetensors.ModelFile("BF16");
        string text = Encoding.Latin1.GetString(good);
        string Problem(string from, string to)
        {
            Assert.Equal(from.Length, to.Length);
            Assert.Contains(from, text);
            using SafetensorsFile f = Open(Encoding.Latin1.GetBytes(text.Replace(from, to)));
            return Assert.Throws<InvalidDataException>(() => QuantizedModel.FromSafetensors(f, c)).Message;
        }
        Assert.Contains("model.layers.1.mlp.up_proj.weight is missing", Problem("model.layers.1.mlp.up_proj.weight", "model.layers.7.mlp.up_proj.weight"));
        Assert.Contains("the config needs [172, 64]", Problem("up_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[172,64]", "up_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[64,172]"));
        Assert.Contains("is I16; only BF16 and F32", Problem("up_proj.weight\":{\"dtype\":\"BF16\"", "up_proj.weight\":{\"dtype\":\"I16\" "));

        using SafetensorsFile ok = Open(good);
        Assert.Contains("model.layers.2.input_layernorm.weight is not part of", Assert.Throws<InvalidDataException>(() => QuantizedModel.FromSafetensors(ok, c with { Layers = 2 })).Message);
        Assert.Contains("model.layers.3.input_layernorm.weight is missing", Assert.Throws<InvalidDataException>(() => QuantizedModel.FromSafetensors(ok, c with { Layers = 4 })).Message);

        // NaN and infinity, in a matrix and in a norm, are refused by name.
        foreach (string name in new[] { "model.layers.1.mlp.up_proj.weight", "model.norm.weight" })
        {
            foreach (ushort v in new ushort[] { 0x7FC0, 0xFF80 })
            {
                byte[] bad = [.. good];
                BinaryPrimitives.WriteUInt16LittleEndian(bad.AsSpan((int)ok.Tensors[name].Offset + 10), v);
                using SafetensorsFile f = Open(bad);
                Assert.StartsWith(name + ": The weights contain an infinity or NaN", Assert.Throws<InvalidDataException>(() => QuantizedModel.FromSafetensors(f, c)).Message);
            }
        }
    }

    [Fact]
    public void An_extra_tensor_is_refused_unless_it_is_a_stored_rotary_table()
    {
        byte[] good = SyntheticSafetensors.ModelFile("BF16");
        int headerBytes = (int)BinaryPrimitives.ReadInt64LittleEndian(good), data = good.Length - 8 - headerBytes;
        string header = Encoding.UTF8.GetString(good, 8, headerBytes).TrimEnd()[..^1];
        ModelConfig c = Config(SyntheticSafetensors.Config).Config;
        SafetensorsFile With(string name) => Open(SyntheticSafetensors.Assemble(header + "," + Tensor(name, "F32", "[4]", data, data + 16) + "}", [.. good[(8 + headerBytes)..], .. new byte[16]]));
        using SafetensorsFile bias = With("model.layers.0.self_attn.q_proj.bias");
        Assert.Contains("q_proj.bias is not part of", HuggingFaceLlama.Problem(bias, c));
        using SafetensorsFile table = With("model.layers.0.self_attn.rotary_emb.inv_freq");
        Assert.Equal(SyntheticSafetensors.QuantizedSha256("BF16"), QuantizedModel.FromSafetensors(table, c).Sha256());
    }

    [Fact]
    public void SmolLM2_config_gives_its_shape_and_settings()
    {
        // The published config.json of HuggingFaceTB/SmolLM2-135M, shortened to the fields that matter here and a few that don't.
        HuggingFaceLlama m = Config("""
            {"architectures": ["LlamaForCausalLM"], "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 0, "eos_token_id": 0,
             "hidden_act": "silu", "hidden_size": 576, "initializer_range": 0.041666666666666664, "intermediate_size": 1536, "is_llama_config": true,
             "max_position_embeddings": 8192, "model_type": "llama", "num_attention_heads": 9, "num_hidden_layers": 30, "num_key_value_heads": 3,
             "pretraining_tp": 1, "rms_norm_eps": 1e-05, "rope_interleaved": false, "rope_scaling": null, "rope_theta": 100000,
             "tie_word_embeddings": true, "torch_dtype": "bfloat16", "use_cache": true, "vocab_size": 49152}
            """);
        Assert.Equal(new ModelConfig(576, 1536, 30, 9, 3, 49152, 8192, true) { Settings = new ModelSettings(100_000, RopeLayout.Half, 42950) }, m.Config);
        Assert.Equal("dotproof-int/2", m.Config.Settings.Arithmetic);
        Assert.Equal([0], m.StopTokens);
        // 134.5 million weights in 272 tensors, which as BF16 is the 269 MB the model page lists.
        Assert.Equal((272, 134_515_008L), (HuggingFaceLlama.Tensors(m.Config).Count(), HuggingFaceLlama.Tensors(m.Config).Sum(t => t.Shape.Aggregate(1L, (a, b) => a * b))));
    }

    private const string Minimal = "{\"model_type\":\"llama\",\"hidden_size\":64,\"intermediate_size\":172,\"num_hidden_layers\":3,\"num_attention_heads\":8,\"vocab_size\":512,\"max_position_embeddings\":96,\"rms_norm_eps\":1e-6}";

    [Fact]
    public void Config_defaults_and_equivalent_spellings()
    {
        HuggingFaceLlama m = Config(Minimal);
        Assert.Equal(new ModelConfig(64, 172, 3, 8, 8, 512, 96, false) { Settings = new ModelSettings(10_000, RopeLayout.Half, 4295) }, m.Config);
        Assert.Empty(m.StopTokens);
        foreach (string same in new[] { "\"rope_theta\":10000.0", "\"rope_theta\":1e4", "\"rope_theta\":null", "\"rope_scaling\":{\"type\":\"default\"}", "\"head_dim\":8",
            "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":10000.0}", "\"rope_theta\":10000,\"rope_parameters\":{\"rope_theta\":10000}", "\"mlp_bias\":false", "\"anything\":[{}]" })
            Assert.Equal(m.Config, Config(Minimal[..^1] + "," + same + "}").Config);
        Assert.Equal(500_000, Config(Minimal[..^1] + ",\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":500000.0}}").Config.Settings.RopeBase);
        // Left out or null, ε is what Hugging Face's Llama uses: the same settings, and so the same hashes, as writing it.
        foreach (string eps in new[] { "", ",\"rms_norm_eps\":null", ",\"rms_norm_eps\":1e-06", ",\"rms_norm_eps\":0.000001" })
            Assert.Equal(m.Config, Config(Minimal.Replace(",\"rms_norm_eps\":1e-6", eps)).Config);
        Assert.Equal(m.Config with { HeadSize = 16 }, Config(Minimal[..^1] + ",\"head_dim\":16}").Config);
        Assert.Equal([2, 7], Config(Minimal[..^1] + ",\"eos_token_id\":[7,2,7]}").StopTokens);
    }

    [Theory]
    [InlineData("\"attention_bias\":true", "attention_bias")]
    [InlineData("\"attention_bias\":1", "true or false")]
    [InlineData("\"mlp_bias\":true", "mlp_bias")]
    [InlineData("\"rope_interleaved\":true", "rope_interleaved")]
    [InlineData("\"hidden_act\":\"gelu\"", "hidden_act")]
    [InlineData("\"hidden_act\":null,\"head_dim\":15", "head size")]
    [InlineData("\"head_dim\":1.5", "head_dim")]
    [InlineData("\"quantization_config\":{\"bits\":4}", "quantized")]
    [InlineData("\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":32.0}", "scaled rotary")]
    [InlineData("\"rope_scaling\":{\"type\":\"linear\",\"factor\":2.0}", "scaled rotary")]
    [InlineData("\"rope_scaling\":{\"factor\":2.0}", "scaled rotary")]
    [InlineData("\"rope_scaling\":\"linear\"", "not a JSON object")]
    [InlineData("\"partial_rotary_factor\":0.5", "partial_rotary_factor is 0.5")]
    [InlineData("\"partial_rotary_factor\":\"1\"", "partial_rotary_factor")]
    [InlineData("\"rope_theta\":10000.5", "whole number")]
    [InlineData("\"rope_theta\":1e300", "whole number")]
    [InlineData("\"rope_theta\":\"10000\"", "whole number")]
    [InlineData("\"rope_theta\":1", "rotary base")]
    [InlineData("\"rope_theta\":10000,\"rope_parameters\":{\"rope_theta\":100000}", "both 10000 and 100000")]
    [InlineData("\"num_key_value_heads\":3", "heads")]
    [InlineData("\"num_key_value_heads\":0", "positive")]
    [InlineData("\"eos_token_id\":512", "vocabulary")]
    [InlineData("\"eos_token_id\":-1", "vocabulary")]
    [InlineData("\"eos_token_id\":\"2\"", "eos_token_id")]
    [InlineData("\"vocab_size\":512", "twice")]
    public void Configs_dotproof_cannot_run_are_refused(string field, string reason) =>
        Assert.Contains(reason, Assert.Throws<InvalidDataException>(() => Config(Minimal[..^1] + "," + field + "}")).Message);

    [Theory]
    [InlineData("\"llama\"", "\"mistral\"")]
    [InlineData("\"llama\"", "\"\\ud800\"")]
    [InlineData("\"model_type\"", "\"type\"")]
    [InlineData("\"hidden_size\":64,", "")]
    [InlineData("\"hidden_size\":64", "\"hidden_size\":65")]
    [InlineData("\"hidden_size\":64", "\"hidden_size\":64.5")]
    [InlineData("\"hidden_size\":64", "\"hidden_size\":4294967360")]
    [InlineData("\"hidden_size\":64", "\"hidden_size\":-64")]
    [InlineData("\"vocab_size\":512", "\"vocab_size\":2147483647")]
    [InlineData("1e-6", "1")]
    [InlineData("1e-6", "-1e-6")]
    [InlineData("1e-6", "1e999")]
    [InlineData("1e-6", "\"1e-6\"")]
    [InlineData("1e-6", "true")]
    [InlineData("{", "[")]
    public void Broken_configs_are_refused(string from, string to) =>
        Assert.Throws<InvalidDataException>(() => Config(Minimal.Replace(from, to)));

    /// <summary>A read-only stream: <paramref name="head"/>, then zeros, then <paramref name="tail"/> after <paramref name="zeros"/> of them.</summary>
    private sealed class SparseStream(byte[] head, long zeros, byte[] tail) : Stream
    {
        public override bool CanRead => true;
        public override bool CanSeek => true;
        public override bool CanWrite => false;
        public override long Length => head.Length + zeros + tail.Length;
        public override long Position { get; set; }

        public override int Read(byte[] buffer, int offset, int count) => Read(buffer.AsSpan(offset, count));

        public override int Read(Span<byte> buffer)
        {
            int n = (int)Math.Min(buffer.Length, Length - Position);
            for (int i = 0; i < n; i++, Position++)
                buffer[i] = Position < head.Length ? head[Position] : Position >= head.Length + zeros ? tail[Position - head.Length - zeros] : (byte)0;
            return n;
        }

        public override void Flush() { }
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }
}
