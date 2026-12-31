using System.Buffers.Binary;
using System.Text;

namespace DotProof.Model.Conformance;

/// <summary>
/// <see cref="SyntheticSettingsCheck"/>'s model as Hugging Face files, so every machine checks that a safetensors file
/// gives the same integer model as the llama2.c file with the same weights.
/// </summary>
public static class SyntheticSafetensors
{
    /// <summary>The pinned integer model: for F32 the llama2.c file's own hash, for BF16 the hash with every weight cut to its top 16 bits.</summary>
    public static string QuantizedSha256(string dtype) => dtype == "F32" ? SyntheticSettingsCheck.QuantizedSha256 : Bf16QuantizedSha256;

    private const string Bf16QuantizedSha256 = "29d4f4132dc04f7426b01576fda88250d5dce71cc914d537b105f9d9f536c1b8";

    /// <summary>A config.json for the model.</summary>
    public const string Config = """
        {
          "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_act": "silu", "attention_bias": false,
          "hidden_size": 64, "intermediate_size": 172, "num_hidden_layers": 3, "num_attention_heads": 8, "num_key_value_heads": 4,
          "vocab_size": 512, "max_position_embeddings": 96, "rms_norm_eps": 1e-06, "rope_theta": 100000, "rope_scaling": null,
          "tie_word_embeddings": false, "bos_token_id": 0, "eos_token_id": [2, 0], "torch_dtype": "float32"
        }
        """;

    /// <summary>Loads the model from its safetensors file.</summary>
    public static QuantizedModel Load(string dtype)
    {
        using var file = new SafetensorsFile(new MemoryStream(ModelFile(dtype)));
        return QuantizedModel.FromSafetensors(file, HuggingFaceLlama.ParseConfig(Encoding.UTF8.GetBytes(Config), activationBits: 8).Config);
    }

    /// <summary>Loads the model from its shards.</summary>
    public static QuantizedModel LoadSharded(string dtype)
    {
        (byte[] index, IReadOnlyDictionary<string, byte[]> shards) = Shards(dtype);
        using var files = new ShardedSafetensors(index, name => new MemoryStream(shards[name]));
        return QuantizedModel.FromSafetensors(files, HuggingFaceLlama.ParseConfig(Encoding.UTF8.GetBytes(Config), activationBits: 8).Config);
    }

    /// <summary>The model split over <paramref name="count"/> files that each hold every so-many-th tensor, and their index.</summary>
    public static (byte[] Index, IReadOnlyDictionary<string, byte[]> Shards) Shards(string dtype, int count = 3)
    {
        byte[] file = ModelFile(dtype);
        using var whole = new SafetensorsFile(new MemoryStream(file));
        var map = new List<string>();
        var shards = new Dictionary<string, byte[]>();
        for (int s = 0; s < count; s++)
        {
            string shard = $"model-{s + 1:D5}-of-{count:D5}.safetensors";
            var entries = new List<string>();
            var data = new MemoryStream();
            foreach (SafetensorsTensor t in whole.Tensors.Values.OrderBy(t => t.Name, StringComparer.Ordinal).Where((_, i) => i % count == s))
            {
                entries.Add($"\"{t.Name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{string.Join(',', t.Shape)}],\"data_offsets\":[{data.Length},{data.Length + t.Bytes}]}}");
                data.Write(file, (int)t.Offset, (int)t.Bytes);
                map.Add($"\"{t.Name}\":\"{shard}\"");
            }
            shards.Add(shard, Assemble($"{{{string.Join(',', entries)}}}", data.ToArray()));
        }
        return (Encoding.UTF8.GetBytes($"{{\"metadata\":{{\"total_size\":{shards.Values.Sum(f => (long)f.Length)}}},\"weight_map\":{{{string.Join(',', map)}}}}}"), shards);
    }

    /// <summary>The model's safetensors file, with its tensors in name order as the reference writer puts them.</summary>
    public static byte[] ModelFile(string dtype)
    {
        Llama2Checkpoint ck = SyntheticSettingsCheck.Checkpoint;
        ModelConfig c = ck.Config;
        uint[][] perLayer = [ck.RmsAtt, ck.Wq, ck.Wk, ck.Wv, ck.Wo, ck.RmsFfn, ck.W1, ck.W2, ck.W3];
        var tensors = new List<(string Name, long[] Shape, ReadOnlyMemory<uint> Bits)>();
        int i = 0;
        foreach ((string name, long[] shape) in HuggingFaceLlama.Tensors(c))
        {
            int n = (int)shape.Aggregate(1L, (a, b) => a * b), layer = (i - 1) / perLayer.Length;
            tensors.Add((name, shape, name switch
            {
                "model.embed_tokens.weight" => ck.TokenEmbedding,
                "model.norm.weight" => ck.RmsFinal,
                "lm_head.weight" => ck.Classifier,
                _ => perLayer[(i - 1) % perLayer.Length].AsMemory(layer * n, n),
            }));
            i++;
        }
        int size = dtype == "F32" ? 4 : 2;
        var header = new StringBuilder("{\"__metadata__\":{\"format\":\"pt\"}");
        var data = new MemoryStream();
        var value = new byte[4];
        foreach ((string name, long[] shape, ReadOnlyMemory<uint> bits) in tensors.OrderBy(t => t.Name, StringComparer.Ordinal))
        {
            header.Append($",\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{string.Join(',', shape)}],\"data_offsets\":[{data.Length},{data.Length + (long)size * bits.Length}]}}");
            foreach (uint b in bits.Span)
            {
                BinaryPrimitives.WriteUInt32LittleEndian(value, b);
                data.Write(value, 4 - size, size); // a bfloat16 is a float32's top two bytes
            }
        }
        header.Append('}');
        return Assemble(header.ToString(), data.ToArray());
    }

    /// <summary>Puts a header and data together as a file, without checking them; the header is padded with spaces to a multiple of 8.</summary>
    public static byte[] Assemble(string header, byte[] data)
    {
        byte[] json = Encoding.UTF8.GetBytes(header);
        int padded = (json.Length + 7) / 8 * 8;
        var file = new byte[8 + padded + data.Length];
        BinaryPrimitives.WriteInt64LittleEndian(file, padded);
        file.AsSpan(8, padded).Fill((byte)' ');
        json.CopyTo(file.AsSpan(8));
        data.CopyTo(file.AsSpan(8 + padded));
        return file;
    }
}
