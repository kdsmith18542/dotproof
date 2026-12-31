using System.Buffers.Binary;
using System.Text;

namespace DotProof.Model.Conformance;

/// <summary>
/// A small random model shaped like Qwen3: query and key norms, heads that don't add up to the model's width, and a file that
/// stores the shared classifier a second time. Its results are pinned, so every machine must run it to the same bits.
/// </summary>
public static class SyntheticQwen3
{
    public const string QuantizedSha256 = "dcd503afc373ee77807bb540b3ce458d1856950315ac53073cf783cb0c95f59a";
    public const string GreedyLogitsSha256 = "265d45052bcf7c935c17ae85a5454b2f774391e8e0b8f045fd1a8d70baa68bda";
    public const int Steps = 60;

    /// <summary>A config.json for the model: four heads of 24 in a model 64 wide, so queries are 96 wide.</summary>
    public const string Config = """
        {
          "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_act": "silu", "attention_bias": false,
          "hidden_size": 64, "head_dim": 24, "intermediate_size": 172, "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2,
          "vocab_size": 512, "max_position_embeddings": 80, "rms_norm_eps": 1e-06, "rope_theta": 1000000, "rope_scaling": null,
          "sliding_window": null, "use_sliding_window": false, "max_window_layers": 3,
          "tie_word_embeddings": true, "bos_token_id": 0, "eos_token_id": 2, "torch_dtype": "float32"
        }
        """;

    private static readonly Lazy<QuantizedModel> Loaded = new(() =>
    {
        using var file = new SafetensorsFile(new MemoryStream(ModelFile()));
        return QuantizedModel.FromSafetensors(file, HuggingFaceLlama.ParseConfig(Encoding.UTF8.GetBytes(Config)).Config);
    });

    /// <summary>The model with 16-bit activations.</summary>
    public static QuantizedModel Model => Loaded.Value;

    /// <summary>The greedy run without stop tokens.</summary>
    public static GenerationResult Greedy(Kernels.IsaPath path, int maxThreads = 1, bool batchedPrefill = true) =>
        Generator.Run(new Transformer(Model, path, maxThreads), SyntheticCheck.Prompt, Steps, new Sampler(), [], batchedPrefill);

    /// <summary>The model's safetensors file, F32. Values come from a seeded generator and IEEE conversions only.</summary>
    public static byte[] ModelFile()
    {
        ulong s = 20261231;
        var header = new StringBuilder("{");
        var data = new MemoryStream();
        void Add(string name, long[] shape, byte[] bytes)
        {
            header.Append($"{(header.Length > 1 ? "," : "")}\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{string.Join(',', shape)}],\"data_offsets\":[{data.Length},{data.Length + bytes.Length}]}}");
            data.Write(bytes);
        }
        byte[]? embedding = null;
        foreach ((string name, long[] shape) in HuggingFaceLlama.Tensors(HuggingFaceLlama.ParseConfig(Encoding.UTF8.GetBytes(Config)).Config))
        {
            (double offset, double scale) = name switch
            {
                _ when name.EndsWith("q_norm.weight", StringComparison.Ordinal) || name.EndsWith("k_norm.weight", StringComparison.Ordinal) => (1.5, 0.8),
                _ when shape.Length == 1 => (1.0, 0.3),
                "model.embed_tokens.weight" => (0, 0.4),
                _ => (0, 0.22),
            };
            var bytes = new byte[4 * shape.Aggregate(1L, (a, b) => a * b)];
            for (int i = 0; i < bytes.Length; i += 4)
                BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i), (float)(offset + scale * (2.0 * SyntheticModel.Next(ref s) - 1.0)));
            embedding ??= bytes;
            Add(name, shape, bytes);
        }
        Add("lm_head.weight", [512, 64], embedding!);
        return SyntheticSafetensors.Assemble(header.Append('}').ToString(), data.ToArray());
    }
}
