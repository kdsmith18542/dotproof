using System.Text.Json;
using DotProof.Kernels;

namespace DotProof.Model;

/// <summary>
/// A Llama or Qwen3 model as Hugging Face publishes it: the shape and settings come from config.json, the weights from a
/// safetensors file or several.
/// </summary>
/// <param name="Config">The shape and settings. The rotary layout is always <see cref="RopeLayout.Half"/>, the one Hugging Face's Llama files are written for.</param>
/// <param name="StopTokens">config.json's eos_token_id, ascending; empty if it has none.</param>
public sealed record HuggingFaceLlama(ModelConfig Config, IReadOnlyList<int> StopTokens)
{
    /// <summary>
    /// The activation bits a Hugging Face model gets when nobody says: 16, because it stays much closer to the float model.
    /// llama2.c models keep 8, so their hashes and receipts don't change.
    /// </summary>
    public const int DefaultActivationBits = 16;

    /// <summary>
    /// Reads config.json. What Hugging Face's Llama and Qwen3 classes can do and DotProof can't is refused, never ignored:
    /// another model type or activation, biases, scaled or partial rotary embeddings, sliding-window attention, quantized weights.
    /// The model type and the sizes are required, except that a Llama may leave out num_key_value_heads and head_dim. Other fields left out take the defaults Hugging
    /// Face's classes have, but without eos_token_id there are no stop tokens. Fields that aren't checked here are ignored, whatever they say.
    /// </summary>
    /// <param name="activationBits">
    /// How finely DotProof rounds activations (<see cref="ModelSettings.ActivationBits"/>), which is its own choice and not in
    /// the file: 16 (<see cref="ModelSettings.Int3"/>) unless told otherwise, or 8 (<see cref="ModelSettings.Int2"/>).
    /// </param>
    public static HuggingFaceLlama ParseConfig(ReadOnlyMemory<byte> json, int activationBits = DefaultActivationBits)
    {
        if (activationBits is not (8 or 16)) throw new ArgumentOutOfRangeException(nameof(activationBits), "Activations have 8 or 16 bits.");
        using JsonDocument doc = StrictJson.Parse(json, "config", maxDepth: 64);
        // A null means the same as leaving the field out.
        Dictionary<string, JsonElement> f = StrictJson.Properties(doc.RootElement, "config")
            .Where(p => p.Value.ValueKind != JsonValueKind.Null).ToDictionary(p => p.Name, p => p.Value);

        bool qwen3 = Text(f, "model_type") == "qwen3";
        if (!qwen3 && Text(f, "model_type") != "llama") throw new InvalidDataException($"config: model_type is {Raw(f, "model_type")}; only \"llama\" and \"qwen3\" are supported.");
        if (f.ContainsKey("hidden_act") && Text(f, "hidden_act") != "silu") throw new InvalidDataException($"config: hidden_act is {Raw(f, "hidden_act")}; only \"silu\" is supported.");
        foreach (string flag in new[] { "attention_bias", "mlp_bias", "rope_interleaved" })
            if (Flag(f, flag)) throw new InvalidDataException($"config: {flag} is not supported.");
        if (qwen3) CheckFullAttention(f);
        // Neither model type has this field, but other models use it to rotate only part of each head.
        if (f.TryGetValue("partial_rotary_factor", out JsonElement part) && !(part.ValueKind == JsonValueKind.Number && part.TryGetDouble(out double factor) && factor == 1))
            throw new InvalidDataException($"config: partial_rotary_factor is {Raw(f, "partial_rotary_factor")}; only 1 is supported.");
        if (f.ContainsKey("quantization_config")) throw new InvalidDataException("config: quantized checkpoints are not supported; use the float weights.");

        int dim = Int(f, "hidden_size"), heads = Int(f, "num_attention_heads");
        // Hugging Face's Qwen3 has its own defaults for these two, not ones that follow from the other sizes, so the file must say.
        int kvHeads = qwen3 || f.ContainsKey("num_key_value_heads") ? Int(f, "num_key_value_heads") : heads;
        var settings = new ModelSettings(RopeBase(f), RopeLayout.Half, Epsilon(f), QkNorm: qwen3, ActivationBits: activationBits);
        var config = new ModelConfig(dim, Int(f, "intermediate_size"), Int(f, "num_hidden_layers"), heads, kvHeads,
            Int(f, "vocab_size"), Int(f, "max_position_embeddings"), Flag(f, "tie_word_embeddings"))
        {
            Settings = settings,
        };
        if (qwen3 || f.ContainsKey("head_dim")) config = config with { HeadSize = Int(f, "head_dim") };
        if (config.Problem() is string problem) throw new InvalidDataException($"config: {problem}.");

        int[] stops = Stops(f);
        if (stops.Any(t => t < 0 || t >= config.VocabSize)) throw new InvalidDataException($"config: eos_token_id is outside the vocabulary of {config.VocabSize}.");
        return new HuggingFaceLlama(config, stops);
    }

    /// <summary>
    /// The model's tensors by file name, in the order <see cref="TileLayout.Tensors"/> lists them. The classifier is
    /// left out when the model shares it with the embedding.
    /// </summary>
    public static IEnumerable<(string Name, long[] Shape)> Tensors(ModelConfig c)
    {
        long dim = c.Dim, qd = c.QueryDim, kv = c.KvDim, hid = c.HiddenDim;
        yield return ("model.embed_tokens.weight", [c.VocabSize, dim]);
        for (int l = 0; l < c.Layers; l++)
        {
            string p = $"model.layers.{l}.";
            yield return (p + "input_layernorm.weight", [dim]);
            yield return (p + "self_attn.q_proj.weight", [qd, dim]);
            yield return (p + "self_attn.k_proj.weight", [kv, dim]);
            yield return (p + "self_attn.v_proj.weight", [kv, dim]);
            yield return (p + "self_attn.o_proj.weight", [dim, qd]);
            if (c.Settings.QkNorm)
            {
                yield return (p + "self_attn.q_norm.weight", [c.HeadSize]);
                yield return (p + "self_attn.k_norm.weight", [c.HeadSize]);
            }
            yield return (p + "post_attention_layernorm.weight", [dim]);
            yield return (p + "mlp.gate_proj.weight", [hid, dim]);
            yield return (p + "mlp.down_proj.weight", [dim, hid]);
            yield return (p + "mlp.up_proj.weight", [hid, dim]);
        }
        yield return ("model.norm.weight", [dim]);
        if (!c.SharedClassifier) yield return ("lm_head.weight", [c.VocabSize, dim]);
    }

    /// <summary>
    /// Why <paramref name="file"/> doesn't hold exactly this model, or null: every tensor must be there with its shape and
    /// a supported type, and nothing else may be, because an extra tensor (a bias, say) means the model computes something
    /// DotProof wouldn't. There are two exceptions: rotary_emb.inv_freq, which old files store and the rotary base determines,
    /// and lm_head.weight in a model that shares its classifier (Qwen3-0.6B's file has one), if it holds the embedding's
    /// exact values. That comparison is the only check here that reads weights, and it comes last.
    /// </summary>
    public static string? Problem(ISafetensors file, ModelConfig c)
    {
        ArgumentNullException.ThrowIfNull(file);
        ArgumentNullException.ThrowIfNull(c);
        file = WithModelPrefix(file);
        var known = new HashSet<string>();
        foreach ((string name, long[] shape) in Tensors(c))
        {
            if (!file.Tensors.TryGetValue(name, out SafetensorsTensor? t)) return $"{name} is missing";
            if (!t.Shape.SequenceEqual(shape)) return $"{name} has shape [{string.Join(", ", t.Shape)}]; the config needs [{string.Join(", ", shape)}]";
            if (t.DType is not ("BF16" or "F32")) return $"{name} is {t.DType}; only BF16 and F32 weights are supported";
            known.Add(name);
        }
        SafetensorsTensor? copy = c.SharedClassifier ? file.Tensors.GetValueOrDefault("lm_head.weight") : null;
        string? extra = file.Tensors.Keys.Where(n => !known.Contains(n) && n != copy?.Name && !n.EndsWith(".rotary_emb.inv_freq", StringComparison.Ordinal)).Order(StringComparer.Ordinal).FirstOrDefault();
        if (extra is not null) return $"{extra} is not part of the model the config describes";
        return copy is null || SameValues(file, file.Tensors["model.embed_tokens.weight"], copy) ? null
            : "lm_head.weight differs from model.embed_tokens.weight, but the config says they are shared";
    }

    /// <summary>
    /// The file with the tensor names <see cref="Tensors"/> uses. Files saved without the output layer, as Qwen3-Embedding's are,
    /// leave out the "model." that the others start with. Such a file, where no name has it, gets it here; any other is returned as it is.
    /// </summary>
    internal static ISafetensors WithModelPrefix(ISafetensors file) =>
        file is not PrefixedNames && file.Tensors.ContainsKey("embed_tokens.weight") && !file.Tensors.Keys.Any(n => n.StartsWith("model.", StringComparison.Ordinal))
            ? new PrefixedNames(file) : file;

    // Only the names it is looked up by change; the tensors are the file's own.
    private sealed class PrefixedNames(ISafetensors file) : ISafetensors
    {
        public IReadOnlyDictionary<string, SafetensorsTensor> Tensors { get; } =
            file.Tensors.ToDictionary(t => t.Key == "lm_head.weight" ? t.Key : "model." + t.Key, t => t.Value);
        public long Length => file.Length;
        public void ReadFloatBits(SafetensorsTensor tensor, long start, Span<uint> bits) => file.ReadFloatBits(tensor, start, bits);
        public byte[] Sha256() => file.Sha256();
        public void Dispose() => file.Dispose();
    }

    private static bool SameValues(ISafetensors file, SafetensorsTensor a, SafetensorsTensor b)
    {
        if (!a.Shape.SequenceEqual(b.Shape) || b.DType is not ("BF16" or "F32")) return false;
        long count = a.Shape.Aggregate(1L, (x, y) => x * y);
        uint[] left = new uint[1 << 18], right = new uint[1 << 18];
        for (long i = 0; i < count; i += left.Length)
        {
            int n = (int)Math.Min(left.Length, count - i);
            file.ReadFloatBits(a, i, left.AsSpan(0, n));
            file.ReadFloatBits(b, i, right.AsSpan(0, n));
            if (!left.AsSpan(0, n).SequenceEqual(right.AsSpan(0, n))) return false;
        }
        return true;
    }

    // Qwen3 can limit some layers to a window of recent positions. The published models don't, and DotProof can't.
    private static void CheckFullAttention(Dictionary<string, JsonElement> f)
    {
        if (Flag(f, "use_sliding_window")) throw new InvalidDataException("config: use_sliding_window is not supported.");
        if (!f.TryGetValue("layer_types", out JsonElement types)) return;
        if (types.ValueKind != JsonValueKind.Array || types.EnumerateArray().Any(t => t.ValueKind != JsonValueKind.String || StrictJson.Text(t) != "full_attention"))
            throw new InvalidDataException($"config: layer_types is {Raw(f, "layer_types")}; only \"full_attention\" layers are supported.");
    }

    // rope_theta, or the same field inside rope_parameters, where newer configs keep it.
    private static int RopeBase(Dictionary<string, JsonElement> f)
    {
        int? theta = f.ContainsKey("rope_theta") ? WholeNumber(f, "rope_theta") : null;
        foreach (string name in new[] { "rope_scaling", "rope_parameters" })
        {
            if (!f.TryGetValue(name, out JsonElement value)) continue;
            var rope = StrictJson.Properties(value, name).Where(p => p.Value.ValueKind != JsonValueKind.Null).ToDictionary(p => p.Name, p => p.Value);
            foreach (string field in rope.Keys)
            {
                switch (field)
                {
                    case "type" or "rope_type" when Text(rope, field) == "default":
                        break;
                    case "rope_theta":
                        int inner = WholeNumber(rope, field);
                        if (theta is int outer && outer != inner) throw new InvalidDataException($"config: rope_theta is both {outer} and {inner}.");
                        theta = inner;
                        break;
                    default:
                        throw new InvalidDataException($"config: {name} has {field} {Raw(rope, field)}; scaled rotary embeddings are not supported.");
                }
            }
        }
        return theta ?? 10_000;
    }

    private static long Epsilon(Dictionary<string, JsonElement> f)
    {
        if (!f.TryGetValue("rms_norm_eps", out JsonElement e)) return RmsNorm.EpsilonToQ32(1e-6); // LlamaConfig's default
        if (e.ValueKind != JsonValueKind.Number || !e.TryGetDouble(out double eps) || !(eps >= 0 && eps < 1))
            throw new InvalidDataException("config: rms_norm_eps must be a number from 0 up to 1.");
        return RmsNorm.EpsilonToQ32(eps);
    }

    private static int[] Stops(Dictionary<string, JsonElement> f)
    {
        if (!f.TryGetValue("eos_token_id", out JsonElement e)) return [];
        var ids = new List<int>();
        foreach (JsonElement t in e.ValueKind == JsonValueKind.Array ? e.EnumerateArray().ToArray() : [e])
            ids.Add(t.ValueKind == JsonValueKind.Number && t.TryGetInt32(out int id) ? id : throw new InvalidDataException("config: eos_token_id must be a token id or a list of them."));
        return Model.StopTokens.Normalize(ids);
    }

    private static int Int(Dictionary<string, JsonElement> f, string name) =>
        f.TryGetValue(name, out JsonElement v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out int n)
            ? n : throw new InvalidDataException($"config: {name} is {Raw(f, name)}; it must be a 32-bit whole number.");

    // Configs write the rotary base as 10000, 10000.0 or 1e4.
    private static int WholeNumber(Dictionary<string, JsonElement> f, string name) =>
        f[name].ValueKind == JsonValueKind.Number && f[name].TryGetDouble(out double d) && d is >= 0 and <= int.MaxValue && d == Math.Floor(d)
            ? (int)d : throw new InvalidDataException($"config: {name} is {Raw(f, name)}; only a whole number is supported.");

    private static bool Flag(Dictionary<string, JsonElement> f, string name) =>
        f.TryGetValue(name, out JsonElement v) && v.ValueKind switch
        {
            JsonValueKind.True => true,
            JsonValueKind.False => false,
            _ => throw new InvalidDataException($"config: {name} is {Raw(f, name)}; it must be true or false."),
        };

    private static string? Text(Dictionary<string, JsonElement> f, string name) => f.TryGetValue(name, out JsonElement v) ? StrictJson.Text(v) : null;

    // A field as written, for error messages, cut short because the file may hold anything.
    private static string Raw(Dictionary<string, JsonElement> f, string name)
    {
        if (!f.TryGetValue(name, out JsonElement v)) return "missing";
        string raw = v.GetRawText();
        return raw.Length <= 40 ? raw : raw[..40] + "...";
    }
}
