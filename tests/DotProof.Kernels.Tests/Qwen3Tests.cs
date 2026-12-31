using System.Security.Cryptography;
using System.Text;
using DotProof.Model;
using DotProof.Model.Conformance;
using DotProof.Receipts;
using DotProof.Receipts.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>
/// Qwen3's differences from Llama: query and key norms and a head size of its own. The synthetic Qwen3 model must run to the
/// same bits on every path, from memory and from tiles, as planned, and its receipts and manifests must verify.
/// </summary>
public class Qwen3Tests
{
    private const string ManifestSha256 = "f530ea07c3d91f0ebbbc01389258e4cc73c624aee43e58b85c74632cdf51efcd", GreedyHead = "640d21ef162b8ceed69cf5bdf244a83a82ab1c0282cc9f3fb3b3cccfc5969a91";

    private static HuggingFaceLlama Config(string json) => HuggingFaceLlama.ParseConfig(Encoding.UTF8.GetBytes(json));
    private static SafetensorsFile Open(byte[] file) => new(new MemoryStream(file));

    private static readonly byte[] FileSha256 = SHA256.HashData(SyntheticQwen3.ModelFile());
    private static readonly Gate4Subject Subject = new("synthetic Qwen3", SyntheticQwen3.Model, FileSha256, new byte[32], 1024, SyntheticCheck.Prompt, SyntheticQwen3.Steps)
    {
        StopTokens = [2],
    };

    private static void AllPass(IEnumerable<Gate4Result> results, int atLeast)
    {
        var list = results.ToList();
        Assert.True(list.Count >= atLeast, $"{list.Count} checks, expected at least {atLeast}");
        Assert.All(list, r => Assert.True(r.Passed, $"{r.Name}: {r.Detail}"));
    }

    [Fact]
    public void Published_config_gives_its_shape_and_settings()
    {
        // The published config.json of Qwen/Qwen3-0.6B, shortened to the fields that matter here and a few that don't.
        HuggingFaceLlama m = Config("""
            {"architectures": ["Qwen3ForCausalLM"], "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 151643, "eos_token_id": 151645,
             "head_dim": 128, "hidden_act": "silu", "hidden_size": 1024, "intermediate_size": 3072, "max_position_embeddings": 40960, "max_window_layers": 28,
             "model_type": "qwen3", "num_attention_heads": 16, "num_hidden_layers": 28, "num_key_value_heads": 8, "rms_norm_eps": 1e-06, "rope_scaling": null,
             "rope_theta": 1000000, "sliding_window": null, "tie_word_embeddings": true, "use_sliding_window": false, "vocab_size": 151936}
            """);
        Assert.Equal(new ModelConfig(1024, 3072, 28, 16, 8, 151936, 40960, true)
        {
            Settings = new ModelSettings(1_000_000, RopeLayout.Half, 4295, QkNorm: true, ActivationBits: 16), HeadSize = 128,
        }, m.Config);
        Assert.Equal((2048, 1024, true), (m.Config.QueryDim, m.Config.KvDim, m.Config.HasOwnHeadSize));
        Assert.Equal("dotproof-int/3", m.Config.Settings.Arithmetic);
        Assert.Equal([151645], m.StopTokens);
        // Without the second copy of the embedding that its file stores.
        Assert.Equal((310, 596_049_920L), (HuggingFaceLlama.Tensors(m.Config).Count(), HuggingFaceLlama.Tensors(m.Config).Sum(t => t.Shape.Aggregate(1L, (a, b) => a * b))));
    }

    [Theory]
    [InlineData("\"head_dim\": 24, ", "", "head_dim is missing")]
    [InlineData("\"head_dim\": 24", "\"head_dim\": null", "head_dim is missing")]
    [InlineData("\"head_dim\": 24", "\"head_dim\": 23", "head size")]
    [InlineData("\"head_dim\": 24", "\"head_dim\": 0", "head size")]
    [InlineData("\"head_dim\": 24", "\"head_dim\": -24", "head size")]
    [InlineData("\"head_dim\": 24", "\"head_dim\": 1073741824", "at most")]
    [InlineData("\"num_key_value_heads\": 2", "\"num_key_value_heads\": null", "num_key_value_heads is missing")]
    [InlineData("\"attention_bias\": false", "\"attention_bias\": true", "attention_bias")]
    [InlineData("\"use_sliding_window\": false", "\"use_sliding_window\": true", "use_sliding_window")]
    [InlineData("\"max_window_layers\": 3", "\"layer_types\": [\"full_attention\", \"sliding_attention\"]", "layer_types")]
    [InlineData("\"max_window_layers\": 3", "\"layer_types\": \"full_attention\"", "layer_types")]
    [InlineData("\"model_type\": \"qwen3\"", "\"model_type\": \"qwen3_moe\"", "model_type")]
    public void Configs_it_cannot_run_are_refused(string from, string to, string reason)
    {
        Assert.Contains(from, SyntheticQwen3.Config);
        Assert.Contains(reason, Assert.Throws<InvalidDataException>(() => Config(SyntheticQwen3.Config.Replace(from, to))).Message);
    }

    [Fact]
    public void A_head_size_equal_to_the_usual_one_is_not_separate()
    {
        ModelConfig c = Config(SyntheticQwen3.Config.Replace("\"head_dim\": 24", "\"head_dim\": 16")).Config;
        Assert.False(c.HasOwnHeadSize);
        Assert.Equal((c with { HeadSize = 24 }) with { HeadSize = 16 }, c);
        // dotproof-int/1 lists no head size anywhere, so it can't have a separate one.
        Assert.Contains("head size", (SyntheticCheck.Model.Config with { HeadSize = 10 }).Problem());
        Assert.Null((SyntheticSettingsCheck.Model.Config with { HeadSize = 10 }).Problem());
    }

    [Fact]
    public void A_stored_copy_of_a_shared_classifier_must_be_the_embedding()
    {
        byte[] file = SyntheticQwen3.ModelFile();
        file[^2] ^= 1; // in lm_head.weight, the last tensor
        using SafetensorsFile changed = Open(file);
        Assert.Contains("lm_head.weight differs", Assert.Throws<InvalidDataException>(() => QuantizedModel.FromSafetensors(changed, SyntheticQwen3.Model.Config)).Message);
    }

    [Fact]
    public void A_llama_file_is_not_a_qwen3_model_and_the_other_way_round()
    {
        using SafetensorsFile qwen = Open(SyntheticQwen3.ModelFile());
        ModelConfig c = SyntheticQwen3.Model.Config, plain = c with { Settings = c.Settings with { QkNorm = false } };
        Assert.Contains("k_norm.weight is not part of", HuggingFaceLlama.Problem(qwen, plain));
        Assert.Contains("q_proj.weight has shape", HuggingFaceLlama.Problem(qwen, c with { HeadSize = 16 }));
        using SafetensorsFile llama = Open(SyntheticSafetensors.ModelFile("F32"));
        ModelConfig l = Config(SyntheticSafetensors.Config).Config;
        Assert.Contains("q_norm.weight is missing", HuggingFaceLlama.Problem(llama, l with { Settings = l.Settings with { QkNorm = true } }));
        Assert.Throws<ArgumentException>(() => QuantizedModel.FromCheckpoint(SyntheticSettingsCheck.Checkpoint, SyntheticSettingsCheck.Settings with { QkNorm = true }));
    }

    [Fact]
    public void Every_path_gives_the_pinned_logits()
    {
        Assert.Equal(SyntheticQwen3.QuantizedSha256, SyntheticQwen3.Model.Sha256());
        foreach (IsaPath path in Int8MatMul.SupportedPaths())
            foreach ((int threads, bool batched) in new[] { (1, true), (1, false), (4, true) })
                Assert.Equal(SyntheticQwen3.GreedyLogitsSha256, SyntheticQwen3.Greedy(path, threads, batched).LogitsSha256);
    }

    [Fact]
    public void The_integer_model_stays_close_to_the_float_one()
    {
        using SafetensorsFile file = Open(SyntheticQwen3.ModelFile());
        var reference = FloatReference.FromSafetensors(file, SyntheticQwen3.Model.Config);
        var rounded = FloatReference.FromQuantized(SyntheticQwen3.Model); // the same weights as the integer model
        AccuracyModel integer = AccuracyModel.Integer("integer", SyntheticQwen3.Model, 40);
        double worst = 0, worstRounded = 0, largest = 0;
        for (int pos = 0; pos < 40; pos++)
        {
            int token = pos * 37 % 512;
            double[] f = reference.Forward(token, pos), q = integer.Forward(token, pos);
            largest = Math.Max(largest, f.Max(Math.Abs));
            worst = Math.Max(worst, f.Zip(q, (a, b) => Math.Abs(a - b)).Max());
            worstRounded = Math.Max(worstRounded, rounded.Forward(token, pos).Zip(q, (a, b) => Math.Abs(a - b)).Max());
        }
        Assert.True(worstRounded < 0.005 * largest, $"with the same weights, logits differ by up to {worstRounded}; the largest is {largest}");
        Assert.True(worst < 0.1 * largest, $"logits differ by up to {worst}; the largest is {largest}");
    }

    [Fact]
    public void It_runs_from_tiles_as_planned_and_its_manifest_and_receipts_verify()
    {
        (ModelManifest m, MemoryTileStore store) = Gate4Check.Build(Subject);
        ReceiptSigningKey key = ReceiptSigningKey.Generate();
        Assert.Equal(["layers.0.wo", "layers.0.q_norm", "layers.0.k_norm", "layers.0.ffn_norm"], m.Tensors.Skip(5).Take(4).Select(t => t.Name));
        AllPass(Gate4Check.Tiles(Subject, m, store, ManifestSha256), 6);
        AllPass(Gate4Check.Plans(Subject, m, store, SyntheticQwen3.GreedyLogitsSha256), 1 + 3 * (m.Config.Layers + 1));
        AllPass(Gate4Check.Replays(Subject, m, store), 4 * (m.Config.Layers + 1));
        AllPass(Gate4Check.Planner(Subject, m), 10);
        AllPass(Gate4Check.Manifests(Subject, m, store, key), 40);
        AllPass(Gate4Check.ReceiptsFromTiles(Subject, m, store, key, 0, 0, GreedyHead), 7);
    }

    [Fact]
    public void Every_tampered_receipt_is_rejected()
    {
        var model = new ReceiptModel(SyntheticQwen3.Model, FileSha256, new byte[32]);
        ReceiptChain chain = Recorder.Record(model, SyntheticCheck.Prompt, SyntheticQwen3.Steps, 0, 0, [], Int8MatMul.SupportedPaths().Last());
        Assert.All(Gate3Check.Tampered("Qwen3", chain, model, ReceiptSigningKey.Generate()), r => Assert.True(r.Passed, $"{r.Name}: {r.Detail}"));
    }
}
