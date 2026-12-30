using System.Text.Json;
using DotProof.Model;
using DotProof.Model.Conformance;
using DotProof.Receipts;
using DotProof.Receipts.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>
/// A model's settings (rotary base, pair layout, norm epsilon) and a run's stop tokens: each one changes the model's
/// hash or the receipt, models with llama2.c's settings keep the hashes and files they always had, and neither format
/// can be passed off as the other.
/// </summary>
public class ModelSettingsTests
{
    private static readonly ModelSettings Other = SyntheticSettingsCheck.Settings;

    private static string Fixture(string name) => File.ReadAllText(Path.Combine(AppContext.BaseDirectory, name)).ReplaceLineEndings("\n").TrimEnd();

    private static string Written(SealedReceipt r) => ReceiptFile.Write(r).ReplaceLineEndings("\n");

    [Fact]
    public void Each_setting_changes_the_model_hash_and_the_logits()
    {
        ModelSettings llama = ModelSettings.Llama2C;
        ModelSettings[] all =
        [
            llama, llama with { RopeBase = 100_000 }, llama with { RopeLayout = RopeLayout.Half }, llama with { NormEpsilonQ32 = 1L << 28 },
            Other, Other with { RopeBase = 10_000 }, Other with { RopeLayout = RopeLayout.Interleaved }, Other with { NormEpsilonQ32 = 1L << 28 },
        ];
        QuantizedModel[] models = [.. all.Select(s => QuantizedModel.FromCheckpoint(SyntheticCheck.Checkpoint, s))];
        Assert.Equal(all.Length, models.Select(m => m.Sha256()).Distinct().Count());
        Assert.Equal(all.Length, models.Select(m => Generator.Run(new Transformer(m), SyntheticCheck.Prompt, 20, new Sampler(), []).LogitsSha256).Distinct().Count());
        // Only llama2.c's settings are the first version, and naming them changes nothing.
        Assert.Equal(all.Select((_, i) => i == 0 ? "dotproof-int/1" : "dotproof-int/2"), all.Select(s => s.Arithmetic));
        Assert.Equal(SyntheticCheck.QuantizedSha256, models[0].Sha256());
        // The smallest change to epsilon counts too, though it may not move any logit.
        Assert.NotEqual(models[0].Sha256(), QuantizedModel.FromCheckpoint(SyntheticCheck.Checkpoint, llama with { NormEpsilonQ32 = llama.NormEpsilonQ32 + 1 }).Sha256());
    }

    [Fact]
    public void Half_split_pairs_with_reordered_weights_give_the_interleaved_model_bit_for_bit()
    {
        // The two layouts pair up different elements of a head. Moving each head's rows of wq and wk to match, as
        // Hugging Face's Llama conversion does, must therefore give exactly the same logits.
        byte[] file = SyntheticModel.ModelFile(SyntheticCheck.Seed), moved = [.. file];
        const int dim = SyntheticModel.Dim, layers = SyntheticModel.Layers, hs = dim / SyntheticModel.Heads, row = 4 * dim;
        int wq = 28 + 4 * (SyntheticModel.Vocab * dim + layers * dim);
        int rows = layers * dim + layers * SyntheticModel.KvHeads * hs; // wq's rows, then wk's
        for (int r = 0; r < rows; r++)
        {
            int head = r - r % hs, i = r % hs;
            file.AsSpan(wq + r * row, row).CopyTo(moved.AsSpan(wq + (head + (i % 2) * (hs / 2) + i / 2) * row));
        }
        QuantizedModel half = QuantizedModel.FromCheckpoint(Llama2Checkpoint.Parse(moved), ModelSettings.Llama2C with { RopeLayout = RopeLayout.Half });
        Assert.Equal(SyntheticCheck.GreedyLogitsSha256, Generator.Run(new Transformer(half), SyntheticCheck.Prompt, SyntheticCheck.Steps, new Sampler(), []).LogitsSha256);
        // Without the setting, the same weights give something else.
        QuantizedModel wrong = QuantizedModel.FromCheckpoint(Llama2Checkpoint.Parse(moved));
        Assert.NotEqual(SyntheticCheck.GreedyLogitsSha256, Generator.Run(new Transformer(wrong), SyntheticCheck.Prompt, SyntheticCheck.Steps, new Sampler(), []).LogitsSha256);
    }

    [Fact]
    public void The_integer_model_follows_the_float_model_with_other_settings()
    {
        double Error(ModelSettings floatSettings)
        {
            var f = new FloatReference(SyntheticSettingsCheck.Checkpoint, floatSettings);
            var t = new Transformer(SyntheticSettingsCheck.Model);
            var logits = new int[SyntheticModel.Vocab];
            double sum = 0, max = 0;
            for (int p = 0; p < SyntheticCheck.Prompt.Length; p++)
            {
                double[] fl = f.Forward(SyntheticCheck.Prompt[p], p);
                t.Forward(SyntheticCheck.Prompt.AsSpan(p, 1), p, logits);
                for (int i = 0; i < fl.Length; i++) (sum, max) = (sum + Math.Abs(logits[i] / 65536.0 - fl[i]), Math.Max(max, Math.Abs(fl[i])));
            }
            return sum / (SyntheticCheck.Prompt.Length * SyntheticModel.Vocab) / max;
        }
        double right = Error(Other);
        Assert.True(right < 0.02, $"mean error {right} of the largest logit");
        Assert.True(Error(Other with { RopeBase = 10_000 }) > 2 * right);
        Assert.True(Error(Other with { RopeLayout = RopeLayout.Interleaved }) > 2 * right);
    }

    [Fact]
    public void Receipts_and_manifests_of_llama2c_models_keep_their_first_format()
    {
        // The receipt checked in with Gate 3 reads, and writes back as the same text.
        string text = Fixture("gate3-fixture.receipt.json");
        SealedReceipt r = ReceiptFile.Read(text);
        Assert.Equal(1, r.Chain.Header.Version);
        Assert.Equal(ModelSettings.Llama2C, r.Chain.Header.Settings);
        Assert.Equal([Tokenizer.Bos], r.Chain.Header.StopTokens);
        Assert.Equal(text, Written(r));

        ReceiptChain none = Recorder.Record(Gate3Check.Synthetic, [1, 5, 77, 300], 4, 0, 0, []);
        Assert.Equal(1, none.Header.Version);
        ModelManifest m = Gate4Check.Build(Gate4Check.Synthetic).Manifest;
        Assert.Equal(ManifestFormat.Format, ManifestFormat.Name(m));
        string json = ManifestFile.Write(ReceiptSigningKey.Generate().Seal(m));
        foreach (string field in new[] { "settings", "stop_tokens", "head_size" }) Assert.DoesNotContain($"\"{field}\"", json);
    }

    [Fact]
    public void The_second_receipt_format_has_this_header()
    {
        ReceiptChain chain = Gate3Check.SettingsGreedy(IsaPath.Scalar);
        SealedReceipt r = ReceiptSigningKey.Generate().Seal(chain);
        string json = Written(r);
        Assert.StartsWith("{\n  \"format\": \"dotproof-receipt/2\",\n  \"header\": {\n    \"arithmetic\": \"dotproof-int/2\",\n", json);
        Assert.Contains("""
                "settings": {
                  "rope_base": 100000,
                  "rope_layout": "half",
                  "norm_epsilon_q32": 4295,
                  "qk_norm": false
                },
                "temperature_q16": 0,
                "seed": "0",
                "stop_tokens": [
                  0,
                  2
                ],
                "max_new_tokens": 80,
            """.ReplaceLineEndings("\n"), json);
        Assert.Contains("\"stop_reason\": \"stop_token\"", json);
        Assert.Equal(StopReason.StopToken, chain.End.Reason);
        Assert.Equal(0, chain.Steps[^1].Token);

        // Every setting must be there; a missing one is an error, not a default.
        foreach (string line in new[] { "\"rope_base\": 100000,", "\"rope_layout\": \"half\",", "\"norm_epsilon_q32\": 4295," })
            Assert.Throws<InvalidDataException>(() => ReceiptFile.Read(json.Replace(line, "")));
        Assert.Throws<InvalidDataException>(() => ReceiptFile.Read(json.Replace(",\n      \"qk_norm\": false", "")));
        Assert.Throws<InvalidDataException>(() => ReceiptFile.Read(json.Replace("\"half\"", "\"quarter\"")));
    }

    [Fact]
    public void A_receipt_cannot_be_rewritten_in_the_other_format()
    {
        // A complete format 2 file for a run format 1 can say, with nothing else wrong with it.
        ReceiptHeader h = ReceiptFile.Read(Fixture("gate3-fixture.receipt.json")).Chain.Header;
        string json = Fixture("gate3-fixture.receipt.json")
            .Replace("dotproof-receipt/1", "dotproof-receipt/2")
            .Replace("\"stop_at_bos\": true", "\"stop_tokens\": [1], \"settings\": {\"rope_base\": 10000, \"rope_layout\": \"interleaved\", \"norm_epsilon_q32\": 42950, \"qk_norm\": false}");
        Assert.Contains("is written as dotproof-receipt/1", Assert.Throws<InvalidDataException>(() => ReceiptFile.Read(json)).Message);

        // The version is part of every record's hash.
        ReceiptHeader second = h with { StopTokens = [2] };
        Assert.Equal(2, second.Version);
        Assert.NotEqual(h.Hash(), second.Hash());
        var step = new ReceiptStep(0, 3, 300, new byte[32], 5);
        Assert.NotEqual(step.Hash(new byte[32], 1), step.Hash(new byte[32], 2));
        var end = new ReceiptEnd(1, StopReason.TokenLimit);
        Assert.NotEqual(end.Hash(new byte[32], 1), end.Hash(new byte[32], 2));
    }

    [Fact]
    public void A_receipt_does_not_verify_with_the_same_weights_under_other_settings()
    {
        var key = ReceiptSigningKey.Generate();
        ReceiptModel good = Gate3Check.SyntheticSettings;
        SealedReceipt r = key.Seal(Gate3Check.SettingsGreedy(IsaPath.Scalar));
        foreach (ModelSettings s in new[] { ModelSettings.Llama2C, Other with { RopeBase = 10_000 }, Other with { RopeLayout = RopeLayout.Interleaved }, Other with { NormEpsilonQ32 = 42950 } })
        {
            var model = new ReceiptModel(QuantizedModel.FromCheckpoint(SyntheticSettingsCheck.Checkpoint, s), good.ModelSha256, good.TokenizerSha256);
            foreach (ReplayMode mode in new[] { ReplayMode.Full, ReplayMode.Steps })
            {
                VerifyResult v = Verifier.Verify(r, new VerifyOptions([key.PublicKey], model, mode, [0]));
                Assert.False(v.Passed);
                Assert.Equal("model settings", v.FirstFailure!.Name);
            }
        }
        Assert.True(Verifier.Verify(r, new VerifyOptions([key.PublicKey], good)).Passed);
    }

    [Fact]
    public void Stop_tokens_end_a_run_and_are_recorded_in_one_form()
    {
        // A llama2.c model that stops at something other than BOS needs the second format, but keeps its arithmetic.
        ReceiptChain free = Recorder.Record(Gate3Check.Synthetic, SyntheticCheck.Prompt, 12, 0, 0, []);
        int stop = free.Steps[5].Token;
        int first = free.Steps.TakeWhile(s => s.Token != stop).Count();
        ReceiptChain a = Recorder.Record(Gate3Check.Synthetic, SyntheticCheck.Prompt, 12, 0, 0, [511, stop, stop, 2]);
        ReceiptChain b = Recorder.Record(Gate3Check.Synthetic, SyntheticCheck.Prompt, 12, 0, 0, [2, stop, 511]);
        Assert.Equal(a.HeadHash(), b.HeadHash());
        Assert.Equal((2, ModelSettings.Int1), (a.Header.Version, a.Header.Arithmetic));
        Assert.Equal((first + 1, StopReason.StopToken), (a.Steps.Count, a.End.Reason));
        var key = ReceiptSigningKey.Generate();
        Assert.True(Verifier.Verify(ReceiptFile.Read(ReceiptFile.Write(key.Seal(a))), new VerifyOptions([key.PublicKey], Gate3Check.Synthetic)).Passed);

        Assert.Throws<ArgumentException>(() => Recorder.Record(Gate3Check.Synthetic, SyntheticCheck.Prompt, 4, 0, 0, [SyntheticModel.Vocab]));
        Assert.Throws<ArgumentException>(() => Recorder.Record(Gate3Check.Synthetic, SyntheticCheck.Prompt, 4, 0, 0, [-1]));
        // Token 1 is BOS only in llama2.c models, so other models can't fall back on it.
        Assert.Throws<ArgumentException>(() => Recorder.Record(Gate3Check.SyntheticSettings, SyntheticCheck.Prompt, 4));
        Assert.Throws<ArgumentException>(() => ModelManifest.Build(SyntheticSettingsCheck.Model, new byte[32], new byte[32], new MemoryTileStore()));
    }

    [Fact]
    public void Settings_that_cannot_run_are_refused()
    {
        foreach (ModelSettings bad in new[]
        {
            Other with { RopeBase = 1 }, Other with { RopeLayout = (RopeLayout)7 }, Other with { NormEpsilonQ32 = -1 },
            Other with { NormEpsilonQ32 = 1L << 32 }, Other with { QkNorm = true }, Other with { ActivationBits = 12 },
        })
        {
            Assert.NotNull(bad.Problem());
            Assert.NotNull((SyntheticCheck.Model.Config with { Settings = bad }).Problem());
            Assert.Throws<ArgumentException>(() => QuantizedModel.FromCheckpoint(SyntheticCheck.Checkpoint, bad));
        }
        Assert.Null(Other.Problem());
    }

    [Fact]
    public void The_second_manifest_format_lists_the_settings_and_stop_tokens()
    {
        ModelManifest m = Gate4Check.Build(Gate4Check.SyntheticSettings).Manifest;
        string json = ManifestFile.Write(ReceiptSigningKey.Generate().Seal(m));
        using JsonDocument doc = JsonDocument.Parse(json);
        JsonElement root = doc.RootElement;
        Assert.Equal("dotproof-manifest/2", root.GetProperty("format").GetString());
        Assert.Equal("dotproof-int/2", root.GetProperty("arithmetic").GetString());
        Assert.Equal(8, root.GetProperty("config").GetProperty("head_size").GetInt32());
        Assert.Equal(100_000, root.GetProperty("settings").GetProperty("rope_base").GetInt32());
        Assert.Equal([0, 2], root.GetProperty("stop_tokens").EnumerateArray().Select(e => e.GetInt32()));
        ModelManifest read = ManifestFile.Read(json).Manifest;
        Assert.Equal(Other, read.Config.Settings);
        Assert.Equal(ManifestFormat.Hash(m), ManifestFormat.Hash(read));
        // Other stop tokens alone are enough to need this format.
        Assert.Equal(ManifestFormat.Format2, ManifestFormat.Name(Gate4Check.Build(Gate4Check.Synthetic).Manifest with { StopTokens = [2] }));
    }
}
