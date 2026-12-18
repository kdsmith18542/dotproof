using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;
using DotProof.Model;
using DotProof.Model.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>
/// Gate 2: one small model end to end. A synthetic model checks the pipeline on every machine with no download;
/// the real model (stories260K) is checked against the golden file when DOTPROOF_MODEL_DIR points at it.
/// CI sets DOTPROOF_REQUIRE_MODEL so the real-model test fails instead of skipping there.
/// </summary>
public class Gate2Tests
{
    private static (Llama2Checkpoint Ck, QuantizedModel Model, Tokenizer Tok) Synthetic =>
        (SyntheticCheck.Checkpoint, SyntheticCheck.Model, SyntheticCheck.Tokenizer);

    private static readonly int[] Prompt = SyntheticCheck.Prompt;

    public static TheoryData<IsaPath> Paths()
    {
        var data = new TheoryData<IsaPath>();
        foreach (IsaPath p in Enum.GetValues<IsaPath>()) data.Add(p);
        return data;
    }

    [Fact]
    public void Synthetic_quantized_weights_match_pinned_hash() =>
        Assert.Equal(SyntheticCheck.QuantizedSha256, Synthetic.Model.Sha256());

    [Fact]
    public void Synthetic_scalar_run_matches_pinned_hash()
    {
        GenerationResult greedy = SyntheticCheck.Greedy(IsaPath.Scalar);
        GenerationResult sampled = SyntheticCheck.Sampled(IsaPath.Scalar);
        Assert.NotEqual(greedy.Tokens, sampled.Tokens);
        Assert.Equal(SyntheticCheck.GreedyLogitsSha256, greedy.LogitsSha256);
        Assert.Equal(SyntheticCheck.SampledLogitsSha256, sampled.LogitsSha256);
    }

    [Theory]
    [MemberData(nameof(Paths))]
    public void Every_path_gives_the_same_tokens_and_logits(IsaPath path)
    {
        Assert.SkipUnless(Int8MatMul.IsSupported(path), $"{path} is not supported on this machine.");
        GenerationResult r = SyntheticCheck.Greedy(path);
        Assert.Equal(SyntheticCheck.GreedyLogitsSha256, r.LogitsSha256);
        Assert.Equal(SyntheticCheck.Greedy(IsaPath.Scalar).Tokens, r.Tokens);
        Assert.Equal(SyntheticCheck.SampledLogitsSha256, SyntheticCheck.Sampled(path).LogitsSha256);
        // Threads and a one-token-at-a-time prompt must not change a bit either.
        Assert.Equal(SyntheticCheck.GreedyLogitsSha256, SyntheticCheck.Greedy(path, maxThreads: 4).LogitsSha256);
        Assert.Equal(SyntheticCheck.GreedyLogitsSha256, SyntheticCheck.Greedy(path, batchedPrefill: false).LogitsSha256);
    }

    [Fact]
    public void A_long_batch_runs_the_matrix_multiply_on_threads_and_matches_one_token_at_a_time()
    {
        // 96 rows × 172 × 64 is above the multiply's 2^21 threading threshold for the feed-forward layers.
        var (_, model, _) = Synthetic;
        int[] prompt = [.. Enumerable.Range(0, SyntheticModel.SeqLen).Select(i => (i * 37 + 1) % SyntheticModel.Vocab)];
        var batched = new int[SyntheticModel.Vocab];
        var single = new int[SyntheticModel.Vocab];
        new Transformer(model, IsaPath.Scalar, maxThreads: 4).Forward(prompt, 0, batched);
        var t = new Transformer(model, IsaPath.Scalar);
        for (int p = 0; p < prompt.Length; p++) t.Forward(prompt.AsSpan(p, 1), p, single);
        Assert.Equal(single, batched);
    }

    [Fact]
    public void Integer_model_stays_close_to_the_float_model()
    {
        var (ck, model, _) = Synthetic;
        var f = new FloatReference(ck);
        var t = new Transformer(model);
        var logits = new int[SyntheticModel.Vocab];
        double maxErr = 0, sumErr = 0, maxLogit = 0;
        int agree = 0;
        for (int p = 0; p < Prompt.Length; p++)
        {
            double[] fl = f.Forward(Prompt[p], p);
            t.Forward(Prompt.AsSpan(p, 1), p, logits);
            for (int i = 0; i < fl.Length; i++)
            {
                double e = Math.Abs(logits[i] / 65536.0 - fl[i]);
                (maxErr, sumErr, maxLogit) = (Math.Max(maxErr, e), sumErr + e, Math.Max(maxLogit, Math.Abs(fl[i])));
            }
            if (Sampler.ArgMax(logits) == Array.IndexOf(fl, fl.Max())) agree++;
        }
        double meanErr = sumErr / (Prompt.Length * SyntheticModel.Vocab);
        // int8 weights and activations: errors of a few percent of the logit range are expected on random weights.
        Assert.True(meanErr < 0.02 * maxLogit, $"mean error {meanErr} for logits up to {maxLogit}");
        Assert.True(maxErr < 0.08 * maxLogit, $"max error {maxErr} for logits up to {maxLogit}");
        Assert.True(agree >= Prompt.Length - 1, $"greedy token agreed on {agree} of {Prompt.Length} positions");
    }

    [Fact]
    public void Unshared_classifier_is_read_and_used()
    {
        var ck = Llama2Checkpoint.Parse(SyntheticModel.ModelFile(seed: 5, sharedClassifier: false));
        Assert.False(ck.Config.SharedClassifier);
        Assert.NotEqual(ck.TokenEmbedding, ck.Classifier);
        var model = QuantizedModel.FromCheckpoint(ck);
        GenerationResult a = Generator.Run(new Transformer(model), Prompt, 10, new Sampler(), false);
        GenerationResult b = Generator.Run(new Transformer(model, IsaPath.Scalar), Prompt, 10, new Sampler(), false, batchedPrefill: false);
        Assert.Equal(a.Tokens, b.Tokens);
        Assert.Equal(a.LogitsSha256, b.LogitsSha256);
    }

    [Fact]
    public void Checkpoint_with_wrong_length_or_versioned_header_is_rejected()
    {
        byte[] good = SyntheticModel.ModelFile(seed: 1);
        Assert.Throws<InvalidDataException>(() => Llama2Checkpoint.Parse(good.AsSpan(0, good.Length - 4)));
        byte[] versioned = (byte[])good.Clone();
        BitConverter.TryWriteBytes(versioned.AsSpan(0, 4), 0x616b3432);
        Assert.Throws<InvalidDataException>(() => Llama2Checkpoint.Parse(versioned));
    }

    [Fact]
    public void Weight_quantization_is_exact_round_half_away_from_zero()
    {
        var rng = new Random(7);
        var bits = new uint[257];
        var q = new sbyte[bits.Length];
        for (int trial = 0; trial < 300; trial++)
        {
            int exp = rng.Next(-40, 10);
            for (int i = 0; i < bits.Length; i++)
                bits[i] = BitConverter.SingleToUInt32Bits((float)((rng.NextDouble() * 2 - 1) * Math.Pow(2, exp + rng.Next(-30, 1))));
            if (trial % 3 == 0) bits[rng.Next(bits.Length)] = BitConverter.SingleToUInt32Bits(-(float)Math.Pow(2, exp)); // exact ties at the max
            long scale = ExactQuant.QuantizeRow(bits, q);

            (BigInteger Num, BigInteger Den)[] v = [.. bits.Select(Exact)];
            (BigInteger mn, BigInteger md) = (BigInteger.Zero, BigInteger.One);
            foreach ((BigInteger n, BigInteger d) in v)
                if (BigInteger.Abs(n) * md > mn * d) (mn, md) = (BigInteger.Abs(n), d);
            for (int i = 0; i < bits.Length; i++)
            {
                // q = round(127 · |v| / max), half away from zero
                BigInteger num = 127 * BigInteger.Abs(v[i].Num) * md, den = mn * v[i].Den;
                BigInteger mag = (2 * num + den) / (2 * den);
                Assert.Equal((int)(v[i].Num.Sign < 0 ? -mag : mag), q[i]);
            }
            // scale = round(max / 127 · 2^48)
            BigInteger sNum = mn << ExactQuant.ScaleBits, sDen = 127 * md;
            Assert.Equal((long)((2 * sNum + sDen) / (2 * sDen)), scale);
        }
    }

    private static (BigInteger Num, BigInteger Den) Exact(uint bits)
    {
        int e = (int)((bits >> 23) & 0xFF);
        BigInteger m = e == 0 ? bits & 0x7F_FFFF : (bits & 0x7F_FFFF) | 0x80_0000;
        int shift = (e == 0 ? 1 : e) - 150;
        if ((bits >> 31) != 0) m = -m;
        return shift >= 0 ? (m << shift, 1) : (m, BigInteger.One << -shift);
    }

    [Fact]
    public void Tokenizer_encodes_with_merges_and_byte_fallback_and_decodes_back()
    {
        Tokenizer tok = Synthetic.Tok;
        int space = 259 + 0; // ' ' is the first printable character
        Assert.Equal([Tokenizer.Bos], tok.Encode(""));
        int[] once = tok.Encode("Once upon a time");
        // the dummy space prefix, then "Once", " up", "on", " a", " time" after the merges
        Assert.Equal([" ", "Once", " up", "on", " a", " time"], once[1..].Select(t => tok.Decode(0, [t])).ToArray());
        Assert.Equal("Once upon a time", tok.Decode(Tokenizer.Bos, once[1..]));
        int[] u = tok.Encode("é✓");
        Assert.Equal([Tokenizer.Bos, space, 0xC3 + 3, 0xA9 + 3, 0xE2 + 3, 0x9C + 3, 0x93 + 3], u);
        Assert.Equal("é✓", tok.Decode(Tokenizer.Bos, u[1..]));
    }

    [Fact]
    public void Sampler_is_seeded_and_greedy_takes_the_lowest_index_on_ties()
    {
        Assert.Equal(1, Sampler.ArgMax([3, 9, 9, 1]));
        int[] logits = [.. Enumerable.Range(0, 64).Select(i => (i % 7) * FixedPoint.One / 2)];
        int[] Draw(ulong seed) { var s = new Sampler(FixedPoint.One, seed); return [.. Enumerable.Range(0, 200).Select(_ => s.Next(logits))]; }
        Assert.Equal(Draw(42), Draw(42));
        Assert.NotEqual(Draw(42), Draw(43));
        Assert.Throws<ArgumentException>(() => new Sampler(FixedPoint.One, 0));
        // Hot tokens (i % 7 == 6) are e^3 ≈ 20 times as likely as cold ones; most draws land on the top two levels.
        int[] d = Draw(1234);
        Assert.True(d.Count(t => t % 7 >= 5) > 100, string.Join(',', d));
    }

    // The real model, when present.
    [Fact]
    public void Stories260K_matches_golden_file()
    {
        string? dir = Environment.GetEnvironmentVariable("DOTPROOF_MODEL_DIR");
        bool required = Environment.GetEnvironmentVariable("DOTPROOF_REQUIRE_MODEL") == "1";
        if (dir is null || !File.Exists(Path.Combine(dir, Gate2.ModelFile)))
        {
            Assert.False(required, "DOTPROOF_REQUIRE_MODEL is set but the model is not in DOTPROOF_MODEL_DIR.");
            Assert.Skip("Set DOTPROOF_MODEL_DIR to a folder with stories260K.bin and tok512.bin (the Gate 2 runner's --fetch downloads them).");
        }
        Gate2.Loaded loaded = Gate2.Load(dir);
        using JsonDocument golden = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "gate2-golden.json")));
        Assert.Equal(golden.RootElement.GetProperty("quantized_sha256").GetString(), loaded.Model.Sha256());
        JsonElement cases = golden.RootElement.GetProperty("cases");
        foreach (Gate2Case c in Gate2.Cases)
        {
            JsonElement g = cases.GetProperty(c.Name);
            foreach (IsaPath p in Int8MatMul.SupportedPaths())
            {
                Gate2Outcome o = Gate2.Run(c, loaded.Model, loaded.Tokenizer, p);
                Assert.Equal(g.GetProperty("tokens").GetString(), string.Join(' ', o.Tokens));
                Assert.Equal(g.GetProperty("logits_sha256").GetString(), o.LogitsSha256);
                Assert.Equal(g.GetProperty("text").GetString(), o.Text);
            }
        }
    }
}
