using System.Numerics;
using System.Text;
using DotProof.Model;
using DotProof.Model.Conformance;
using DotProof.Receipts;
using DotProof.Receipts.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>
/// 16-bit activations ("dotproof-int/3"): the arithmetic is exactly what <see cref="Linear"/> says at every size it accepts,
/// gives the same bits on every path, follows the float model more closely than 8 bits, and can't be passed off as
/// either 8-bit arithmetic.
/// </summary>
public class SplitActivationTests
{
    private const long Largest = 1L << 31; // of |x| over int32

    private static readonly IsaPath[] Supported = [.. Int8MatMul.SupportedPaths()];

    // floor(value / 2^shift + 1/2).
    private static BigInteger Rounded(BigInteger value, int shift) => shift == 0 ? value : (value + (BigInteger.One << (shift - 1))) >> shift;

    private static int Clamped(BigInteger v) => (int)BigInteger.Min(BigInteger.Max(v, int.MinValue), int.MaxValue);

    // The definition: the smallest step 2^s that keeps every rounded magnitude within 127 · 256 + 127.
    private static int Shift(int[] x)
    {
        BigInteger amax = x.Select(v => BigInteger.Abs(v)).Max();
        return Enumerable.Range(0, 32).First(s => Rounded(amax, s) <= 32639);
    }

    // W · x worked out from the definition, with no int8 multiply and no split.
    private static int[] Exact(QuantMatrix w, int[] x)
    {
        int s = Shift(x);
        BigInteger[] rounded = [.. x.Select(v => Rounded(v, s))];
        return [.. Enumerable.Range(0, w.Rows).Select(j =>
        {
            BigInteger acc = 0;
            for (int k = 0; k < w.Cols; k++) acc += w.Values[j * w.Cols + k] * rounded[k];
            return Clamped(Rounded((acc * w.Scales[j]) << s, 48));
        })];
    }

    private static int[] Row(Random rng, int n, int bits)
    {
        var x = new int[n];
        for (int i = 0; i < n; i++) x[i] = (int)(rng.NextInt64(-Largest, Largest) >> (32 - bits));
        return x;
    }

    [Fact]
    public void A_row_splits_into_two_halves_that_make_its_rounded_values()
    {
        var rng = new Random(11);
        var rows = new List<int[]> { new int[5], new[] { int.MinValue, int.MaxValue, 0, 1, -1 } };
        for (int bits = 1; bits <= 32; bits++) rows.Add(Row(rng, 97, bits));
        // Either side of where each step takes over, at both signs, with every low half among the values.
        for (int s = 0; s <= 17; s++)
            foreach (long edge in new[] { 32639L << s, (32639L << s) + (1L << s >> 1), 32640L << s })
                for (int d = -1; d <= 1; d++)
                    if (edge + d <= int.MaxValue)
                        rows.Add([(int)(edge + d), -(int)(edge + d), .. Enumerable.Range(-128, 257).Select(i => (int)Math.Clamp((long)i << s, -edge + 1, edge - 1))]);
        foreach (int[] x in rows)
        {
            var high = new sbyte[x.Length];
            var low = new sbyte[x.Length];
            int s = Linear.SplitRow(x, high, low);
            Assert.Equal(Shift(x), s);
            Assert.InRange(s, 0, 17);
            for (int i = 0; i < x.Length; i++)
            {
                Assert.Equal((int)Rounded(x[i], s), 256 * high[i] + low[i]);
                Assert.InRange((int)high[i], -127, 127);
            }
            // Small rows aren't rounded; in any other the largest value keeps 16,320 steps or more.
            if (s > 0) Assert.True(x.Zip(high.Zip(low), (_, h) => Math.Abs(256 * h.First + h.Second)).Max() >= 16320);
        }
        Assert.Throws<ArgumentException>(() => Linear.SplitRow(new int[3], new sbyte[3], new sbyte[2]));
    }

    [Fact]
    public void The_shift_rescale_matches_the_exact_quotient()
    {
        void Check(long acc, long scale, int shift) => Assert.Equal(Clamped(Rounded((BigInteger)acc * scale, shift)), Linear.RescaleShift(acc, scale, shift));
        long[] accs = [0, 1, -1, 1L << 39, -(1L << 39), 257L << 31, -(257L << 31), 1L << 62, -(1L << 62)];
        long[] scales = [0, 1, 1L << 30, 1L << 31, 1L << 47, 1L << 48, 1L << 62, long.MaxValue, long.MinValue];
        int[] shifts = [1, 31, 32, 47, 48, 63];
        foreach (long a in accs) foreach (long c in scales) foreach (int s in shifts) Check(a, c, s);

        var rng = new Random(12);
        for (int i = 0; i < 200_000; i++) Check(rng.NextInt64(-(1L << 62), (1L << 62) + 1) >> rng.Next(63), rng.NextInt64() >> rng.Next(63), rng.Next(31, 49));

        // Next to a tie, the clamp at ±2^31 and where the quotient stops fitting in an int64.
        foreach (int s in new[] { 31, 40, 48 })
            foreach (BigInteger edge in new[] { BigInteger.One << (s - 1), 3 * (BigInteger.One << (s - 1)), BigInteger.One << (s + 31), BigInteger.One << (s + 63) })
                foreach (int c in new[] { 1, 20, 30, 55, 62 })
                    for (int d = -2; d <= 2; d++)
                        foreach (int sign in new[] { 1, -1 })
                            if ((edge >> c) + d <= BigInteger.One << 62) Check((long)(sign * ((edge >> c) + d)), 1L << c, s);
    }

    [Fact]
    public void Every_path_gives_the_exact_product_whatever_the_batch_and_threads()
    {
        var rng = new Random(13);
        foreach ((int n, int k, int rows) in new[] { (1, 1, 1), (3, 7, 2), (5, 64, 3), (9, 131, 1), (130, 96, 5), (300, 577, 9) })
        {
            var values = new sbyte[n * k];
            rng.NextBytes(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan())); // −128 included
            long[] scales = [.. Enumerable.Range(0, n).Select(_ => rng.NextInt64(1L << 48) >> rng.Next(30))];
            var w = new QuantMatrix(n, k, values, scales);
            int[][] x = [.. Enumerable.Range(0, rows).Select(r => Row(rng, k, 8 + (r * 7) % 25))];
            int[] expected = [.. x.SelectMany(r => Exact(w, r))], all = [.. x.SelectMany(r => r)];
            foreach (IsaPath p in Supported)
            {
                foreach (int threads in new[] { 1, 4 })
                {
                    var y = new int[rows * n];
                    Linear.ApplySplit(p, w, all, y, rows, threads, new Scratch());
                    Assert.Equal(expected, y);
                }
                // A row alone gives what it gives in a batch, with a scratch another size used before.
                var one = new int[n];
                var scratch = new Scratch();
                for (int r = rows - 1; r >= 0; r--)
                {
                    Linear.ApplySplit(p, w, x[r], one, 1, 1, scratch);
                    Assert.Equal(expected[(r * n)..((r + 1) * n)], one);
                }
            }
        }
    }

    [Fact]
    public void Sums_stay_exact_at_the_widest_input_and_the_largest_values()
    {
        const int k = Int8MatMul.MaxK;
        var values = new sbyte[4 * k];
        values.AsSpan(0, k).Fill(-128);
        values.AsSpan(k, k).Fill(127);
        for (int i = 0; i < k; i++) values[2 * k + i] = (sbyte)(i % 2 == 0 ? 127 : -128);
        values.AsSpan(3 * k, k).Fill(1);
        // The first scale can't clamp, so any wrapped sum would show; the others go to the ends of the range.
        foreach (long scale in new[] { 1L << 20, ExactQuant.MaxScale, long.MaxValue })
        {
            var w = new QuantMatrix(4, k, values, [scale, scale, scale, scale]);
            // ±32639 makes both halves ±127, and 32384 = 256 · 127 − 128 makes the low half −128.
            foreach (int v in new[] { int.MinValue, int.MaxValue, 32639, -32639, 32384 })
            {
                var x = new int[k];
                Array.Fill(x, v);
                int[] expected = Exact(w, x);
                foreach (IsaPath p in Supported)
                {
                    var y = new int[4];
                    Linear.ApplySplit(p, w, x, y, 1, 1, new Scratch());
                    Assert.Equal(expected, y);
                }
            }
        }
    }

    [Fact]
    public void The_model_has_pinned_results_on_every_path()
    {
        Assert.Equal(SyntheticSplitCheck.QuantizedSha256, SyntheticSplitCheck.Model.Sha256());
        foreach (IsaPath p in Supported)
        {
            Assert.Equal(SyntheticSplitCheck.GreedyLogitsSha256, SyntheticSplitCheck.Greedy(p).LogitsSha256);
            Assert.Equal(SyntheticSplitCheck.GreedyLogitsSha256, SyntheticSplitCheck.Greedy(p, maxThreads: 4).LogitsSha256);
            Assert.Equal(SyntheticSplitCheck.GreedyLogitsSha256, SyntheticSplitCheck.Greedy(p, batchedPrefill: false).LogitsSha256);
        }
    }

    [Fact]
    public void It_follows_the_rounded_weights_far_more_closely_than_8_bits()
    {
        // Against the same int8 weights in floating point, what is left is the activations' rounding and the fixed-point steps.
        double Error(int bits)
        {
            QuantizedModel model = SyntheticSettingsCheck.Model.WithActivationBits(bits);
            FloatReference f = FloatReference.FromQuantized(model);
            var t = new Transformer(model);
            var logits = new int[SyntheticModel.Vocab];
            double sum = 0;
            for (int p = 0; p < SyntheticCheck.Prompt.Length; p++)
            {
                double[] exact = f.Forward(SyntheticCheck.Prompt[p], p);
                t.Forward(SyntheticCheck.Prompt.AsSpan(p, 1), p, logits);
                for (int i = 0; i < exact.Length; i++) sum += Math.Abs(logits[i] / 65536.0 - exact[i]);
            }
            return sum;
        }
        double coarse = Error(8), fine = Error(16);
        Assert.True(fine < coarse / 20, $"summed error {fine} with 16 bits, {coarse} with 8");
    }

    [Fact]
    public void The_activation_bits_are_part_of_the_arithmetics_name_and_the_model_hash()
    {
        foreach (QuantizedModel model in new[] { SyntheticCheck.Model, SyntheticSettingsCheck.Model })
        {
            QuantizedModel split = model.WithActivationBits(16);
            Assert.Equal(ModelSettings.Int3, split.Config.Settings.Arithmetic);
            Assert.NotEqual(model.Sha256(), split.Sha256());
            Assert.Same(model.Layers[0].Wq, split.Layers[0].Wq); // the same weights, not a copy
            Assert.Equal(model.Sha256(), split.WithActivationBits(8).Sha256());
            Assert.Equal(model.Config, split.WithActivationBits(8).Config);
            Assert.Throws<ArgumentException>(() => model.WithActivationBits(12));
        }
        // llama2.c's settings with 16 bits are hashed like any others, so each of these is a model of its own.
        ModelSettings llama = ModelSettings.Llama2C with { ActivationBits = 16 };
        ModelSettings[] all = [llama, llama with { RopeBase = 100_000 }, llama with { RopeLayout = RopeLayout.Half }, llama with { NormEpsilonQ32 = 1 }];
        Assert.Equal(all.Length, all.Select(s => QuantizedModel.FromCheckpoint(SyntheticCheck.Checkpoint, s).Sha256()).Distinct().Count());
        foreach (string name in new[] { ModelSettings.Int1, ModelSettings.Int2, "dotproof-int/4", "" }) Assert.Equal(8, ModelSettings.ActivationBitsOf(name));
        Assert.Equal(16, ModelSettings.ActivationBitsOf(ModelSettings.Int3));
    }

    [Fact]
    public void Receipts_name_the_rounding_and_neither_kind_passes_as_the_other()
    {
        var key = ReceiptSigningKey.Generate();
        foreach (ReceiptModel coarse in Gate3Check.BuiltIn)
        {
            ReceiptModel fine = coarse.WithActivationBits(16);
            Assert.Same(fine, coarse.WithActivationBits(16));
            Assert.Throws<ArgumentException>(() => coarse.WithActivationBits(12));
            foreach ((ReceiptModel own, ReceiptModel other) in new[] { (coarse, fine), (fine, coarse) })
            {
                ReceiptChain chain = Recorder.Record(own, SyntheticCheck.Prompt, 12, 0, 0, []);
                string json = ReceiptFile.Write(key.Seal(chain));
                SealedReceipt read = ReceiptFile.Read(json);
                Assert.Equal(own.Model.Config.Settings, read.Chain.Header.Settings);
                Assert.Equal(chain.HeadHash(), read.Chain.HeadHash());
                Assert.True(Verifier.Verify(read, new VerifyOptions([key.PublicKey], own)).Passed);
                VerifyResult v = Verifier.Verify(read, new VerifyOptions([key.PublicKey], other));
                Assert.Equal("model settings", v.FirstFailure!.Name);
            }
        }
        // A llama2.c model still stops at BOS by itself.
        Assert.Equal([Tokenizer.Bos], Recorder.Record(Gate3Check.Synthetic.WithActivationBits(16), SyntheticCheck.Prompt, 3).Header.StopTokens);
        // The formats are the ones there were. The name alone changes, and it is hashed.
        string text = ReceiptFile.Write(key.Seal(Recorder.Record(Gate3Check.SyntheticSplit, SyntheticCheck.Prompt, 3, 0, 0, []))).ReplaceLineEndings("\n");
        Assert.StartsWith("{\n  \"format\": \"dotproof-receipt/2\",\n  \"header\": {\n    \"arithmetic\": \"dotproof-int/3\",\n", text);
        Assert.DoesNotContain("activation", text);
        Assert.Contains("header's stored hash", Assert.Throws<InvalidDataException>(() => ReceiptFile.Read(text.Replace("dotproof-int/3", "dotproof-int/2"))).Message);
    }

    [Fact]
    public void A_verifier_that_does_not_know_the_arithmetic_refuses_it()
    {
        var key = ReceiptSigningKey.Generate();
        ReceiptChain chain = Recorder.Record(Gate3Check.SyntheticSplit, SyntheticCheck.Prompt, 3, 0, 0, []);
        SealedReceipt later = ReceiptFile.Read(ReceiptFile.Write(key.Seal(chain with { Header = chain.Header with { Arithmetic = "dotproof-int/4" } })));
        VerifyResult v = Verifier.Verify(later, new VerifyOptions([key.PublicKey], Replay: ReplayMode.None));
        Assert.Equal("chain structure", v.FirstFailure!.Name);
        Assert.Contains("made with arithmetic dotproof-int/4", v.FirstFailure.Detail);
    }

    [Fact]
    public void A_manifest_fixes_the_rounding_and_shares_the_tiles()
    {
        (ModelManifest coarse, _) = Gate4Check.Build(Gate4Check.SyntheticSettings);
        (ModelManifest fine, MemoryTileStore store) = Gate4Check.Build(Gate4Check.SyntheticSplit);
        Assert.Equal((ModelSettings.Int3, ManifestFormat.Format2), (fine.Arithmetic, ManifestFormat.Name(fine)));
        Assert.Equal(coarse.Tensors.SelectMany(t => t.Tiles).Select(Convert.ToHexStringLower), fine.Tensors.SelectMany(t => t.Tiles).Select(Convert.ToHexStringLower));
        Assert.NotEqual(ManifestFormat.Hash(coarse), ManifestFormat.Hash(fine));
        ModelManifest read = ManifestFile.Read(ManifestFile.Write(ReceiptSigningKey.Generate().Seal(fine))).Manifest;
        Assert.Equal(fine.Config, read.Config);
        var tiled = new ReceiptModel(new TiledWeights(fine, store, 0), new byte[32], new byte[32]);
        Assert.Same(tiled, tiled.WithActivationBits(16));
        Assert.Throws<ArgumentException>(() => tiled.WithActivationBits(8));
    }

    [Fact]
    public void Hugging_face_models_get_16_bits_unless_told_otherwise()
    {
        byte[] json = Encoding.UTF8.GetBytes(SyntheticSafetensors.Config);
        ModelConfig c = HuggingFaceLlama.ParseConfig(json).Config;
        Assert.Equal((16, ModelSettings.Int3), (c.Settings.ActivationBits, c.Settings.Arithmetic));
        Assert.Equal(SyntheticSettingsCheck.Settings, HuggingFaceLlama.ParseConfig(json, activationBits: 8).Config.Settings);
        Assert.Throws<ArgumentOutOfRangeException>(() => HuggingFaceLlama.ParseConfig(json, activationBits: 4));
        using var file = new SafetensorsFile(new MemoryStream(SyntheticSafetensors.ModelFile("F32")));
        Assert.Equal(SyntheticSplitCheck.QuantizedSha256, QuantizedModel.FromSafetensors(file, c).Sha256());
        // A llama2.c checkpoint says nothing about it, and keeps the arithmetic it always had.
        Assert.Equal(ModelSettings.Int1, SyntheticCheck.Model.Config.Settings.Arithmetic);
    }
}
