using System.Numerics;
using DotProof.Kernels.Conformance;
using DotProof.Model;
using DotProof.Model.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>
/// Attention's vector paths and threads, and the 64-bit rescale after each matrix multiply, change speed and never a
/// bit. The golden hashes of Gates 2 to 4 check the same on whole runs; these tests cover the values those runs don't reach.
/// </summary>
public class AttentionTests
{
    public static TheoryData<IsaPath> Paths()
    {
        var data = new TheoryData<IsaPath>();
        foreach (IsaPath p in Enum.GetValues<IsaPath>()) data.Add(p);
        return data;
    }

    [Theory]
    [MemberData(nameof(Paths))]
    public void Every_path_matches_scalar_at_every_size_and_extreme(IsaPath path)
    {
        Assert.SkipUnless(Int8MatMul.IsSupported(path), $"{path} is not supported on this machine.");
        Assert.Empty(AttentionSweep.Failures(path));
    }

    [Fact]
    public void Scalar_matches_the_definition_in_exact_arithmetic()
    {
        var rng = new Random(3);
        for (int trial = 0; trial < 400; trial++)
        {
            int width = 1 + rng.Next(70), count = 1 + rng.Next(6);
            int limit = trial % 2 == 0 ? 1 << 20 : int.MaxValue;
            int[] Values(int n) => [.. Enumerable.Range(0, n).Select(_ => rng.Next(-limit, limit))];
            int[] q = Values(width), rows = Values(width * count), scores = new int[count], probs = new int[count], output = new int[width];
            long scale = Attention.InverseSqrtQ32(width);
            Assert.True((BigInteger)scale * scale * width <= BigInteger.One << 64 && (BigInteger)(scale + 1) * (scale + 1) * width > BigInteger.One << 64);

            Attention.Scores(IsaPath.Scalar, q, rows, scale, scores);
            for (int t = 0; t < count; t++)
            {
                BigInteger dot = 0;
                for (int i = 0; i < width; i++) dot += (BigInteger)q[i] * rows[t * width + i];
                Assert.Equal(Rounded(dot * scale, BigInteger.One << 48), scores[t]);
            }

            Softmax.Apply([.. scores.Select(s => s >> 12)], probs);
            Attention.WeightedSum(IsaPath.Scalar, probs, rows, output);
            for (int i = 0; i < width; i++)
            {
                BigInteger sum = 0;
                for (int t = 0; t < count; t++) sum += (BigInteger)probs[t] * rows[t * width + i];
                Assert.Equal(Rounded(sum, BigInteger.One << 30), output[i]);
            }
        }
    }

    [Fact]
    public void Inputs_outside_the_exact_range_are_refused()
    {
        Assert.Throws<ArgumentException>(() => Attention.WeightedSum(IsaPath.Scalar, [int.MaxValue, int.MaxValue, 2], new int[3], new int[1]));
        Assert.Throws<ArgumentException>(() => Attention.WeightedSum(IsaPath.Scalar, [5, -1], new int[2], new int[1]));
        Assert.Throws<ArgumentException>(() => Attention.WeightedSum(IsaPath.Scalar, [1, 1], new int[3], new int[2]));
        Assert.Throws<ArgumentException>(() => Attention.Scores(IsaPath.Scalar, new int[2], new int[3], 1, new int[2]));
        Assert.Throws<ArgumentOutOfRangeException>(() => Attention.Scores(IsaPath.Scalar, new int[2], new int[2], (1L << 32) + 1, new int[1]));
    }

    [Fact]
    public void Rescale_matches_the_exact_quotient()
    {
        BigInteger divisor = (BigInteger)127 << 48;
        void Check(long product, long scale) => Assert.Equal(Rounded((BigInteger)product * scale, divisor), Linear.Rescale(product, scale));

        long[] products = [0, 1, -1, 127, -127, 1L << 31, -(1L << 31), 1L << 62, -(1L << 62), (1L << 62) - 1];
        long[] scales = [0, 1, 63, 64, 127, 1L << 40, (1L << 47) - 1, 1L << 47, 1L << 48, 1L << 62, long.MaxValue];
        foreach (long p in products) foreach (long s in scales) Check(p, s);

        var rng = new Random(5);
        for (int i = 0; i < 200_000; i++) Check(rng.NextInt64(-(1L << 62), (1L << 62) + 1) >> rng.Next(63), rng.NextInt64() >> rng.Next(63));

        // Next to every kind of edge: a tie (half of 127), the clamp at ±2^31, and where the 64-bit quotient stops fitting.
        foreach (BigInteger edge in new[] { divisor / 2, -divisor / 2, 3 * divisor / 2, -3 * divisor / 2, divisor << 31, -(divisor << 31), BigInteger.One << 111, -(BigInteger.One << 111) })
        {
            foreach (int shift in new[] { 10, 30, 49, 55, 62 })
            {
                long scale = 1L << shift;
                BigInteger product = edge >> shift;
                for (int d = -3; d <= 3; d++)
                    if (BigInteger.Abs(product + d) <= BigInteger.One << 62) Check((long)(product + d), scale);
            }
        }
    }

    // floor(value / divisor + 1/2), clamped to int32.
    private static int Rounded(BigInteger value, BigInteger divisor)
    {
        BigInteger q = BigInteger.DivRem(2 * value + divisor, 2 * divisor, out BigInteger r);
        if (r < 0) q--;
        return (int)BigInteger.Min(BigInteger.Max(q, int.MinValue), int.MaxValue);
    }

    [Theory]
    [MemberData(nameof(Paths))]
    public void Threads_and_batches_never_change_a_logit(IsaPath path)
    {
        Assert.SkipUnless(Int8MatMul.IsSupported(path), $"{path} is not supported on this machine.");
        QuantizedModel model = SyntheticCheck.Model;
        int[] tokens = [.. Enumerable.Range(0, SyntheticModel.SeqLen).Select(i => (i * 37 + 1) % SyntheticModel.Vocab)];
        var single = new Transformer(model);
        var expected = new int[tokens.Length][];
        for (int p = 0; p < tokens.Length; p++) single.Forward(tokens.AsSpan(p, 1), p, expected[p] = new int[SyntheticModel.Vocab]);

        // A full batch is over attention's threading threshold here; the small first batches are not.
        foreach (int threads in new[] { 1, 2, 3, 8, 100 })
        {
            foreach (int first in new[] { 0, 1, 7, 40 })
            {
                var t = new Transformer(model, path, threads);
                var logits = new int[SyntheticModel.Vocab];
                if (first > 0)
                {
                    t.Forward(tokens.AsSpan(0, first), 0, logits);
                    Assert.Equal(expected[first - 1], logits);
                }
                t.Forward(tokens.AsSpan(first), first, logits);
                Assert.Equal(expected[^1], logits);
                Assert.Equal(2L * SyntheticModel.Layers * SyntheticModel.Dim * (tokens.Length * (tokens.Length + 1) / 2), t.AttentionMacs);
            }
        }
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(2, 2)]
    [InlineData(8, 8)]
    [InlineData(100, 8)] // no more than the model has heads
    public void Planner_counts_the_buffers_each_thread_holds(int threads, int used)
    {
        QuantizedModel model = SyntheticCheck.Model;
        var run = new RunShape(10, 20, MaxThreads: threads);
        long predicted = BudgetPlanner.Memory(model.Config, 1024, run, 0, 10).Transformer;
        int positions = Generator.PositionsNeeded(10, 20, model.Config.SeqLen);
        Assert.Equal(BudgetPlanner.Memory(model.Config, 1024, run with { MaxThreads = 1 }, 0, 10).Transformer + 8L * positions * (used - 1), predicted);
        var t = new Transformer(model, IsaPath.Scalar, threads, positions);
        Generator.Run(t, SyntheticCheck.Prompt, 20, new Sampler(), stopAtBos: false);
        Assert.Equal(predicted, t.BufferBytes);
    }
}
