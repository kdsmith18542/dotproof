using System.Numerics;
using System.Text.Json;
using DotProof.Kernels;
using DotProof.Kernels.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>
/// Gate 1: fixed-point RMSNorm, softmax, SiLU and RoPE. The operations use integer arithmetic
/// only, so every machine must reproduce the golden hashes, and each operation must stay within
/// its stated error of a double-precision reference.
/// </summary>
public class Gate1Tests
{
    private static readonly Dictionary<string, string> Golden =
        JsonSerializer.Deserialize<Dictionary<string, string>>(
            File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "gate1-golden.json")))!;

    private static int Q(double value) => FixedPoint.FromDouble(value);

    private static readonly Lazy<IReadOnlyList<AccuracyResult>> Accuracy = new(Gate1Accuracy.RunAll);

    private static TheoryData<string> Names(IEnumerable<string> names)
    {
        var data = new TheoryData<string>();
        foreach (string n in names) data.Add(n);
        return data;
    }

    public static TheoryData<string> CaseNames() => Names(Gate1Cases.All.Select(c => c.Name));

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void Case_matches_golden_hash(string caseName)
    {
        Gate1Case c = Gate1Cases.All.Single(x => x.Name == caseName);
        Assert.Equal(Golden[caseName], c.Run());
    }

    [Fact]
    public void Golden_file_covers_every_case()
    {
        Assert.Equal(Gate1Cases.All.Select(c => c.Name).Order(), Golden.Keys.Order());
    }

    public static TheoryData<string> AccuracyNames() => Names(Accuracy.Value.Select(r => r.Name));

    [Theory]
    [MemberData(nameof(AccuracyNames))]
    public void Accuracy_is_within_bound(string name)
    {
        AccuracyResult r = Accuracy.Value.Single(x => x.Name == name);
        Assert.True(r.Passed, $"{r.Name}: max error {r.MaxError} {r.Unit}, bound {r.Bound}.");
    }

    // Tables.

    [Fact]
    public void Exp2_table_is_correctly_rounded()
    {
        // T[j] = round(2^(j/256) · 2^30) exactly when (2T−1)^256 ≤ 2^j · 2^(31·256) < (2T+1)^256.
        BigInteger scale = BigInteger.Pow(2, 31 * 256);
        for (int j = 0; j < 256; j++)
        {
            BigInteger t = FixedExp.Pow2Table[j];
            BigInteger target = (BigInteger.One << j) * scale;
            Assert.True(BigInteger.Pow(2 * t - 1, 256) <= target && target < BigInteger.Pow(2 * t + 1, 256), $"entry {j}");
        }
    }

    [Fact]
    public void Cos_and_sin_tables_have_the_exact_symmetries()
    {
        ReadOnlySpan<long> cos = Rope.Cosines, sin = Rope.Sines;
        Assert.Equal(1L << 40, cos[0]);
        Assert.Equal(0L, sin[0]);
        for (int k = 0; k < 1024; k++)
        {
            Assert.Equal(cos[k], sin[(k + 256) % 1024]);
            Assert.Equal(cos[k], cos[(1024 - k) % 1024]);
            Assert.Equal(sin[k], -sin[(1024 - k) % 1024]);
        }
    }

    // RMSNorm.

    [Fact]
    public void RmsNorm_of_zeros_is_zero_with_or_without_epsilon()
    {
        var y = new int[8];
        Array.Fill(y, 77);
        RmsNorm.Apply(new int[8], Enumerable.Repeat(FixedPoint.One, 8).ToArray(), 0, y);
        Assert.All(y, v => Assert.Equal(0, v));
        Array.Fill(y, 77);
        RmsNorm.Apply(new int[8], Enumerable.Repeat(FixedPoint.One, 8).ToArray(), RmsNorm.EpsilonToQ32(1e-5), y);
        Assert.All(y, v => Assert.Equal(0, v));
    }

    [Fact]
    public void RmsNorm_of_a_constant_vector_is_the_gain()
    {
        int[] x = Enumerable.Repeat(Q(3.5), 16).ToArray();
        int[] g = Enumerable.Range(0, 16).Select(i => Q(0.25 * i)).ToArray();
        var y = new int[16];
        RmsNorm.Apply(x, g, 0, y);
        Assert.Equal(g, y);
    }

    [Fact]
    public void RmsNorm_in_place_matches_separate_output()
    {
        int[] x = Gate1Cases.Uniform(1000, 8.0, 11);
        int[] g = Gate1Cases.Uniform(1000, 0.5, 1.5, 12);
        var y = new int[1000];
        long eps = RmsNorm.EpsilonToQ32(1e-6);
        RmsNorm.Apply(x, g, eps, y);
        RmsNorm.Apply(x, g, eps, x);
        Assert.Equal(y, x);
    }

    [Fact]
    public void RmsNorm_square_root_is_exact()
    {
        var rng = new SplitMix64(13);
        for (int i = 0; i < 10_000; i++)
        {
            UInt128 v = new UInt128(rng.Next() >> (int)(1 + rng.Next() % 63), rng.Next()); // < 2^127
            ulong r = RmsNorm.Sqrt(v);
            Assert.True((UInt128)r * r <= v && ((UInt128)r + 1) * ((UInt128)r + 1) > v);
        }
    }

    [Fact]
    public void RmsNorm_refuses_bad_arguments()
    {
        Assert.Throws<ArgumentException>(() => RmsNorm.Apply(new int[4], new int[3], 0, new int[4]));
        Assert.Throws<ArgumentException>(() => RmsNorm.Apply(new int[4], new int[4], 0, new int[5]));
        Assert.Throws<ArgumentOutOfRangeException>(() => RmsNorm.Apply(new int[4], new int[4], -1, new int[4]));
        Assert.Throws<ArgumentOutOfRangeException>(() => RmsNorm.Apply(new int[4], new int[4], RmsNorm.MaxEpsilonQ32 + 1, new int[4]));
    }

    // Softmax.

    [Fact]
    public void Softmax_of_one_logit_is_one()
    {
        foreach (int v in new[] { int.MinValue, -1, 0, 1, int.MaxValue })
        {
            var p = new int[1];
            Softmax.Apply([v], p);
            Assert.Equal(FixedPoint.ProbOne, p[0]);
        }
    }

    [Fact]
    public void Softmax_of_equal_logits_is_uniform()
    {
        foreach (int n in new[] { 2, 3, 7, 1000 })
        {
            var p = new int[n];
            Softmax.Apply(Enumerable.Repeat(Q(-5.0), n).ToArray(), p);
            int expected = (int)((FixedPoint.ProbOne + n / 2) / n);
            Assert.All(p, v => Assert.Equal(expected, v));
        }
    }

    [Fact]
    public void Softmax_is_unchanged_by_shifting_every_logit()
    {
        int[] x = Gate1Cases.Uniform(500, 10.0, 14);
        var p1 = new int[500];
        var p2 = new int[500];
        Softmax.Apply(x, p1);
        Softmax.Apply(x.Select(v => v + Q(1234.5)).ToArray(), p2);
        Assert.Equal(p1, p2);
    }

    [Fact]
    public void Softmax_sums_to_one_within_rounding()
    {
        foreach (int n in new[] { 2, 17, 4096, 50_000 })
        {
            int[] x = Gate1Cases.Uniform(n, 20.0, (ulong)n);
            var p = new int[n];
            Softmax.Apply(x, p);
            long sum = p.Sum(v => (long)v);
            Assert.InRange(sum - FixedPoint.ProbOne, -(n + 1) / 2, (n + 1) / 2);
            Assert.All(p, v => Assert.InRange(v, 0, FixedPoint.ProbOne));
        }
    }

    [Fact]
    public void Softmax_of_extremes_gives_the_largest_all_the_mass()
    {
        var p = new int[3];
        Softmax.Apply([int.MinValue, int.MaxValue, int.MinValue], p);
        Assert.Equal(new[] { 0, FixedPoint.ProbOne, 0 }, p);
    }

    // SiLU.

    [Fact]
    public void Silu_known_values()
    {
        Assert.Equal(0, Silu.Apply(0));
        Assert.Equal(FixedPoint.ProbOne / 2, Silu.Sigmoid(0));
        Assert.Equal(Q(25.0), Silu.Apply(Q(25.0)));          // sigmoid rounds to exactly 1
        Assert.Equal(0, Silu.Apply(Q(-25.0)));               // and to exactly 0
        Assert.Equal(int.MaxValue, Silu.Apply(int.MaxValue));
        Assert.Equal(0, Silu.Apply(int.MinValue));
    }

    [Fact]
    public void Silu_sigmoid_is_monotonic_and_symmetric()
    {
        int previous = -1;
        for (int raw = -30 << 16; raw <= 30 << 16; raw += 97)
        {
            int s = Silu.Sigmoid(raw);
            Assert.True(s >= previous, $"sigmoid decreased at {raw}");
            Assert.InRange(s + Silu.Sigmoid(-raw) - FixedPoint.ProbOne, -1, 1);
            previous = s;
        }
    }

    // RoPE.

    [Fact]
    public void Rope_at_position_zero_is_the_identity()
    {
        foreach (RopeLayout layout in Enum.GetValues<RopeLayout>())
        {
            int[] x = Gate1Cases.Uniform(3 * 64, 1000.0, 15);
            int[] y = (int[])x.Clone();
            Rope.Apply(y, 0, new RopeTable(64, 10_000, layout));
            Assert.Equal(x, y);
        }
    }

    [Fact]
    public void Rope_layouts_agree_after_reordering()
    {
        const int d = 128;
        var half = new RopeTable(d, 500_000, RopeLayout.Half);
        var interleaved = new RopeTable(d, 500_000, RopeLayout.Interleaved);
        int[] x = Gate1Cases.Uniform(d, 8.0, 16);
        // Interleaved pair i is (x[2i], x[2i+1]); half pair i is (x[i], x[i+64]).
        int[] asHalf = new int[d];
        for (int i = 0; i < d / 2; i++) { asHalf[i] = x[2 * i]; asHalf[i + d / 2] = x[2 * i + 1]; }
        Rope.Apply(x, 777, interleaved);
        Rope.Apply(asHalf, 777, half);
        for (int i = 0; i < d / 2; i++)
        {
            Assert.Equal(x[2 * i], asHalf[i]);
            Assert.Equal(x[2 * i + 1], asHalf[i + d / 2]);
        }
    }

    [Fact]
    public void Rope_rotates_every_head_the_same_way()
    {
        var table = new RopeTable(64, 10_000, RopeLayout.Half);
        int[] head = Gate1Cases.Uniform(64, 8.0, 17);
        int[] heads = [.. head, .. head, .. head];
        Rope.Apply(head, 4242, table);
        Rope.Apply(heads, 4242, table);
        int[] expected = [.. head, .. head, .. head];
        Assert.Equal(expected, heads);
    }

    [Fact]
    public void Rope_quarter_turn_cos_and_sin_are_exact()
    {
        Assert.Equal((1L << 40, 0L), Rope.CosSin(0));
        Assert.Equal((0L, 1L << 40), Rope.CosSin(1UL << 62));
        Assert.Equal((-(1L << 40), 0L), Rope.CosSin(1UL << 63));
        Assert.Equal((0L, -(1L << 40)), Rope.CosSin(3UL << 62));
    }

    [Fact]
    public void Rope_refuses_bad_arguments()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new RopeTable(63, 10_000, RopeLayout.Half));
        Assert.Throws<ArgumentOutOfRangeException>(() => new RopeTable(0, 10_000, RopeLayout.Half));
        Assert.Throws<ArgumentOutOfRangeException>(() => new RopeTable(64, 1, RopeLayout.Half));
        var table = new RopeTable(64, 10_000, RopeLayout.Half);
        Assert.Throws<ArgumentException>(() => Rope.Apply(new int[65], 0, table));
        Assert.Throws<ArgumentOutOfRangeException>(() => Rope.Apply(new int[64], -1, table));
    }
}
