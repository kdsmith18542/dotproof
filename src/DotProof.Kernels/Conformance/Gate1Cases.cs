using System.Buffers.Binary;
using System.Security.Cryptography;

namespace DotProof.Kernels.Conformance;

/// <summary>
/// One Gate 1 test case: an operation run on fixed inputs, reduced to the SHA-256 of its output
/// (little-endian int32s; int64s or uint64s for the cos, sin and RoPE frequency tables).
/// </summary>
public sealed record Gate1Case(string Name, Func<string> Run);

/// <summary>The Gate 1 cases. Inputs come from <see cref="SplitMix64"/>, so they are identical everywhere.</summary>
public static class Gate1Cases
{
    private static readonly long Eps5 = RmsNorm.EpsilonToQ32(1e-5);
    private static readonly long Eps6 = RmsNorm.EpsilonToQ32(1e-6);

    /// <summary>Every case, in a fixed order.</summary>
    public static IReadOnlyList<Gate1Case> All { get; } = Build();

    private static List<Gate1Case> Build()
    {
        var cases = new List<Gate1Case>
        {
            // Lookup tables, so a change to how they are built shows up on its own.
            new("table-exp2", () => Gate0Case.Hash(FixedExp.Pow2Table)),
            new("table-cos", () => HashI64(Rope.Cosines)),
            new("table-sin", () => HashI64(Rope.Sines)),
            new("table-rope-d128-b10000", () => HashU64(new RopeTable(128, 10_000, RopeLayout.Half).TurnsPerPosition)),
            new("table-rope-d128-b500000", () => HashU64(new RopeTable(128, 500_000, RopeLayout.Half).TurnsPerPosition)),
            new("table-rope-d64-b1000000", () => HashU64(new RopeTable(64, 1_000_000, RopeLayout.Half).TurnsPerPosition)),

            // RMSNorm.
            new("rmsnorm-n4096-random", () => RunRmsNorm(Uniform(4096, 8.0, 1), Uniform(4096, 0.5, 1.5, 2), Eps5)),
            new("rmsnorm-n1", () => RunRmsNorm([FixedPoint.FromDouble(-3.25)], [FixedPoint.FromDouble(0.75)], Eps6)),
            new("rmsnorm-n5000-outlier", () => RunRmsNorm(Outlier(5000, 3), Uniform(5000, 0.0, 2.0, 4), Eps6)),
            new("rmsnorm-zeros", () => RunRmsNorm(new int[64], Uniform(64, 0.5, 1.5, 5), Eps5)),
            new("rmsnorm-zeros-no-eps", () => RunRmsNorm(new int[64], Uniform(64, 0.5, 1.5, 6), 0)),
            new("rmsnorm-tiny", () => RunRmsNorm(Alternating(1000, 1, -1), Uniform(1000, -2.0, 2.0, 7), 0)),
            new("rmsnorm-extremes", () => RunRmsNorm(Alternating(257, int.MinValue, int.MaxValue), Alternating(257, int.MaxValue, int.MinValue), RmsNorm.MaxEpsilonQ32)),

            // Softmax.
            new("softmax-n1", () => RunSoftmax([FixedPoint.FromDouble(12.5)])),
            new("softmax-equal-n7", () => RunSoftmax(Alternating(7, 12345, 12345))),
            new("softmax-n4096-random", () => RunSoftmax(Uniform(4096, 16.0, 8))),
            new("softmax-n32000-vocab", () => RunSoftmax(Uniform(32000, 30.0, 9))),
            new("softmax-ramp", () => RunSoftmax(Ramp(400, 0.0, -0.25))),
            new("softmax-extremes", () => RunSoftmax(Alternating(33, int.MinValue, int.MaxValue))),

            // SiLU.
            new("silu-sweep", () => RunSilu(Ramp(8001, -40.0, 0.01))),
            new("silu-random-n4096", () => RunSilu(Uniform(4096, 12.0, 10))),
            new("silu-extremes", () => RunSilu([int.MinValue, int.MinValue + 1, -1, 0, 1, int.MaxValue - 1, int.MaxValue])),
        };

        // RoPE: both layouts, three bases, small and very large positions.
        (int D, int Base, RopeLayout Layout, int Position)[] rope =
        [
            (128, 10_000, RopeLayout.Half, 0),
            (128, 10_000, RopeLayout.Half, 1),
            (128, 10_000, RopeLayout.Interleaved, 7),
            (128, 500_000, RopeLayout.Half, 4095),
            (128, 500_000, RopeLayout.Interleaved, 131_071),
            (64, 1_000_000, RopeLayout.Half, 1_000_000),
            (64, 10_000, RopeLayout.Interleaved, int.MaxValue),
            (2, 10_000, RopeLayout.Half, 3),
        ];
        foreach ((int d, int b, RopeLayout layout, int pos) in rope)
        {
            string name = $"rope-d{d}-b{b}-{layout.ToString().ToLowerInvariant()}-p{pos}";
            ulong seed = (ulong)((long)d * 31 + pos) ^ (ulong)b;
            cases.Add(new(name, () => RunRope(Uniform(4 * d, 8.0, seed), pos, new RopeTable(d, b, layout))));
        }
        cases.Add(new("rope-extremes", () => RunRope(Alternating(128, int.MinValue, int.MaxValue), 12_345, new RopeTable(128, 10_000, RopeLayout.Half))));
        return cases;
    }

    private static string RunRmsNorm(int[] x, int[] g, long eps)
    {
        var y = new int[x.Length];
        RmsNorm.Apply(x, g, eps, y);
        return Gate0Case.Hash(y);
    }

    private static string RunSoftmax(int[] x)
    {
        var p = new int[x.Length];
        Softmax.Apply(x, p);
        return Gate0Case.Hash(p);
    }

    private static string RunSilu(int[] x)
    {
        var y = new int[x.Length];
        Silu.Apply(x, y);
        return Gate0Case.Hash(y);
    }

    private static string RunRope(int[] x, int position, RopeTable table)
    {
        Rope.Apply(x, position, table);
        return Gate0Case.Hash(x);
    }

    /// <summary>Lowercase hex SHA-256 of the values as little-endian uint64s.</summary>
    public static string HashU64(IReadOnlyList<ulong> values)
    {
        var bytes = new byte[values.Count * sizeof(ulong)];
        for (int i = 0; i < values.Count; i++) BinaryPrimitives.WriteUInt64LittleEndian(bytes.AsSpan(i * sizeof(ulong)), values[i]);
        return Convert.ToHexStringLower(SHA256.HashData(bytes));
    }

    /// <summary>Lowercase hex SHA-256 of the values as little-endian int64s.</summary>
    public static string HashI64(ReadOnlySpan<long> values)
    {
        var bytes = new byte[values.Length * sizeof(long)];
        for (int i = 0; i < values.Length; i++) BinaryPrimitives.WriteInt64LittleEndian(bytes.AsSpan(i * sizeof(long)), values[i]);
        return Convert.ToHexStringLower(SHA256.HashData(bytes));
    }

    /// <summary>n values uniform in raw Q16.16 over [−limit, limit].</summary>
    public static int[] Uniform(int n, double limit, ulong seed) => Uniform(n, -limit, limit, seed);

    /// <summary>n values uniform in raw Q16.16 over [low, high].</summary>
    public static int[] Uniform(int n, double low, double high, ulong seed)
    {
        long lo = FixedPoint.FromDouble(low), hi = FixedPoint.FromDouble(high);
        var rng = new SplitMix64(seed);
        var v = new int[n];
        for (int i = 0; i < n; i++) v[i] = (int)(lo + (long)(rng.Next() % (ulong)(hi - lo + 1)));
        return v;
    }

    private static int[] Alternating(int n, int even, int odd)
    {
        var v = new int[n];
        for (int i = 0; i < n; i++) v[i] = (i & 1) == 0 ? even : odd;
        return v;
    }

    private static int[] Ramp(int n, double start, double step)
    {
        var v = new int[n];
        for (int i = 0; i < n; i++) v[i] = FixedPoint.FromDouble(start) + i * FixedPoint.FromDouble(step);
        return v;
    }

    // Small values with one large one, like an activation outlier channel.
    private static int[] Outlier(int n, ulong seed)
    {
        int[] v = Uniform(n, 0.5, seed);
        v[n / 3] = FixedPoint.FromDouble(-3000.0);
        return v;
    }
}
