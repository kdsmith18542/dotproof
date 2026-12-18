namespace DotProof.Kernels.Conformance;

/// <summary>One accuracy measurement: the largest error against a double-precision reference.</summary>
/// <param name="Name">What was measured.</param>
/// <param name="MaxError">Largest error seen, in <paramref name="Unit"/>.</param>
/// <param name="Unit">Unit of the error.</param>
/// <param name="Bound">The bound the tests hold it to.</param>
/// <param name="Samples">How many values were compared.</param>
public sealed record AccuracyResult(string Name, double MaxError, string Unit, double Bound, long Samples)
{
    /// <summary>True if the error is within the bound.</summary>
    public bool Passed => MaxError <= Bound;
}

/// <summary>
/// Compares the Gate 1 operations with double-precision references. Double is used here only to
/// measure; the operations themselves never touch floating point. Inputs are seeded, so the
/// numbers are the same on every machine.
/// </summary>
/// <remarks>
/// Errors are in Q16.16 steps ("LSB", 2^−16) for RMSNorm, SiLU and RoPE, whose outputs are Q16.16,
/// and in Q30 steps (2^−30) for exp and softmax. Exact rounding alone gives 0.5 LSB.
/// </remarks>
public static class Gate1Accuracy
{
    private const double Q16 = 65536.0;
    private const double Q30 = 1073741824.0;

    /// <summary>Runs every measurement.</summary>
    public static IReadOnlyList<AccuracyResult> RunAll() =>
    [
        Exp(),
        RmsNormTypical(),
        RmsNormWide(),
        SoftmaxAttention(),
        SoftmaxVocab(),
        SiluSweep(),
        RopeFrequencies(),
        RopeTypical(),
        RopeLargeValues(),
    ];

    /// <summary>
    /// RoPE frequencies against base^(−2i/d) / 2π in double. The table rounds to 2^−64 turns, and double
    /// is good to about 1e−16 relative, so the error is given as a multiple of 2^−64 + 1e−15 × the frequency.
    /// </summary>
    public static AccuracyResult RopeFrequencies()
    {
        double max = 0;
        long count = 0;
        foreach (int d in new[] { 64, 128, 256 })
        {
            foreach (int b in new[] { 10_000, 500_000, 1_000_000 })
            {
                var table = new RopeTable(d, b, RopeLayout.Half);
                for (int i = 0; i < d / 2; i++)
                {
                    double expected = Math.Pow(b, -2.0 * i / d) / (2 * Math.PI);
                    double actual = table.TurnsPerPosition[i] / 18446744073709551616.0;
                    double allowed = Math.Pow(2, -64) + 1e-15 * expected;
                    max = Math.Max(max, Math.Abs(actual - expected) / allowed);
                    count++;
                }
            }
        }
        return new("rope frequencies vs Math.Pow", max, "allowance", 1.0, count);
    }

    /// <summary>e^x for x in [−24, 0] at every 1/4096 step, in Q30 steps.</summary>
    public static AccuracyResult Exp()
    {
        double max = 0;
        long count = 0;
        for (long x = -24L << 16; x <= 0; x += 16)
        {
            double expected = Math.Exp(x / Q16) * Q30;
            max = Math.Max(max, Math.Abs(FixedExp.ExpNegQ30(x) - expected));
            count++;
        }
        return new("exp, x in [-24, 0]", max, "Q30 steps", 1.5, count);
    }

    /// <summary>RMSNorm on hidden-size vectors with values up to ±8 and gains 0.5 to 2.</summary>
    public static AccuracyResult RmsNormTypical() => RmsNormCase("rmsnorm, n=4096, |x|<=8", 4096, 8.0, 0.5, 2.0, 50, 100);

    /// <summary>RMSNorm with values across the whole Q16.16 range and large gains.</summary>
    public static AccuracyResult RmsNormWide() => RmsNormCase("rmsnorm, n=1024, |x|<=30000, g<=8", 1024, 30000.0, -8.0, 8.0, 50, 200);

    private static AccuracyResult RmsNormCase(string name, int n, double limit, double gLow, double gHigh, int vectors, ulong seed)
    {
        long eps = RmsNorm.EpsilonToQ32(1e-5);
        double max = 0;
        var y = new int[n];
        for (int v = 0; v < vectors; v++)
        {
            int[] x = Gate1Cases.Uniform(n, limit, seed + (ulong)v * 2);
            int[] g = Gate1Cases.Uniform(n, gLow, gHigh, seed + (ulong)v * 2 + 1);
            RmsNorm.Apply(x, g, eps, y);
            double ms = 0;
            foreach (int xi in x) ms += (xi / Q16) * (xi / Q16);
            double inv = 1.0 / Math.Sqrt(ms / n + eps / 4294967296.0);
            for (int i = 0; i < n; i++)
            {
                double expected = Math.Clamp(x[i] / Q16 * (g[i] / Q16) * inv * Q16, int.MinValue, int.MaxValue);
                max = Math.Max(max, Math.Abs(y[i] - expected));
            }
        }
        return new(name, max, "LSB", 0.51, (long)n * vectors);
    }

    /// <summary>Softmax over attention-sized rows with logits up to ±16, in Q30 steps.</summary>
    public static AccuracyResult SoftmaxAttention() => SoftmaxCase("softmax, n=2048, |x|<=16", 2048, 16.0, 50, 300);

    /// <summary>Softmax over vocabulary-sized rows with logits up to ±30, in Q30 steps.</summary>
    public static AccuracyResult SoftmaxVocab() => SoftmaxCase("softmax, n=32000, |x|<=30", 32000, 30.0, 5, 400);

    private static AccuracyResult SoftmaxCase(string name, int n, double limit, int rows, ulong seed)
    {
        double max = 0;
        var p = new int[n];
        for (int r = 0; r < rows; r++)
        {
            int[] x = Gate1Cases.Uniform(n, limit, seed + (ulong)r);
            Softmax.Apply(x, p);
            int top = x.Max();
            double sum = 0;
            foreach (int xi in x) sum += Math.Exp((xi - (double)top) / Q16);
            for (int i = 0; i < n; i++)
            {
                double expected = Math.Exp((x[i] - (double)top) / Q16) / sum * Q30;
                max = Math.Max(max, Math.Abs(p[i] - expected));
            }
        }
        return new(name, max, "Q30 steps", 1.0, (long)n * rows);
    }

    /// <summary>SiLU at every 1/1024 step from −64 to 64.</summary>
    public static AccuracyResult SiluSweep()
    {
        double max = 0;
        long count = 0;
        for (long raw = -64L << 16; raw <= 64L << 16; raw += 64)
        {
            double x = raw / Q16;
            double expected = x / (1.0 + Math.Exp(-x)) * Q16;
            max = Math.Max(max, Math.Abs(Silu.Apply((int)raw) - expected));
            count++;
        }
        return new("silu, x in [-64, 64]", max, "LSB", 0.51, count);
    }

    /// <summary>RoPE on values up to ±8 at positions up to 2^20, both layouts.</summary>
    public static AccuracyResult RopeTypical() => RopeCase("rope, d=128, |x|<=8, pos<2^20", 8.0, 0.51, 500);

    /// <summary>
    /// RoPE on values up to ±20000, where cos/sin error shows up in the output. (Larger values can
    /// rotate past ±32768 and clamp, which the reference does not.)
    /// </summary>
    public static AccuracyResult RopeLargeValues() => RopeCase("rope, d=128, |x|<=20000, pos<2^20", 20000.0, 0.51, 600);

    private static AccuracyResult RopeCase(string name, double limit, double bound, ulong seed)
    {
        const int d = 128;
        double max = 0;
        long count = 0;
        var rng = new SplitMix64(seed);
        foreach (int b in new[] { 10_000, 500_000 })
        {
            foreach (RopeLayout layout in Enum.GetValues<RopeLayout>())
            {
                var table = new RopeTable(d, b, layout);
                for (int t = 0; t < 40; t++)
                {
                    int pos = t < 4 ? t : (int)(rng.Next() >> 44); // below 2^20
                    int[] x = Gate1Cases.Uniform(d, limit, rng.Next());
                    var y = (int[])x.Clone();
                    Rope.Apply(y, pos, table);
                    for (int i = 0; i < d / 2; i++)
                    {
                        // The angle from the table's own frequency, reduced exactly in integers; the
                        // frequencies themselves are checked against Math.Pow by RopeFrequencies.
                        ulong phase = unchecked((ulong)pos * table.TurnsPerPosition[i]);
                        double angle = phase / 18446744073709551616.0 * 2 * Math.PI;
                        double c = Math.Cos(angle), s = Math.Sin(angle);
                        int ia = layout == RopeLayout.Interleaved ? 2 * i : i;
                        int ib = layout == RopeLayout.Interleaved ? 2 * i + 1 : i + d / 2;
                        double ea = x[ia] * c - x[ib] * s, eb = x[ia] * s + x[ib] * c;
                        max = Math.Max(max, Math.Max(Math.Abs(y[ia] - ea), Math.Abs(y[ib] - eb)));
                        count += 2;
                    }
                }
            }
        }
        return new(name, max, "LSB", bound, count);
    }
}
