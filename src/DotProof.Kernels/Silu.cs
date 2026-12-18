namespace DotProof.Kernels;

/// <summary>Fixed-point SiLU: y = x · sigmoid(x) = x / (1 + e^−x), with x and y in Q16.16.</summary>
/// <remarks>
/// With e = e^−|x| in Q30 (<see cref="FixedExp"/>), sigmoid(x) is 2^60 / (2^30 + e) for x ≥ 0 and
/// e·2^30 / (2^30 + e) for x &lt; 0, both rounded half up to Q30. The output is x·sigmoid rounded half
/// up to Q16.16. |y| ≤ |x|, so nothing is clamped. For |x| above about 21.5 the sigmoid is exactly
/// 1 or 0, so y is x or 0.
/// </remarks>
public static class Silu
{
    /// <summary>Applies SiLU element by element. x and y may be the same span.</summary>
    /// <param name="x">Input, Q16.16.</param>
    /// <param name="y">Output, Q16.16, same length as x.</param>
    public static void Apply(ReadOnlySpan<int> x, Span<int> y)
    {
        if (y.Length != x.Length) throw new ArgumentException("Output length differs from x.", nameof(y));
        for (int i = 0; i < x.Length; i++) y[i] = Apply(x[i]);
    }

    /// <summary>SiLU of one Q16.16 value.</summary>
    public static int Apply(int x) => (int)FixedPoint.RoundShift((long)x * Sigmoid(x), 30); // |x·sigmoid| ≤ 2^61

    /// <summary>sigmoid(x) in Q2.30 for x in Q16.16, as used by <see cref="Apply(int)"/>.</summary>
    public static int Sigmoid(int x)
    {
        long v = x;
        long e = FixedExp.ExpNegQ30(v < 0 ? v : -v);
        long denominator = FixedPoint.ProbOne + e;
        return (int)(v >= 0 ? FixedPoint.DivRound(1L << 60, denominator) : FixedPoint.DivRound(e << 30, denominator));
    }
}
