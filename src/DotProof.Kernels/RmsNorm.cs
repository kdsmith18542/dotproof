namespace DotProof.Kernels;

/// <summary>
/// Fixed-point RMSNorm: y[i] = x[i] · g[i] / sqrt(mean(x²) + ε), with x, g and y in Q16.16.
/// </summary>
/// <remarks>
/// <para>
/// The sum of squares is exact (128-bit). The root mean square is the integer square root of
/// (Σx² + n·ε)·2^32 / n, which is rms in Q.32 rounded down. A reciprocal with 32 significant bits is
/// taken once per vector, and each output is x·g·reciprocal shifted down with rounding half up, then
/// clamped to int32. The only rounding in the result comes from the final step (half a Q16.16
/// step), the reciprocal (less than 2^−31 relative) and the square root, which is rounded down to a multiple of
/// 2^−32: a relative error of up to 2^−32 / rms. That is far below half a step unless rms is small next to the output,
/// which takes a vector whose size is nearly all in a few small values, or large gains.
/// </para>
/// <para>
/// ε is given in Q32.32 (raw / 2^32) because it is added to a mean of squares: 1e−5 is 42950 and
/// 1e−6 is 4295. If x is all zero and ε is 0, the output is all zero.
/// </para>
/// </remarks>
public static class RmsNorm
{
    /// <summary>Largest ε accepted (Q32.32), so the sum stays within 128 bits.</summary>
    public const long MaxEpsilonQ32 = 1L << 62;

    /// <summary>Converts ε to Q32.32, rounded to nearest. For setup code; operations take the integer.</summary>
    public static long EpsilonToQ32(double epsilon)
    {
        if (!(epsilon >= 0) || epsilon > 1L << 30) throw new ArgumentOutOfRangeException(nameof(epsilon));
        return (long)Math.Round(epsilon * 4294967296.0, MidpointRounding.AwayFromZero);
    }

    /// <summary>Normalizes <paramref name="x"/> into <paramref name="y"/>. x and y may be the same span.</summary>
    /// <param name="x">Input, Q16.16.</param>
    /// <param name="weight">Per-element gain g, Q16.16, same length as x.</param>
    /// <param name="epsilonQ32">ε in Q32.32 (see <see cref="EpsilonToQ32"/>).</param>
    /// <param name="y">Output, Q16.16, same length as x.</param>
    public static void Apply(ReadOnlySpan<int> x, ReadOnlySpan<int> weight, long epsilonQ32, Span<int> y)
    {
        int n = x.Length;
        if (weight.Length != n) throw new ArgumentException("Weight length differs from x.", nameof(weight));
        if (y.Length != n) throw new ArgumentException("Output length differs from x.", nameof(y));
        ArgumentOutOfRangeException.ThrowIfGreaterThan(n, FixedPoint.MaxLength, nameof(x));
        ArgumentOutOfRangeException.ThrowIfNegative(epsilonQ32);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(epsilonQ32, MaxEpsilonQ32);
        if (n == 0) return;

        UInt128 sumSquares = 0;
        for (int i = 0; i < n; i++)
        {
            long v = x[i];
            sumSquares += (ulong)(v * v); // v² ≤ 2^62
        }

        // mean square in Q.64 = (Σx² + n·ε)·2^32 / n. Σx² + n·ε < 2^24·2^63, so the shift fits.
        UInt128 total = sumSquares + (UInt128)(ulong)n * (ulong)epsilonQ32;
        UInt128 meanSquareQ64 = (total << 32) / (uint)n;
        ulong rmsQ32 = (ulong)Sqrt(meanSquareQ64); // < 2^48
        if (rmsQ32 == 0)
        {
            y.Clear();
            return;
        }

        // reciprocal = 2^(L+31) / rms, in (2^31, 2^32], where L is the bit length of rms.
        // Then x·g/rms in Q16.16 = x·g·2^16/rms = x·g·reciprocal / 2^(L+15).
        int bitLength = 64 - (int)ulong.LeadingZeroCount(rmsQ32);
        ulong reciprocal = (ulong)((UInt128.One << (bitLength + 31)) / rmsQ32);
        int shift = bitLength + 15;
        for (int i = 0; i < n; i++)
        {
            Int128 product = (Int128)((long)x[i] * weight[i]) * (long)reciprocal; // |·| < 2^94
            y[i] = FixedPoint.Saturate(FixedPoint.RoundShift(product, shift));
        }
    }

    /// <summary>floor(sqrt(value)), exact, by Newton's method from an over-estimate.</summary>
    internal static ulong Sqrt(UInt128 value)
    {
        if (value == 0) return 0;
        int bits = 128 - (int)UInt128.LeadingZeroCount(value);
        UInt128 guess = UInt128.One << ((bits + 1) / 2); // > sqrt(value)
        while (true)
        {
            UInt128 next = (guess + value / guess) >> 1;
            if (next >= guess) return (ulong)guess;
            guess = next;
        }
    }
}
