using System.Runtime.CompilerServices;

namespace DotProof.Kernels;

/// <summary>
/// The fixed-point formats shared by the Gate 1 operations, and the integer helpers they use.
/// </summary>
/// <remarks>
/// <para>
/// Activations are Q16.16: an <see cref="int"/> whose value is raw / 2^16, so the range is
/// [−32768, 32768) with a step of about 1.5e−5. RMSNorm, SiLU and RoPE take and return Q16.16.
/// Softmax takes Q16.16 logits and returns probabilities in Q2.30 (raw / 2^30, so 1.0 is 2^30).
/// </para>
/// <para>
/// Every result is rounded half up: add half of the last kept bit, then shift right arithmetically
/// (floor). A result that does not fit in an int32 is clamped to <see cref="int.MinValue"/> or
/// <see cref="int.MaxValue"/>. There is no floating point anywhere in these operations, so every CPU
/// and runtime gives the same bits.
/// </para>
/// </remarks>
public static class FixedPoint
{
    /// <summary>Fractional bits of an activation (Q16.16).</summary>
    public const int FracBits = 16;

    /// <summary>1.0 in Q16.16.</summary>
    public const int One = 1 << FracBits;

    /// <summary>Fractional bits of a softmax probability (Q2.30).</summary>
    public const int ProbFracBits = 30;

    /// <summary>1.0 as a softmax probability (Q2.30).</summary>
    public const int ProbOne = 1 << ProbFracBits;

    /// <summary>Longest vector the Gate 1 operations accept. Keeps every intermediate within its integer type.</summary>
    public const int MaxLength = 1 << 24;

    /// <summary>Converts Q16.16 to double. For tests and display only; never used inside an operation.</summary>
    public static double ToDouble(int raw) => raw / (double)One;

    /// <summary>
    /// Converts a double to Q16.16, rounding to nearest and clamping. For building inputs in tests
    /// and tools. Operations never call it.
    /// </summary>
    public static int FromDouble(double value)
    {
        double scaled = Math.Round(value * One, MidpointRounding.AwayFromZero);
        if (double.IsNaN(scaled)) throw new ArgumentException("NaN has no fixed-point value.", nameof(value));
        return scaled >= int.MaxValue ? int.MaxValue : scaled <= int.MinValue ? int.MinValue : (int)scaled;
    }

    /// <summary>value / 2^shift rounded half up, for shift ≥ 1. The caller keeps value + 2^(shift−1) in range.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static long RoundShift(long value, int shift) => (value + (1L << (shift - 1))) >> shift;

    /// <summary>value / 2^shift rounded half up, for shift ≥ 1.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Int128 RoundShift(Int128 value, int shift) => (value + (Int128.One << (shift - 1))) >> shift;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int Saturate(long value) =>
        value > int.MaxValue ? int.MaxValue : value < int.MinValue ? int.MinValue : (int)value;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int Saturate(Int128 value) =>
        value > int.MaxValue ? int.MaxValue : value < int.MinValue ? int.MinValue : (int)value;

    /// <summary>numerator / denominator rounded half up, for numerator ≥ 0 and denominator > 0.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static long DivRound(long numerator, long denominator) => (numerator + (denominator >> 1)) / denominator;
}

/// <summary>e^x for x ≤ 0, in integer arithmetic. Shared by softmax and SiLU.</summary>
internal static class FixedExp
{
    // round(log2(e) · 2^32) and round(ln 2 · 2^31), from the integer-built constants.
    private static readonly long Log2eQ32 = (long)ExactMath.Round(ExactMath.Div(ExactMath.One, ExactMath.Ln2), 32);
    private static readonly long Ln2Q31 = (long)ExactMath.Round(ExactMath.Ln2, 31);

    /// <summary>round(2^(j/256) · 2^30) for j = 0..255, built with integer-only math.</summary>
    internal static readonly int[] Pow2Table = BuildPow2Table();

    /// <summary>Below this (−64.0 in Q16.16) e^x is 0 at Q30, so the input is clamped here first.</summary>
    internal const long MinArgument = -64L << FixedPoint.FracBits;

    private static int[] BuildPow2Table()
    {
        var table = new int[256];
        for (int j = 0; j < 256; j++)
        {
            table[j] = (int)ExactMath.Round(ExactMath.Exp(ExactMath.Ln2 * j / 256), 30);
        }
        return table;
    }

    /// <summary>
    /// e^x in Q2.30, for x ≤ 0 given in Q16.16 (as a long, so x can be a difference of two int32s).
    /// </summary>
    /// <remarks>
    /// e^x = 2^z with z = x·log2(e). Write z = q + r with q = floor(z) and r in [0, 1), and
    /// r = j/256 + t with t in [0, 1/256). Then e^x = 2^q · T[j] · 2^t, where T is a 256-entry table
    /// and 2^t = e^(t·ln 2) uses a cubic (the next term is below 2^−36). Against a double reference
    /// the error stays within about one Q30 step (see Gate1Accuracy.Exp).
    /// </remarks>
    internal static int ExpNegQ30(long x)
    {
        if (x >= 0) return FixedPoint.ProbOne; // only x = 0 is valid; callers never pass more
        if (x < MinArgument) x = MinArgument;
        long z = x * Log2eQ32;              // Q48, in [−92.4·2^48, 0]
        long q = z >> 48;                   // floor: −93..−1, or 0 for tiny x
        long r = z & ((1L << 48) - 1);      // fraction, Q48
        int j = (int)(r >> 40);             // top 8 bits of the fraction
        long t = (r & ((1L << 40) - 1)) >> 16;  // rest, Q32, in [0, 2^24)
        long y = FixedPoint.RoundShift(t * Ln2Q31, 31);   // t·ln 2, Q32
        long y2 = FixedPoint.RoundShift(y * y, 32);
        long y3 = FixedPoint.RoundShift(y2 * y, 32);
        long poly = y + FixedPoint.RoundShift(y2, 1) + FixedPoint.DivRound(y3, 6); // 2^t − 1, Q32
        long m = Pow2Table[j] + FixedPoint.RoundShift(Pow2Table[j] * poly, 32);   // Q30, in [2^30, 2^31)
        int shift = (int)-q;
        if (shift == 0) return (int)m;
        if (shift >= 32) return 0; // m / 2^32 < 1/2
        return (int)FixedPoint.RoundShift(m, shift);
    }
}
