using System.Runtime.CompilerServices;
using DotProof.Kernels;

namespace DotProof.Model;

/// <summary>
/// y = W·x for a batch of Q16.16 rows, through the int8 matrix multiply.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="Apply"/> is the 8-bit form, for models whose <see cref="ModelSettings.ActivationBits"/> is 8.
/// Each input row is quantized on the fly: with a = max|x| (raw), x_q = round(127·x / a), half away from zero,
/// so x ≈ x_q · a / (127 · 2^16). The int8 multiply gives the exact acc = Σ w_q · x_q, and the output is
/// y = acc · s_w · a / 127 in Q16.16, where s_w = scale / 2^48 is the weight row's scale. That is computed as
/// floor((acc · scale · a + 127 · 2^47) / (127 · 2^48)), rounding half up, and clamped to int32 (see <see cref="Rescale"/>).
/// </para>
/// <para>
/// <see cref="ApplySplit"/> is the 16-bit form. It rounds each row to X = round(x / 2^s), half up, where s is the smallest
/// shift from 0 that keeps |X| ≤ <see cref="MaxSplit"/> (see <see cref="SplitShift"/>), so a row whose values are all below
/// 0.498 isn't rounded at all, and in any other the largest |X| is at least 16,320. X is then split
/// exactly as 256 · high + low, with both halves in int8. Two int8 multiplies give Σ w_q · high and Σ w_q · low, and
/// acc = 256 · Σ w_q · high + Σ w_q · low = Σ w_q · X is exact in an int64. The output is y = acc · 2^s · s_w, rounded half up
/// and clamped to int32 (see <see cref="RescaleShift"/>). A power of two as the step, instead of a / 32639, costs at
/// most one of the 15 bits and turns both divisions into shifts.
/// </para>
/// <para>
/// Bounds, for any int8 weights and scales and any inputs: each half is an int8 row, so its sum is as exact as every other
/// <see cref="Int8MatMul"/> result, |Σ| ≤ K · 128 · 128 &lt; 2^31 for K ≤ <see cref="Int8MatMul.MaxK"/>. So
/// |acc| ≤ 257 · 2^31 &lt; 2^40, and acc · scale is below 2^103 in magnitude, which leaves room in 128 bits for the
/// rounding term.
/// </para>
/// <para>
/// Every row is quantized on its own, so a row's output does not depend on which other rows are in the batch:
/// running a prompt as one batch gives the same bits as running it one token at a time.
/// </para>
/// </remarks>
public static class Linear
{
    /// <summary>Quantizes one Q16.16 row to int8 and returns a = max|x| (0 for an all-zero row, which gives all zeros).</summary>
    public static long QuantizeRow(ReadOnlySpan<int> x, Span<sbyte> q)
    {
        long amax = 0;
        foreach (int v in x) amax = Math.Max(amax, Math.Abs((long)v));
        if (amax == 0)
        {
            q.Clear();
            return 0;
        }
        for (int i = 0; i < x.Length; i++)
        {
            long v = x[i];
            long mag = (Math.Abs(v) * 254 + amax) / (2 * amax); // round(127·|x|/a), half away from zero; ≤ 127
            q[i] = (sbyte)(v < 0 ? -mag : mag);
        }
        return amax;
    }

    /// <summary>
    /// y[r, j] = Σ_k W[j, k] · x[r, k] for r &lt; rows. x is rows × W.Cols, y is rows × W.Rows, both Q16.16.
    /// </summary>
    public static void Apply(IsaPath path, QuantMatrix w, ReadOnlySpan<int> x, Span<int> y, int rows, int maxThreads, Scratch s)
    {
        int k = w.Cols, n = w.Rows;
        Span<sbyte> xq = s.Int8(rows * k);
        Span<long> amax = s.Long(rows);
        for (int r = 0; r < rows; r++) amax[r] = QuantizeRow(x.Slice(r * k, k), xq.Slice(r * k, k));

        Span<int> acc = s.Int32(rows * n);
        Int8MatMul.Multiply(path, xq, w.Values, acc, rows, n, k, maxThreads);

        for (int r = 0; r < rows; r++)
        {
            ReadOnlySpan<int> a = acc.Slice(r * n, n);
            Span<int> o = y.Slice(r * n, n);
            for (int j = 0; j < n; j++) o[j] = Rescale(a[j] * amax[r], w.Scales[j]); // |acc · a| ≤ 2^31 · 2^31
        }
    }

    /// <summary>Largest |X| of a 16-bit row: 127 · 256 + 127, the largest value whose two halves are both at most 127.</summary>
    public const int MaxSplit = 127 * 256 + 127;

    /// <summary>
    /// The smallest shift s ≥ 0 for which every |x| ≤ <paramref name="amax"/>, divided by 2^s and rounded half up, is at most
    /// <see cref="MaxSplit"/>. For int32 values (amax ≤ 2^31) it is at most 17.
    /// </summary>
    internal static int SplitShift(long amax)
    {
        int s = 0;
        while (RoundShift(amax, s) > MaxSplit) s++;
        return s;
    }

    /// <summary>
    /// Rounds one Q16.16 row to 16 bits and splits each value into int8 halves, x ≈ (256 · high + low) · 2^s. Returns s.
    /// </summary>
    public static int SplitRow(ReadOnlySpan<int> x, Span<sbyte> high, Span<sbyte> low)
    {
        if (high.Length != x.Length || low.Length != x.Length) throw new ArgumentException("The halves differ in length from the row.");
        long amax = 0;
        foreach (int v in x) amax = Math.Max(amax, Math.Abs((long)v));
        int s = SplitShift(amax);
        for (int i = 0; i < x.Length; i++)
        {
            int v = (int)RoundShift(x[i], s);    // |v| ≤ MaxSplit
            sbyte l = unchecked((sbyte)v);       // v modulo 256, as −128..127
            low[i] = l;
            high[i] = (sbyte)((v - l) >> 8);     // exact, and −127..127
        }
        return s;
    }

    /// <summary>The same as <see cref="Apply"/>, with each input rounded to 16 bits instead of 8. Takes two int8 multiplies' work.</summary>
    public static void ApplySplit(IsaPath path, QuantMatrix w, ReadOnlySpan<int> x, Span<int> y, int rows, int maxThreads, Scratch s)
    {
        int k = w.Cols, n = w.Rows;
        // Each row's halves are two neighbouring rows of one multiply, which reads the weights once for both.
        Span<sbyte> halves = s.Int8(checked(2 * rows * k));
        Span<long> shifts = s.Long(rows);
        for (int r = 0; r < rows; r++)
            shifts[r] = SplitRow(x.Slice(r * k, k), halves.Slice(2 * r * k, k), halves.Slice((2 * r + 1) * k, k));

        Span<int> acc = s.Int32(checked(2 * rows * n));
        Int8MatMul.Multiply(path, halves, w.Values, acc, 2 * rows, n, k, maxThreads);

        for (int r = 0; r < rows; r++)
        {
            ReadOnlySpan<int> high = acc.Slice(2 * r * n, n), low = acc.Slice((2 * r + 1) * n, n);
            Span<int> o = y.Slice(r * n, n);
            int shift = ExactQuant.ScaleBits - (int)shifts[r]; // 31 to 48
            for (int j = 0; j < n; j++) o[j] = RescaleShift(256L * high[j] + low[j], w.Scales[j], shift);
        }
    }

    // x / 2^s rounded half up, for s ≥ 0.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static long RoundShift(long x, int s) => (x + ((1L << s) >> 1)) >> s;

    /// <summary>
    /// floor((<paramref name="acc"/> × <paramref name="scale"/> + 2^(shift−1)) / 2^shift), clamped to int32, for
    /// |acc| ≤ 2^62, any scale and <paramref name="shift"/> from 1 to 63.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int RescaleShift(long acc, long scale, int shift)
    {
        ulong half = 1UL << (shift - 1);
        long high = Math.BigMul(acc, scale, out long lowBits); // |·| ≤ 2^125, so adding the carry can't overflow
        ulong low = unchecked((ulong)lowBits + half);
        if (low < half) high++;
        long n = (high << (64 - shift)) | (long)(low >> shift);
        if (high != n >> (64 - shift)) return high < 0 ? int.MinValue : int.MaxValue; // beyond an int64, so its sign decides
        return FixedPoint.Saturate(n);
    }

    /// <summary>
    /// floor((<paramref name="product"/> × <paramref name="scale"/> + 127 · 2^47) / (127 · 2^48)), clamped to int32, for
    /// |product| ≤ 2^62 and any scale.
    /// </summary>
    /// <remarks>
    /// Dividing by 2^48 and then by 127, each rounded down, gives the same as dividing by 127 · 2^48 rounded down. The
    /// first is a shift of the 128-bit sum. If its result fits in an int64 the second is a 64-bit division by a constant;
    /// if not, the quotient is beyond ±2^63 / 127, far outside the int32 range, so its sign alone decides the output.
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int Rescale(long product, long scale)
    {
        const ulong Half = 127UL << (ExactQuant.ScaleBits - 1);
        long high = Math.BigMul(product, scale, out long lowBits); // |·| ≤ 2^125, so adding the carry can't overflow
        ulong low = unchecked((ulong)lowBits + Half);
        if (low < Half) high++;
        long n = (high << (64 - ExactQuant.ScaleBits)) | (long)(low >> ExactQuant.ScaleBits);
        if (high != n >> (64 - ExactQuant.ScaleBits)) return high < 0 ? int.MinValue : int.MaxValue;
        long q = n / 127;
        if (n < 0 && q * 127 != n) q--;
        return FixedPoint.Saturate(q);
    }
}

/// <summary>Reusable buffers, so a forward pass allocates nothing after warm-up.</summary>
public sealed class Scratch
{
    private sbyte[] _i8 = [];
    private int[] _i32 = [];
    private long[] _i64 = [];

    public Span<sbyte> Int8(int n) => (_i8.Length >= n ? _i8 : _i8 = new sbyte[n]).AsSpan(0, n);
    public Span<int> Int32(int n) => (_i32.Length >= n ? _i32 : _i32 = new int[n]).AsSpan(0, n);
    public Span<long> Long(int n) => (_i64.Length >= n ? _i64 : _i64 = new long[n]).AsSpan(0, n);

    /// <summary>Bytes the buffers hold now.</summary>
    public long Bytes => _i8.Length + 4L * _i32.Length + 8L * _i64.Length;
}
