using System.Runtime.CompilerServices;
using DotProof.Kernels;

namespace DotProof.Model;

/// <summary>
/// y = W·x for a batch of Q16.16 rows, through the int8 matrix multiply.
/// </summary>
/// <remarks>
/// <para>
/// Each input row is quantized on the fly: with a = max|x| (raw), x_q = round(127·x / a), half away from zero,
/// so x ≈ x_q · a / (127 · 2^16). The int8 multiply gives the exact acc = Σ w_q · x_q, and the output is
/// y = acc · s_w · a / 127 in Q16.16, where s_w = scale / 2^48 is the weight row's scale. That is computed as
/// floor((acc · scale · a + 127 · 2^47) / (127 · 2^48)), rounding half up, and clamped to int32 (see <see cref="Rescale"/>).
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
