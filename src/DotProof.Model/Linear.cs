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
/// floor((acc · scale · a + 127 · 2^47) / (127 · 2^48)), rounding half up, and clamped to int32;
/// |acc · scale · a| &lt; 2^31 · 2^62 · 2^31, so it fits in 128 bits.
/// </para>
/// <para>
/// Every row is quantized on its own, so a row's output does not depend on which other rows are in the batch:
/// running a prompt as one batch gives the same bits as running it one token at a time.
/// </para>
/// </remarks>
public static class Linear
{
    private static readonly Int128 Divisor = (Int128)127 << ExactQuant.ScaleBits;
    private static readonly Int128 Half = (Int128)127 << (ExactQuant.ScaleBits - 1);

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
            for (int j = 0; j < n; j++)
            {
                Int128 t = (Int128)acc[r * n + j] * w.Scales[j] * amax[r]; // |t| < 2^31 · 2^62 · 2^31
                y[r * n + j] = Rescale(t);
            }
        }
    }

    // floor((t + 127·2^47) / (127·2^48)), clamped to int32.
    private static int Rescale(Int128 t)
    {
        Int128 n = t + Half;
        Int128 q = n / Divisor;
        if (n < 0 && q * Divisor != n) q--;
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
