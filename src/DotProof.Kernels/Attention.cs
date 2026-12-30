using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.Wasm;
using System.Runtime.Intrinsics.X86;

namespace DotProof.Kernels;

/// <summary>
/// The two sums of an attention head: a score per position, q·k / sqrt(head size), and the output Σ p·v.
/// </summary>
/// <remarks>
/// <para>
/// Queries, keys, values, scores and outputs are Q16.16; probabilities are Q2.30, as <see cref="Softmax"/> gives them.
/// The head's keys and values are rows, one per position, back to back. Every sum is exact and is rounded
/// (half up) and clamped to int32 once, at the end, so every path gives the same bits. <see cref="IsaPath.Scalar"/>
/// is the reference: plain loops over 128-bit sums. The vector paths get the same exact sums in 64 bits, as follows.
/// </para>
/// <para>
/// <b>Scores.</b> One product can reach 2^62, so a 64-bit sum of them can overflow, but only for activations far
/// larger than a model produces. The vector loop adds the products modulo 2^64 and also tracks M, a bound on every
/// |k| it read. If M · Σ|q| &lt; 2^63, no sum can leave the int64 range, so the wrapped sums are the true ones.
/// Otherwise the scores are computed again with each key split as k = h·2^16 + l, 0 ≤ l &lt; 2^16: then |q·h| ≤ 2^46 and
/// |q·l| &lt; 2^47, so both sums over up to <see cref="SplitBlock"/> = 2^15 elements stay below 2^62, and longer
/// heads add blocks of that size in 128 bits.
/// </para>
/// <para>
/// <b>Outputs.</b> Probabilities are not negative, and <see cref="WeightedSum"/> requires them to add up to less than
/// 2^32. So |Σ p·v| ≤ (2^32 − 1)·2^31, and with the rounding term added it is still below 2^63: 64 bits always suffice,
/// for any number of positions. Softmax's probabilities add up to at most 2^30 + n/2, with n ≤ 2^24.
/// </para>
/// </remarks>
public static class Attention
{
    private const int SplitBlock = 1 << 15;

    // Outputs summed at a time. Their 64-bit sums live on the stack, so no buffer grows with the head or the thread count.
    private const int OutputBlock = 128;

    /// <summary>The factor <see cref="Scores"/> divides by the square root of the head size with: floor(2^32 / sqrt(headSize)).</summary>
    public static long InverseSqrtQ32(int headSize)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(headSize, 1);
        return (long)(ulong)RmsNorm.Sqrt((UInt128.One << 64) / (uint)headSize);
    }

    /// <summary>
    /// scores[t] = q·k_t × <paramref name="inverseSqrtQ32"/> / 2^48 rounded half up and clamped, where k_t is the
    /// q.Length elements of <paramref name="keys"/> from t × q.Length.
    /// </summary>
    /// <param name="inverseSqrtQ32">From <see cref="InverseSqrtQ32"/>; 0 to 2^32.</param>
    public static void Scores(IsaPath path, ReadOnlySpan<int> q, ReadOnlySpan<int> keys, long inverseSqrtQ32, Span<int> scores)
    {
        CheckRows(path, keys, q.Length, scores.Length, nameof(keys));
        ArgumentOutOfRangeException.ThrowIfNegative(inverseSqrtQ32);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(inverseSqrtQ32, 1L << 32);
        switch (path)
        {
            case IsaPath.Scalar: ScoresScalar(q, keys, inverseSqrtQ32, scores); break;
            case IsaPath.Avx2 or IsaPath.AvxVnni: ScoresVector<X86V256, Vector256<int>, Vector256<long>>(q, keys, inverseSqrtQ32, scores); break;
            case IsaPath.Avx512Vnni: ScoresVector<X86V512, Vector512<int>, Vector512<long>>(q, keys, inverseSqrtQ32, scores); break;
            case IsaPath.AdvSimd or IsaPath.ArmDot: ScoresVector<ArmV128, Vector128<int>, Vector128<long>>(q, keys, inverseSqrtQ32, scores); break;
            case IsaPath.PackedSimd: ScoresVector<WasmV128, Vector128<int>, Vector128<long>>(q, keys, inverseSqrtQ32, scores); break;
            default: throw new ArgumentOutOfRangeException(nameof(path));
        }
    }

    /// <summary>
    /// output[i] = Σ_t p[t] × v_t[i] / 2^30 rounded half up and clamped, where v_t is the output.Length elements of
    /// <paramref name="values"/> from t × output.Length.
    /// </summary>
    /// <param name="p">Q2.30, none negative, adding up to less than 2^32 (4.0).</param>
    public static void WeightedSum(IsaPath path, ReadOnlySpan<int> p, ReadOnlySpan<int> values, Span<int> output)
    {
        CheckRows(path, values, output.Length, p.Length, nameof(values));
        long total = 0;
        int signs = 0;
        foreach (int x in p) { total += x; signs |= x; }
        if (signs < 0 || total > uint.MaxValue) throw new ArgumentException("Probabilities must not be negative and must add up to less than 4.", nameof(p));
        switch (path)
        {
            case IsaPath.Scalar: WeightedSumScalar(p, values, output); break;
            case IsaPath.Avx2 or IsaPath.AvxVnni: WeightedSumVector<X86V256, Vector256<int>, Vector256<long>>(p, values, output); break;
            case IsaPath.Avx512Vnni: WeightedSumVector<X86V512, Vector512<int>, Vector512<long>>(p, values, output); break;
            case IsaPath.AdvSimd or IsaPath.ArmDot: WeightedSumVector<ArmV128, Vector128<int>, Vector128<long>>(p, values, output); break;
            case IsaPath.PackedSimd: WeightedSumVector<WasmV128, Vector128<int>, Vector128<long>>(p, values, output); break;
            default: throw new ArgumentOutOfRangeException(nameof(path));
        }
    }

    private static void CheckRows(IsaPath path, ReadOnlySpan<int> rows, int width, int count, string name)
    {
        if (!Int8MatMul.IsSupported(path)) throw new PlatformNotSupportedException($"{path} is not supported on this machine.");
        if (rows.Length < (long)count * width) throw new ArgumentException("Fewer rows than positions.", name);
    }

    private static void ScoresScalar(ReadOnlySpan<int> q, ReadOnlySpan<int> keys, long inverseSqrtQ32, Span<int> scores)
    {
        for (int t = 0; t < scores.Length; t++)
        {
            ReadOnlySpan<int> k = keys.Slice(t * q.Length, q.Length);
            Int128 dot = 0;
            for (int i = 0; i < q.Length; i++) dot += (long)q[i] * k[i]; // each ≤ 2^62
            // dot is Q32; dot / sqrt(head size) in Q16.16 is dot × floor(2^32 / sqrt(head size)) / 2^48.
            scores[t] = FixedPoint.Saturate(FixedPoint.RoundShift(dot * inverseSqrtQ32, 48));
        }
    }

    private static void WeightedSumScalar(ReadOnlySpan<int> p, ReadOnlySpan<int> values, Span<int> output)
    {
        for (int i = 0; i < output.Length; i++)
        {
            Int128 sum = 0;
            for (int t = 0; t < p.Length; t++) sum += (long)p[t] * values[t * output.Length + i];
            output[i] = FixedPoint.Saturate(FixedPoint.RoundShift(sum, FixedPoint.ProbFracBits));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ScoresVector<TV, TInt, TLong>(ReadOnlySpan<int> q, ReadOnlySpan<int> keys, long inverseSqrtQ32, Span<int> scores)
        where TV : struct, IVector<TInt, TLong> where TInt : struct where TLong : struct
    {
        int n = q.Length, vlen = n & ~(TV.Count - 1);
        ulong absQ = 0;
        foreach (int x in q) absQ += (ulong)Math.Abs((long)x);
        ref int rq = ref MemoryMarshal.GetReference(q);
        ref int rk = ref MemoryMarshal.GetReference(keys);

        TInt bits = default; // the OR of every key's magnitude bits: below 2^31, and no less than |k| − 1 for any k
        int tailBits = 0;
        for (int t = 0; t < scores.Length; t++)
        {
            ref int k = ref Unsafe.Add(ref rk, (nint)t * n);
            TLong a = default, b = default;
            for (int i = 0; i < vlen; i += TV.Count)
            {
                TInt x = TV.Load(ref rq, i), y = TV.Load(ref k, i);
                a = TV.MultiplyAddHalf0(a, x, y);
                b = TV.MultiplyAddHalf1(b, x, y);
                bits = TV.OrMagnitude(bits, y);
            }
            long dot = TV.Sum(a, b);
            for (int i = vlen; i < n; i++)
            {
                int y = Unsafe.Add(ref k, i);
                dot = unchecked(dot + (long)Unsafe.Add(ref rq, i) * y);
                tailBits |= y ^ (y >> 31);
            }
            scores[t] = Score(dot, inverseSqrtQ32);
        }

        ulong bound = (ulong)(uint)(TV.Or(bits) | tailBits) + 1; // ≥ |k| for every key, ≤ 2^31
        if ((UInt128)absQ * bound < 1UL << 63) return;

        for (int t = 0; t < scores.Length; t++)
        {
            ref int k = ref Unsafe.Add(ref rk, (nint)t * n);
            Int128 dot = 0;
            for (int start = 0; start < n; start += SplitBlock)
            {
                dot += SplitDot<TV, TInt, TLong>(ref Unsafe.Add(ref rq, start), ref Unsafe.Add(ref k, start), Math.Min(SplitBlock, n - start));
            }
            scores[t] = FixedPoint.Saturate(FixedPoint.RoundShift(dot * inverseSqrtQ32, 48));
        }
    }

    // dot × inverseSqrtQ32 / 2^48, rounded half up and clamped.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Score(long dot, long inverseSqrtQ32) =>
        FixedPoint.Saturate(FixedPoint.RoundShift(Math.BigMul(dot, inverseSqrtQ32), 48));

    // Σ a·b for up to SplitBlock elements of any size, with b split into a signed high and an unsigned low half.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static Int128 SplitDot<TV, TInt, TLong>(ref int a, ref int b, int n)
        where TV : struct, IVector<TInt, TLong> where TInt : struct where TLong : struct
    {
        Debug.Assert(n <= SplitBlock);
        TLong h0 = default, h1 = default, l0 = default, l1 = default;
        int i = 0;
        for (; i <= n - TV.Count; i += TV.Count)
        {
            TInt x = TV.Load(ref a, i), y = TV.Load(ref b, i);
            TInt h = TV.High16(y), l = TV.Low16(y);
            h0 = TV.MultiplyAddHalf0(h0, x, h);
            h1 = TV.MultiplyAddHalf1(h1, x, h);
            l0 = TV.MultiplyAddHalf0(l0, x, l);
            l1 = TV.MultiplyAddHalf1(l1, x, l);
        }
        long high = TV.Sum(h0, h1), low = TV.Sum(l0, l1);
        for (; i < n; i++)
        {
            long x = Unsafe.Add(ref a, i);
            int y = Unsafe.Add(ref b, i);
            high += x * (y >> 16);
            low += x * (y & 0xFFFF);
        }
        return ((Int128)high << 16) + low;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void WeightedSumVector<TV, TInt, TLong>(ReadOnlySpan<int> p, ReadOnlySpan<int> values, Span<int> output)
        where TV : struct, IVector<TInt, TLong> where TInt : struct where TLong : struct
    {
        int half = TV.Count / 2, width = output.Length;
        Span<long> sums = stackalloc long[OutputBlock];
        ref long s = ref MemoryMarshal.GetReference(sums);
        ref int rv = ref MemoryMarshal.GetReference(values);
        ref int rp = ref MemoryMarshal.GetReference(p);
        for (int start = 0; start < output.Length; start += OutputBlock)
        {
            int n = Math.Min(OutputBlock, output.Length - start), vlen = n & ~(half - 1);
            sums.Clear();
            int t = 0;
            // Four positions per pass, so each sum is loaded and stored once for four products.
            for (; t <= p.Length - 4; t += 4)
            {
                ref int v0 = ref Unsafe.Add(ref rv, (nint)t * width + start);
                ref int v1 = ref Unsafe.Add(ref v0, width);
                ref int v2 = ref Unsafe.Add(ref v1, width);
                ref int v3 = ref Unsafe.Add(ref v2, width);
                int p0 = Unsafe.Add(ref rp, t), p1 = Unsafe.Add(ref rp, t + 1), p2 = Unsafe.Add(ref rp, t + 2), p3 = Unsafe.Add(ref rp, t + 3);
                TInt w0 = TV.Repeat(p0), w1 = TV.Repeat(p1), w2 = TV.Repeat(p2), w3 = TV.Repeat(p3);
                for (int i = 0; i < vlen; i += half)
                {
                    TLong acc = TV.LoadSums(ref s, i);
                    acc = TV.MultiplyAddWidened(acc, w0, ref v0, i);
                    acc = TV.MultiplyAddWidened(acc, w1, ref v1, i);
                    acc = TV.MultiplyAddWidened(acc, w2, ref v2, i);
                    acc = TV.MultiplyAddWidened(acc, w3, ref v3, i);
                    TV.StoreSums(acc, ref s, i);
                }
                for (int i = vlen; i < n; i++)
                    Unsafe.Add(ref s, i) += (long)p0 * Unsafe.Add(ref v0, i) + (long)p1 * Unsafe.Add(ref v1, i) + (long)p2 * Unsafe.Add(ref v2, i) + (long)p3 * Unsafe.Add(ref v3, i);
            }
            for (; t < p.Length; t++)
            {
                ref int v = ref Unsafe.Add(ref rv, (nint)t * width + start);
                int p0 = Unsafe.Add(ref rp, t);
                TInt w = TV.Repeat(p0);
                for (int i = 0; i < vlen; i += half) TV.StoreSums(TV.MultiplyAddWidened(TV.LoadSums(ref s, i), w, ref v, i), ref s, i);
                for (int i = vlen; i < n; i++) Unsafe.Add(ref s, i) += (long)p0 * Unsafe.Add(ref v, i);
            }
            for (int i = 0; i < n; i++) output[start + i] = FixedPoint.Saturate(FixedPoint.RoundShift(sums[i], FixedPoint.ProbFracBits));
        }
    }

    // One vector width: Count int32 lanes in TInt, half as many int64 lanes in TLong. All sums wrap.
    private interface IVector<TInt, TLong>
    {
        static abstract int Count { get; }
        static abstract TInt Load(ref int p, int i);
        static abstract TInt Repeat(int value);

        // sum + x·y for one half of the lanes; the two methods together cover every lane once. Which half is which doesn't matter.
        static abstract TLong MultiplyAddHalf0(TLong sum, TInt x, TInt y);
        static abstract TLong MultiplyAddHalf1(TLong sum, TInt x, TInt y);

        // sum + x·p[i..], in order, over Count / 2 elements. Every lane of x holds the same value.
        static abstract TLong MultiplyAddWidened(TLong sum, TInt x, ref int p, int i);
        static abstract TLong LoadSums(ref long p, int i);
        static abstract void StoreSums(TLong sums, ref long p, int i);
        static abstract long Sum(TLong a, TLong b);

        // bits | (y ≥ 0 ? y : −y − 1), and the OR of every lane.
        static abstract TInt OrMagnitude(TInt bits, TInt y);
        static abstract int Or(TInt bits);

        static abstract TInt High16(TInt y); // floor(y / 2^16)
        static abstract TInt Low16(TInt y);  // y mod 2^16, not negative
    }

    // vpmuldq multiplies the even int32 lanes into int64; shifting both inputs right by 32 bits brings the odd ones down.
    private readonly struct X86V256 : IVector<Vector256<int>, Vector256<long>>
    {
        public static int Count => 8;
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector256<int> Load(ref int p, int i) => Vector256.LoadUnsafe(ref p, (nuint)i);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector256<int> Repeat(int value) => Vector256.Create(value);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector256<long> MultiplyAddHalf0(Vector256<long> sum, Vector256<int> x, Vector256<int> y) => sum + Avx2.Multiply(x, y);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<long> MultiplyAddHalf1(Vector256<long> sum, Vector256<int> x, Vector256<int> y) =>
            sum + Avx2.Multiply(Avx2.ShiftRightLogical(x.AsInt64(), 32).AsInt32(), Avx2.ShiftRightLogical(y.AsInt64(), 32).AsInt32());
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<long> MultiplyAddWidened(Vector256<long> sum, Vector256<int> x, ref int p, int i) =>
            sum + Avx2.Multiply(x, Avx2.ConvertToVector256Int64(Vector128.LoadUnsafe(ref p, (nuint)i)).AsInt32());
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector256<long> LoadSums(ref long p, int i) => Vector256.LoadUnsafe(ref p, (nuint)i);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static void StoreSums(Vector256<long> sums, ref long p, int i) => sums.StoreUnsafe(ref p, (nuint)i);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static long Sum(Vector256<long> a, Vector256<long> b) => Vector256.Sum(a + b);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector256<int> OrMagnitude(Vector256<int> bits, Vector256<int> y) => bits | (y ^ (y >> 31));
        public static int Or(Vector256<int> bits) => V128.Or(bits.GetLower() | bits.GetUpper());
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector256<int> High16(Vector256<int> y) => y >> 16;
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector256<int> Low16(Vector256<int> y) => y & Vector256.Create(0xFFFF);
    }

    private readonly struct X86V512 : IVector<Vector512<int>, Vector512<long>>
    {
        public static int Count => 16;
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector512<int> Load(ref int p, int i) => Vector512.LoadUnsafe(ref p, (nuint)i);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector512<int> Repeat(int value) => Vector512.Create(value);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector512<long> MultiplyAddHalf0(Vector512<long> sum, Vector512<int> x, Vector512<int> y) => sum + Avx512F.Multiply(x, y);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<long> MultiplyAddHalf1(Vector512<long> sum, Vector512<int> x, Vector512<int> y) =>
            sum + Avx512F.Multiply(Avx512F.ShiftRightLogical(x.AsInt64(), 32).AsInt32(), Avx512F.ShiftRightLogical(y.AsInt64(), 32).AsInt32());
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<long> MultiplyAddWidened(Vector512<long> sum, Vector512<int> x, ref int p, int i) =>
            sum + Avx512F.Multiply(x, Avx512F.ConvertToVector512Int64(Vector256.LoadUnsafe(ref p, (nuint)i)).AsInt32());
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector512<long> LoadSums(ref long p, int i) => Vector512.LoadUnsafe(ref p, (nuint)i);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static void StoreSums(Vector512<long> sums, ref long p, int i) => sums.StoreUnsafe(ref p, (nuint)i);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static long Sum(Vector512<long> a, Vector512<long> b) => Vector512.Sum(a + b);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector512<int> OrMagnitude(Vector512<int> bits, Vector512<int> y) => bits | (y ^ (y >> 31));
        public static int Or(Vector512<int> bits) => X86V256.Or(bits.GetLower() | bits.GetUpper());
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector512<int> High16(Vector512<int> y) => y >> 16;
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector512<int> Low16(Vector512<int> y) => y & Vector512.Create(0xFFFF);
    }

    // smlal and smlal2 multiply the lower and upper two int32 lanes into int64 and add.
    private readonly struct ArmV128 : IVector<Vector128<int>, Vector128<long>>
    {
        public static int Count => 4;
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector128<int> Load(ref int p, int i) => Vector128.LoadUnsafe(ref p, (nuint)i);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector128<int> Repeat(int value) => Vector128.Create(value);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<long> MultiplyAddHalf0(Vector128<long> sum, Vector128<int> x, Vector128<int> y) => AdvSimd.MultiplyWideningLowerAndAdd(sum, x.GetLower(), y.GetLower());
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<long> MultiplyAddHalf1(Vector128<long> sum, Vector128<int> x, Vector128<int> y) => AdvSimd.MultiplyWideningUpperAndAdd(sum, x, y);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<long> MultiplyAddWidened(Vector128<long> sum, Vector128<int> x, ref int p, int i) =>
            AdvSimd.MultiplyWideningLowerAndAdd(sum, x.GetLower(), Vector64.LoadUnsafe(ref p, (nuint)i));
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector128<long> LoadSums(ref long p, int i) => Vector128.LoadUnsafe(ref p, (nuint)i);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static void StoreSums(Vector128<long> sums, ref long p, int i) => sums.StoreUnsafe(ref p, (nuint)i);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static long Sum(Vector128<long> a, Vector128<long> b) => Vector128.Sum(a + b);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector128<int> OrMagnitude(Vector128<int> bits, Vector128<int> y) => V128.OrMagnitude(bits, y);
        public static int Or(Vector128<int> bits) => V128.Or(bits);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector128<int> High16(Vector128<int> y) => y >> 16;
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector128<int> Low16(Vector128<int> y) => y & Vector128.Create(0xFFFF);
    }

    // i64x2.extmul_low_i32x4_s and its high twin.
    private readonly struct WasmV128 : IVector<Vector128<int>, Vector128<long>>
    {
        public static int Count => 4;
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector128<int> Load(ref int p, int i) => Vector128.LoadUnsafe(ref p, (nuint)i);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector128<int> Repeat(int value) => Vector128.Create(value);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<long> MultiplyAddHalf0(Vector128<long> sum, Vector128<int> x, Vector128<int> y) => PackedSimd.Add(sum, PackedSimd.MultiplyWideningLower(x, y));
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<long> MultiplyAddHalf1(Vector128<long> sum, Vector128<int> x, Vector128<int> y) => PackedSimd.Add(sum, PackedSimd.MultiplyWideningUpper(x, y));
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<long> MultiplyAddWidened(Vector128<long> sum, Vector128<int> x, ref int p, int i) =>
            PackedSimd.Add(sum, PackedSimd.MultiplyWideningLower(x, Vector128.CreateScalarUnsafe(Unsafe.ReadUnaligned<long>(ref Unsafe.As<int, byte>(ref Unsafe.Add(ref p, i)))).AsInt32()));
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector128<long> LoadSums(ref long p, int i) => Vector128.LoadUnsafe(ref p, (nuint)i);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static void StoreSums(Vector128<long> sums, ref long p, int i) => sums.StoreUnsafe(ref p, (nuint)i);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static long Sum(Vector128<long> a, Vector128<long> b) => Vector128.Sum(a + b);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector128<int> OrMagnitude(Vector128<int> bits, Vector128<int> y) => V128.OrMagnitude(bits, y);
        public static int Or(Vector128<int> bits) => V128.Or(bits);
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector128<int> High16(Vector128<int> y) => y >> 16;
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector128<int> Low16(Vector128<int> y) => y & Vector128.Create(0xFFFF);
    }

    private static class V128
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)] public static Vector128<int> OrMagnitude(Vector128<int> bits, Vector128<int> y) => bits | (y ^ (y >> 31));
        public static int Or(Vector128<int> bits) => bits[0] | bits[1] | bits[2] | bits[3];
    }
}
