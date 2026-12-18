using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.Wasm;
using System.Runtime.Intrinsics.X86;

namespace DotProof.Kernels;

/// <summary>
/// The instruction-set paths an int8 kernel can run on. Every path must produce
/// bit-identical results; <see cref="Scalar"/> is the reference.
/// </summary>
public enum IsaPath
{
    /// <summary>Portable reference implementation.</summary>
    Scalar,
    /// <summary>x86 AVX2: sign-extend to int16, then vpmaddwd into int32.</summary>
    Avx2,
    /// <summary>x86 AVX-VNNI (256-bit vpdpbusd) with a +128 offset and correction.</summary>
    AvxVnni,
    /// <summary>Arm64 AdvSimd: widening multiply to int16, pairwise widening add to int32.</summary>
    AdvSimd,
    /// <summary>Arm64 dot-product extension (sdot).</summary>
    ArmDot,
    /// <summary>
    /// x86 AVX-512 VNNI (512-bit vpdpbusd) with the same +128 offset and correction as <see cref="AvxVnni"/>.
    /// Needs .NET 11 or later (AvxVnni.V512); on older runtimes it is never supported.
    /// </summary>
    Avx512Vnni,
    /// <summary>
    /// WebAssembly SIMD128 (.NET's PackedSimd): sign-extend to int16, then i32x4.dot_i16x8_s into int32.
    /// Runs only when .NET itself runs on WebAssembly with SIMD enabled (the default for browser-wasm).
    /// </summary>
    PackedSimd,
}

/// <summary>
/// Integer-only matrix multiply: C[M,N] = A[M,K] x B[K,N], with int8 inputs and int32 outputs.
/// B is passed transposed (N rows of K) so each output is a dot product of two contiguous rows.
/// </summary>
/// <remarks>
/// Integer addition is associative, so the result does not depend on vector width or
/// reduction order, as long as the true result fits in int32. The bound is
/// |a·b| ≤ K × 128 × 128, which stays under 2^31 for K ≤ <see cref="MaxK"/>.
/// Intermediate sums may wrap (the VNNI path does), but the final value is exact because
/// two's-complement arithmetic is exact modulo 2^32 and the true result is in range.
/// <para>
/// The same argument covers blocking and threads. The vector paths split K into blocks and
/// C into tiles, and may hand tiles to several threads, but every output is still the exact sum
/// of its K products modulo 2^32. So the result is the same for any block size, tile order and
/// thread count, and does not depend on how threads are scheduled.
/// </para>
/// </remarks>
public static class Int8MatMul
{
    /// <summary>Largest K for which every int32 dot product is exact.</summary>
    public const int MaxK = 131_071;

    // Blocking. A tile reads 2 rows of A and 4 rows of Bᵀ, KBlock bytes each (24 KiB), so it stays in L1.
    // A work item is up to RowBlock rows by ColBlock columns of C; its KBlock-wide slice of Bᵀ
    // (ColBlock × KBlock = 1 MiB) is reused by every row pair and stays in L2.
    // These sizes only affect speed, never the result.
    private const int KBlock = 4096;   // multiple of every path's vector step (64 at most)
    private const int RowBlock = 64;   // even
    private const int ColBlock = 256;  // multiple of 4

    // Smallest amount of work (multiply-adds) worth handing to another thread.
    private const long MinWorkPerThread = 1L << 21;

    /// <summary>True if <paramref name="path"/> can run on this machine.</summary>
    public static bool IsSupported(IsaPath path) => path switch
    {
        IsaPath.Scalar => true,
        IsaPath.Avx2 => System.Runtime.Intrinsics.X86.Avx2.IsSupported,
        IsaPath.AvxVnni => System.Runtime.Intrinsics.X86.AvxVnni.IsSupported,
        IsaPath.AdvSimd => System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported,
        IsaPath.ArmDot => Dp.IsSupported,
        IsaPath.Avx512Vnni => Avx512VnniSupported,
        IsaPath.PackedSimd => System.Runtime.Intrinsics.Wasm.PackedSimd.IsSupported,
        _ => false,
    };

#if NET11_0_OR_GREATER
    private static bool Avx512VnniSupported => System.Runtime.Intrinsics.X86.AvxVnni.V512.IsSupported;
#else
    private static bool Avx512VnniSupported => false;
#endif

    /// <summary>All paths that can run on this machine.</summary>
    public static IReadOnlyList<IsaPath> SupportedPaths() =>
        Enum.GetValues<IsaPath>().Where(IsSupported).ToArray();

    /// <summary>Computes C = A × Bᵀ on the given path, on the calling thread.</summary>
    /// <param name="a">A, M rows of K, row-major.</param>
    /// <param name="bT">B transposed, N rows of K, row-major.</param>
    /// <param name="c">C, M rows of N, row-major.</param>
    public static void Multiply(IsaPath path, ReadOnlySpan<sbyte> a, ReadOnlySpan<sbyte> bT, Span<int> c, int m, int n, int k) =>
        Multiply(path, a, bT, c, m, n, k, maxThreads: 1);

    /// <summary>
    /// Computes C = A × Bᵀ on the given path, using up to <paramref name="maxThreads"/> threads
    /// (the calling thread plus thread-pool threads). The result is bit-identical for every thread count.
    /// </summary>
    /// <param name="a">A, M rows of K, row-major.</param>
    /// <param name="bT">B transposed, N rows of K, row-major.</param>
    /// <param name="c">C, M rows of N, row-major.</param>
    /// <param name="maxThreads">
    /// Upper bound on threads; 1 runs on the calling thread only. Small multiplies use fewer threads
    /// than this, because splitting them costs more than it saves. <see cref="Environment.ProcessorCount"/>
    /// is a reasonable value for one large multiply. <see cref="IsaPath.Scalar"/> is the reference and
    /// always runs its plain loop on the calling thread.
    /// </param>
    public static void Multiply(IsaPath path, ReadOnlySpan<sbyte> a, ReadOnlySpan<sbyte> bT, Span<int> c, int m, int n, int k, int maxThreads)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(m);
        ArgumentOutOfRangeException.ThrowIfNegative(n);
        ArgumentOutOfRangeException.ThrowIfNegative(k);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(k, MaxK);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxThreads, 1);
        if (a.Length < (long)m * k) throw new ArgumentException("A is smaller than M×K.", nameof(a));
        if (bT.Length < (long)n * k) throw new ArgumentException("Bᵀ is smaller than N×K.", nameof(bT));
        if (c.Length < (long)m * n) throw new ArgumentException("C is smaller than M×N.", nameof(c));
        if (!IsSupported(path)) throw new PlatformNotSupportedException($"{path} is not supported on this machine.");

        switch (path)
        {
            case IsaPath.Scalar: MultiplyScalar(a, bT, c, m, n, k); break;
            case IsaPath.Avx2: MultiplyTiled<Avx2Kernel>(a, bT, c, m, n, k, maxThreads); break;
            case IsaPath.AvxVnni: MultiplyTiled<AvxVnniKernel>(a, bT, c, m, n, k, maxThreads); break;
            case IsaPath.AdvSimd: MultiplyTiled<AdvSimdKernel>(a, bT, c, m, n, k, maxThreads); break;
            case IsaPath.ArmDot: MultiplyTiled<ArmDotKernel>(a, bT, c, m, n, k, maxThreads); break;
            case IsaPath.PackedSimd: MultiplyTiled<PackedSimdKernel>(a, bT, c, m, n, k, maxThreads); break;
#if NET11_0_OR_GREATER
            case IsaPath.Avx512Vnni: MultiplyTiled<Avx512VnniKernel>(a, bT, c, m, n, k, maxThreads); break;
#endif
            default: throw new ArgumentOutOfRangeException(nameof(path));
        }
    }

    /// <summary>Exact int32 dot product of two int8 vectors of equal length on the given path.</summary>
    public static int Dot(IsaPath path, ReadOnlySpan<sbyte> x, ReadOnlySpan<sbyte> y)
    {
        if (x.Length != y.Length) throw new ArgumentException("Vectors differ in length.");
        if (x.Length > MaxK) throw new ArgumentOutOfRangeException(nameof(x), $"Length exceeds {MaxK}.");
        if (!IsSupported(path)) throw new PlatformNotSupportedException($"{path} is not supported on this machine.");
        return path switch
        {
            IsaPath.Scalar => DotScalar(x, y, 0, 0),
            IsaPath.Avx2 => DotVector<Avx2Kernel>(x, y),
            IsaPath.AvxVnni => DotVector<AvxVnniKernel>(x, y),
            IsaPath.AdvSimd => DotVector<AdvSimdKernel>(x, y),
            IsaPath.ArmDot => DotVector<ArmDotKernel>(x, y),
            IsaPath.PackedSimd => DotVector<PackedSimdKernel>(x, y),
#if NET11_0_OR_GREATER
            IsaPath.Avx512Vnni => DotVector<Avx512VnniKernel>(x, y),
#endif
            _ => throw new ArgumentOutOfRangeException(nameof(path)),
        };
    }

    // The reference: one plain dot product per output.
    private static void MultiplyScalar(ReadOnlySpan<sbyte> a, ReadOnlySpan<sbyte> bT, Span<int> c, int m, int n, int k)
    {
        for (int i = 0; i < m; i++)
        {
            ReadOnlySpan<sbyte> row = a.Slice(i * k, k);
            for (int j = 0; j < n; j++)
            {
                c[i * n + j] = DotScalar(row, bT.Slice(j * k, k), 0, 0);
            }
        }
    }

    private static int DotScalar(ReadOnlySpan<sbyte> x, ReadOnlySpan<sbyte> y, int start, int acc)
    {
        for (int i = start; i < x.Length; i++)
        {
            acc = unchecked(acc + x[i] * y[i]);
        }
        return acc;
    }

    private static int DotVector<TK>(ReadOnlySpan<sbyte> x, ReadOnlySpan<sbyte> y) where TK : struct, ITileKernel
    {
        ref sbyte px = ref MemoryMarshal.GetReference(x);
        int vlen = VectorLength<TK>(x.Length);
        int vectorPart = unchecked(TK.Dot(ref px, ref MemoryMarshal.GetReference(y), vlen) - TK.Correction(ref px, vlen));
        return DotScalar(x, y, vlen, vectorPart);
    }

    // Splits C into work items of up to RowBlock × ColBlock outputs and runs them on up to maxThreads
    // threads. Each output belongs to exactly one work item, which computes it completely, so the
    // result does not depend on how many threads there are or in which order the items run.
    private static unsafe void MultiplyTiled<TK>(ReadOnlySpan<sbyte> a, ReadOnlySpan<sbyte> bT, Span<int> c, int m, int n, int k, int maxThreads)
        where TK : struct, ITileKernel
    {
        if (m == 0 || n == 0) return;

        long work = (long)m * n * Math.Max(k, 1);
        int threads = (int)Math.Clamp(work / MinWorkPerThread, 1, maxThreads);
        int rows = Math.Min(RowBlock, m);
        int cols = Math.Min(ColBlock, n);
        if (threads > 1)
        {
            // Aim for several items per thread so uneven items still balance; keep tiles whole.
            while (Items(m, n, rows, cols) < 4L * threads && cols > 16) cols = Math.Max(16, (cols / 2) & ~3);
            while (Items(m, n, rows, cols) < 4L * threads && rows > 2) rows = Math.Max(2, (rows / 2) & ~1);
            threads = (int)Math.Min(threads, Items(m, n, rows, cols));
        }

        int rowItems = (m + rows - 1) / rows;
        int colItems = (n + cols - 1) / cols;
        if (threads == 1)
        {
            // Column panels outside, so a panel of Bᵀ is reused by every row block while it is in cache.
            for (int cj = 0; cj < colItems; cj++)
                for (int ri = 0; ri < rowItems; ri++)
                    MultiplyBlock<TK>(a, bT, c, n, k, ri * rows, Math.Min(m, ri * rows + rows), cj * cols, Math.Min(n, cj * cols + cols));
            return;
        }

        fixed (sbyte* pa = a)
        fixed (sbyte* pb = bT)
        fixed (int* pc = c)
        {
            nint aPtr = (nint)pa, bPtr = (nint)pb, cPtr = (nint)pc;
            int aLen = a.Length, bLen = bT.Length, cLen = c.Length;
            Parallel.For(0, rowItems * colItems, new ParallelOptions { MaxDegreeOfParallelism = threads }, item =>
            {
                int ri = item % rowItems, cj = item / rowItems;
                MultiplyBlock<TK>(
                    new ReadOnlySpan<sbyte>((void*)aPtr, aLen), new ReadOnlySpan<sbyte>((void*)bPtr, bLen), new Span<int>((void*)cPtr, cLen),
                    n, k, ri * rows, Math.Min(m, ri * rows + rows), cj * cols, Math.Min(n, cj * cols + cols));
            });
        }
    }

    // The part of K the vector methods cover; the rest is added by the scalar loop. Most kernels cover K
    // rounded down to a multiple of Step. A kernel that handles tails covers all of K once K is at least
    // one step, because its last step may reach back into bytes of the same row (see ITileKernel).
    private static int VectorLength<TK>(int k) where TK : struct, ITileKernel =>
        TK.HandlesTail ? (k >= TK.Step ? k : 0) : k & ~(TK.Step - 1);

    private static long Items(int m, int n, int rows, int cols) => (long)((m + rows - 1) / rows) * ((n + cols - 1) / cols);

    // Computes rows [i0, i1) × columns [j0, j1) of C completely.
    // The vector part of K (see VectorLength) is done in KBlock slices: the first
    // slice stores into C and later slices add to it. Tiles are 2 rows × 4 columns; a leftover row
    // uses 1 × 4 tiles and leftover columns use single dot products. Then each output gets the
    // kernel's per-row correction (VNNI only) and the scalar tail. All sums wrap, and the final
    // value is exact (see the class remarks).
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MultiplyBlock<TK>(ReadOnlySpan<sbyte> a, ReadOnlySpan<sbyte> bT, Span<int> c, int n, int k, int i0, int i1, int j0, int j1)
        where TK : struct, ITileKernel
    {
        int vlen = VectorLength<TK>(k);
        ref sbyte ra = ref MemoryMarshal.GetReference(a);
        ref sbyte rb = ref MemoryMarshal.GetReference(bT);
        ref int rc = ref MemoryMarshal.GetReference(c);
        int j4 = j0 + ((j1 - j0) & ~3);
        Span<int> t = stackalloc int[8];
        ref int rt = ref MemoryMarshal.GetReference(t);

        // K blocks let a slice of Bᵀ be reused by several row pairs while it is in cache. With one row
        // there is nothing to reuse, and splitting K only adds passes over C.
        int kBlock = i1 - i0 > 1 ? KBlock : Math.Max(vlen, 1);
        for (int kb = 0; kb < vlen; kb += kBlock)
        {
            int len = Math.Min(kBlock, vlen - kb);
            bool first = kb == 0;
            int i = i0;
            for (; i + 2 <= i1; i += 2)
            {
                ref sbyte a0 = ref Unsafe.Add(ref ra, (nint)i * k + kb);
                ref sbyte a1 = ref Unsafe.Add(ref a0, (nint)k);
                ref int c0 = ref Unsafe.Add(ref rc, (nint)i * n);
                ref int c1 = ref Unsafe.Add(ref c0, (nint)n);
                for (int j = j0; j < j4; j += 4)
                {
                    TK.Tile2x4(ref a0, ref a1, ref Unsafe.Add(ref rb, (nint)j * k + kb), k, len, ref rt);
                    for (int q = 0; q < 4; q++)
                    {
                        Put(ref Unsafe.Add(ref c0, j + q), Unsafe.Add(ref rt, q), first);
                        Put(ref Unsafe.Add(ref c1, j + q), Unsafe.Add(ref rt, 4 + q), first);
                    }
                }
                for (int j = j4; j < j1; j++)
                {
                    ref sbyte b = ref Unsafe.Add(ref rb, (nint)j * k + kb);
                    Put(ref Unsafe.Add(ref c0, j), TK.Dot(ref a0, ref b, len), first);
                    Put(ref Unsafe.Add(ref c1, j), TK.Dot(ref a1, ref b, len), first);
                }
            }
            if (i < i1)
            {
                ref sbyte a0 = ref Unsafe.Add(ref ra, (nint)i * k + kb);
                ref int c0 = ref Unsafe.Add(ref rc, (nint)i * n);
                for (int j = j0; j < j4; j += 4)
                {
                    TK.Tile1x4(ref a0, ref Unsafe.Add(ref rb, (nint)j * k + kb), k, len, ref rt);
                    for (int q = 0; q < 4; q++) Put(ref Unsafe.Add(ref c0, j + q), Unsafe.Add(ref rt, q), first);
                }
                for (int j = j4; j < j1; j++)
                {
                    Put(ref Unsafe.Add(ref c0, j), TK.Dot(ref a0, ref Unsafe.Add(ref rb, (nint)j * k + kb), len), first);
                }
            }
        }

        for (int i = i0; i < i1; i++)
        {
            ReadOnlySpan<sbyte> row = a.Slice(i * k, k);
            int correction = TK.Correction(ref MemoryMarshal.GetReference(row), vlen);
            Span<int> cRow = c.Slice(i * n, n);
            for (int j = j0; j < j1; j++)
            {
                int vectorPart = vlen == 0 ? 0 : cRow[j];
                cRow[j] = DotScalar(row, bT.Slice(j * k, k), vlen, unchecked(vectorPart - correction));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Put(ref int dst, int value, bool first) => dst = first ? value : unchecked(dst + value);

    // One vector path. Every method covers len elements, a multiple of Step unless HandlesTail is true,
    // and its sums may wrap.
    // The loop methods are marked AggressiveOptimization so they are compiled fully optimized on first
    // use; otherwise a short run spends most of its time in the unoptimized first-tier code.
    // Dot and the tiles may return a biased sum; Correction(a row of A) is subtracted from each
    // output once, over the whole vector part of K.
    private interface ITileKernel
    {
        // Bytes consumed per vector step. A power of two that divides KBlock.
        static abstract int Step { get; }

        // True if the methods also take a len that is not a multiple of Step. They then finish with one
        // step over the Step bytes that end at element len, with the bytes of A they already counted set
        // to zero, so they read up to Step - 1 bytes before the start of each row slice. The driver only
        // passes such a len for the last slice of a row, where kb + len = K ≥ Step, so those bytes are
        // earlier bytes of the same row.
        static abstract bool HandlesTail { get; }

        // Σ x[i] × y[i] over len elements (biased for VNNI).
        static abstract int Dot(ref sbyte x, ref sbyte y, int len);

        // Writes 8 sums to t: t[r × 4 + q] = Σ a_r[i] × b_q[i], where b_q starts at b + q × ldb.
        static abstract void Tile2x4(ref sbyte a0, ref sbyte a1, ref sbyte b, nint ldb, int len, ref int t);

        // Writes 4 sums to t: t[q] = Σ a0[i] × b_q[i].
        static abstract void Tile1x4(ref sbyte a0, ref sbyte b, nint ldb, int len, ref int t);

        // Amount by which Dot and the tiles overstate each output for this row of A, over len elements.
        static abstract int Correction(ref sbyte a, int len);
    }

    // AVX2 has no int8 x int8 multiply. vpmaddubsw is u8 x s8 and saturates at int16, so it is
    // not used. Instead each 16-byte block is sign-extended to int16 and vpmaddwd adds adjacent
    // int16 products into int32. With int8 inputs a pair sums to at most 2 x 16384, so it never saturates.
    // The sign extension is the bottleneck, so the tiles extend each row once and use it 2 or 4 times.
    private readonly struct Avx2Kernel : ITileKernel
    {
        public static int Step => 16;
        public static bool HandlesTail => false;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<short> Load(ref sbyte p, int i) =>
            System.Runtime.Intrinsics.X86.Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref p, (nuint)i));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<int> Mad(Vector256<int> acc, Vector256<short> x, Vector256<short> y) =>
            System.Runtime.Intrinsics.X86.Avx2.Add(acc, System.Runtime.Intrinsics.X86.Avx2.MultiplyAddAdjacent(x, y));

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static int Dot(ref sbyte x, ref sbyte y, int len)
        {
            Vector256<int> acc = Vector256<int>.Zero;
            for (int i = 0; i < len; i += 16) acc = Mad(acc, Load(ref x, i), Load(ref y, i));
            return Vector256.Sum(acc);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Tile2x4(ref sbyte a0, ref sbyte a1, ref sbyte b, nint ldb, int len, ref int t)
        {
            ref sbyte b1 = ref Unsafe.Add(ref b, ldb);
            ref sbyte b2 = ref Unsafe.Add(ref b1, ldb);
            ref sbyte b3 = ref Unsafe.Add(ref b2, ldb);
            Vector256<int> c00 = default, c01 = default, c02 = default, c03 = default;
            Vector256<int> c10 = default, c11 = default, c12 = default, c13 = default;
            for (int i = 0; i < len; i += 16)
            {
                Vector256<short> x0 = Load(ref a0, i), x1 = Load(ref a1, i);
                Vector256<short> y = Load(ref b, i);
                c00 = Mad(c00, x0, y); c10 = Mad(c10, x1, y);
                y = Load(ref b1, i);
                c01 = Mad(c01, x0, y); c11 = Mad(c11, x1, y);
                y = Load(ref b2, i);
                c02 = Mad(c02, x0, y); c12 = Mad(c12, x1, y);
                y = Load(ref b3, i);
                c03 = Mad(c03, x0, y); c13 = Mad(c13, x1, y);
            }
            Store8(ref t, c00, c01, c02, c03, c10, c11, c12, c13);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Tile1x4(ref sbyte a0, ref sbyte b, nint ldb, int len, ref int t)
        {
            ref sbyte b1 = ref Unsafe.Add(ref b, ldb);
            ref sbyte b2 = ref Unsafe.Add(ref b1, ldb);
            ref sbyte b3 = ref Unsafe.Add(ref b2, ldb);
            Vector256<int> c0 = default, c1 = default, c2 = default, c3 = default;
            for (int i = 0; i < len; i += 16)
            {
                Vector256<short> x = Load(ref a0, i);
                c0 = Mad(c0, x, Load(ref b, i));
                c1 = Mad(c1, x, Load(ref b1, i));
                c2 = Mad(c2, x, Load(ref b2, i));
                c3 = Mad(c3, x, Load(ref b3, i));
            }
            Store4(ref t, c0, c1, c2, c3);
        }

        public static int Correction(ref sbyte a, int len) => 0;
    }

    // vpdpbusd multiplies unsigned bytes by signed bytes. (y + 128) as an unsigned byte is y XOR 0x80,
    // so dpbusd(y ^ 0x80, x) = x·y + 128·Σx. The correction 128·Σx depends only on the row of A, so it
    // is computed once per row and subtracted from every output in that row, leaving one dpbusd per
    // 32 bytes per output in the inner loops. Both sums may wrap; the difference is still exact.
    private readonly struct AvxVnniKernel : ITileKernel
    {
        public static int Step => 32;
        public static bool HandlesTail => false;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<int> Mad(Vector256<int> acc, Vector256<byte> biasedB, Vector256<sbyte> a) =>
            System.Runtime.Intrinsics.X86.AvxVnni.MultiplyWideningAndAdd(acc, biasedB, a);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<byte> LoadB(ref sbyte p, int i) => Vector256.LoadUnsafe(ref p, (nuint)i).AsByte() ^ Vector256.Create((byte)0x80);

        // Four accumulators let independent vpdpbusd instructions overlap instead of waiting on one chain.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static int Dot(ref sbyte x, ref sbyte y, int len)
        {
            Vector256<int> acc0 = default, acc1 = default, acc2 = default, acc3 = default;
            int i = 0;
            for (; i <= len - 128; i += 128)
            {
                acc0 = Mad(acc0, LoadB(ref y, i), Vector256.LoadUnsafe(ref x, (nuint)i));
                acc1 = Mad(acc1, LoadB(ref y, i + 32), Vector256.LoadUnsafe(ref x, (nuint)(i + 32)));
                acc2 = Mad(acc2, LoadB(ref y, i + 64), Vector256.LoadUnsafe(ref x, (nuint)(i + 64)));
                acc3 = Mad(acc3, LoadB(ref y, i + 96), Vector256.LoadUnsafe(ref x, (nuint)(i + 96)));
            }
            for (; i < len; i += 32)
            {
                acc0 = Mad(acc0, LoadB(ref y, i), Vector256.LoadUnsafe(ref x, (nuint)i));
            }
            return Vector256.Sum((acc0 + acc1) + (acc2 + acc3));
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Tile2x4(ref sbyte a0, ref sbyte a1, ref sbyte b, nint ldb, int len, ref int t)
        {
            ref sbyte b1 = ref Unsafe.Add(ref b, ldb);
            ref sbyte b2 = ref Unsafe.Add(ref b1, ldb);
            ref sbyte b3 = ref Unsafe.Add(ref b2, ldb);
            Vector256<int> c00 = default, c01 = default, c02 = default, c03 = default;
            Vector256<int> c10 = default, c11 = default, c12 = default, c13 = default;
            for (int i = 0; i < len; i += 32)
            {
                Vector256<sbyte> x0 = Vector256.LoadUnsafe(ref a0, (nuint)i), x1 = Vector256.LoadUnsafe(ref a1, (nuint)i);
                Vector256<byte> y = LoadB(ref b, i);
                c00 = Mad(c00, y, x0); c10 = Mad(c10, y, x1);
                y = LoadB(ref b1, i);
                c01 = Mad(c01, y, x0); c11 = Mad(c11, y, x1);
                y = LoadB(ref b2, i);
                c02 = Mad(c02, y, x0); c12 = Mad(c12, y, x1);
                y = LoadB(ref b3, i);
                c03 = Mad(c03, y, x0); c13 = Mad(c13, y, x1);
            }
            Store8(ref t, c00, c01, c02, c03, c10, c11, c12, c13);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Tile1x4(ref sbyte a0, ref sbyte b, nint ldb, int len, ref int t)
        {
            ref sbyte b1 = ref Unsafe.Add(ref b, ldb);
            ref sbyte b2 = ref Unsafe.Add(ref b1, ldb);
            ref sbyte b3 = ref Unsafe.Add(ref b2, ldb);
            Vector256<int> c0 = default, c1 = default, c2 = default, c3 = default;
            for (int i = 0; i < len; i += 32)
            {
                Vector256<sbyte> x = Vector256.LoadUnsafe(ref a0, (nuint)i);
                c0 = Mad(c0, LoadB(ref b, i), x);
                c1 = Mad(c1, LoadB(ref b1, i), x);
                c2 = Mad(c2, LoadB(ref b2, i), x);
                c3 = Mad(c3, LoadB(ref b3, i), x);
            }
            Store4(ref t, c0, c1, c2, c3);
        }

        // 128 × Σ a[i], wrapping: the term the biased sums add on top of a·b.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static int Correction(ref sbyte a, int len)
        {
            Vector256<byte> bias = Vector256.Create((byte)0x80);
            Vector256<int> acc = Vector256<int>.Zero;
            for (int i = 0; i < len; i += 32)
            {
                acc = Mad(acc, bias, Vector256.LoadUnsafe(ref a, (nuint)i));
            }
            return Vector256.Sum(acc);
        }
    }

#if NET11_0_OR_GREATER
    // The AvxVnni method at twice the width: vpdpbusd on 64 bytes at a time, B biased by XOR 0x80,
    // and 128·Σa subtracted once per row of A. Sums may wrap, and the final difference is exact as for AvxVnni.
    // A 64-byte step would leave up to 63 bytes per output to the scalar loop, so this kernel handles the
    // tail itself: it loads the 64 bytes that end at the last element and zeroes the bytes of A that the
    // full steps already counted. A zero byte of A adds nothing to a biased product or to the correction,
    // whatever the matching byte of B is, so the result is unchanged and no load goes past the row.
    private readonly struct Avx512VnniKernel : ITileKernel
    {
        public static int Step => 64;
        public static bool HandlesTail => true;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector512<int> Mad(Vector512<int> acc, Vector512<byte> biasedB, Vector512<sbyte> a) =>
            System.Runtime.Intrinsics.X86.AvxVnni.V512.MultiplyWideningAndAdd(acc, biasedB, a);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector512<byte> Bias(Vector512<sbyte> b) => b.AsByte() ^ Vector512.Create((byte)0x80);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector512<sbyte> Load(ref sbyte p, int i) => Vector512.LoadUnsafe(ref p, (nuint)i);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector512<byte> LoadB(ref sbyte p, int i) => Bias(Load(ref p, i));

        // The 64 bytes that end at element len (len ≥ 64 counting the bytes before p; see HandlesTail).
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector512<sbyte> LoadLast(ref sbyte p, int len) => Vector512.LoadUnsafe(ref Unsafe.Add(ref p, (nint)len - 64));

        // Keeps the last rem bytes of a vector (1 ≤ rem ≤ 63) and zeroes the others.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector512<sbyte> TailMask(int rem) =>
            Vector512.GreaterThanOrEqual(Vector512<byte>.Indices, Vector512.Create((byte)(64 - rem))).AsSByte();

        // Four accumulators let independent vpdpbusd instructions overlap instead of waiting on one chain.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static int Dot(ref sbyte x, ref sbyte y, int len)
        {
            int full = len & ~63;
            Vector512<int> acc0 = default, acc1 = default, acc2 = default, acc3 = default;
            int i = 0;
            for (; i <= full - 256; i += 256)
            {
                acc0 = Mad(acc0, LoadB(ref y, i), Load(ref x, i));
                acc1 = Mad(acc1, LoadB(ref y, i + 64), Load(ref x, i + 64));
                acc2 = Mad(acc2, LoadB(ref y, i + 128), Load(ref x, i + 128));
                acc3 = Mad(acc3, LoadB(ref y, i + 192), Load(ref x, i + 192));
            }
            for (; i < full; i += 64)
            {
                acc0 = Mad(acc0, LoadB(ref y, i), Load(ref x, i));
            }
            if (full != len)
            {
                acc1 = Mad(acc1, Bias(LoadLast(ref y, len)), LoadLast(ref x, len) & TailMask(len - full));
            }
            return Vector512.Sum((acc0 + acc1) + (acc2 + acc3));
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Tile2x4(ref sbyte a0, ref sbyte a1, ref sbyte b, nint ldb, int len, ref int t)
        {
            ref sbyte b1 = ref Unsafe.Add(ref b, ldb);
            ref sbyte b2 = ref Unsafe.Add(ref b1, ldb);
            ref sbyte b3 = ref Unsafe.Add(ref b2, ldb);
            int full = len & ~63;
            Vector512<int> c00 = default, c01 = default, c02 = default, c03 = default;
            Vector512<int> c10 = default, c11 = default, c12 = default, c13 = default;
            for (int i = 0; i < full; i += 64)
            {
                Vector512<sbyte> x0 = Load(ref a0, i), x1 = Load(ref a1, i);
                Vector512<byte> y = LoadB(ref b, i);
                c00 = Mad(c00, y, x0); c10 = Mad(c10, y, x1);
                y = LoadB(ref b1, i);
                c01 = Mad(c01, y, x0); c11 = Mad(c11, y, x1);
                y = LoadB(ref b2, i);
                c02 = Mad(c02, y, x0); c12 = Mad(c12, y, x1);
                y = LoadB(ref b3, i);
                c03 = Mad(c03, y, x0); c13 = Mad(c13, y, x1);
            }
            if (full != len)
            {
                Vector512<sbyte> mask = TailMask(len - full);
                Vector512<sbyte> x0 = LoadLast(ref a0, len) & mask, x1 = LoadLast(ref a1, len) & mask;
                Vector512<byte> y = Bias(LoadLast(ref b, len));
                c00 = Mad(c00, y, x0); c10 = Mad(c10, y, x1);
                y = Bias(LoadLast(ref b1, len));
                c01 = Mad(c01, y, x0); c11 = Mad(c11, y, x1);
                y = Bias(LoadLast(ref b2, len));
                c02 = Mad(c02, y, x0); c12 = Mad(c12, y, x1);
                y = Bias(LoadLast(ref b3, len));
                c03 = Mad(c03, y, x0); c13 = Mad(c13, y, x1);
            }
            Store8(ref t, c00, c01, c02, c03, c10, c11, c12, c13);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Tile1x4(ref sbyte a0, ref sbyte b, nint ldb, int len, ref int t)
        {
            ref sbyte b1 = ref Unsafe.Add(ref b, ldb);
            ref sbyte b2 = ref Unsafe.Add(ref b1, ldb);
            ref sbyte b3 = ref Unsafe.Add(ref b2, ldb);
            int full = len & ~63;
            Vector512<int> c0 = default, c1 = default, c2 = default, c3 = default;
            for (int i = 0; i < full; i += 64)
            {
                Vector512<sbyte> x = Load(ref a0, i);
                c0 = Mad(c0, LoadB(ref b, i), x);
                c1 = Mad(c1, LoadB(ref b1, i), x);
                c2 = Mad(c2, LoadB(ref b2, i), x);
                c3 = Mad(c3, LoadB(ref b3, i), x);
            }
            if (full != len)
            {
                Vector512<sbyte> x = LoadLast(ref a0, len) & TailMask(len - full);
                c0 = Mad(c0, Bias(LoadLast(ref b, len)), x);
                c1 = Mad(c1, Bias(LoadLast(ref b1, len)), x);
                c2 = Mad(c2, Bias(LoadLast(ref b2, len)), x);
                c3 = Mad(c3, Bias(LoadLast(ref b3, len)), x);
            }
            Store4(ref t, c0, c1, c2, c3);
        }

        // 128 × Σ a[i], wrapping: the term the biased sums add on top of a·b.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static int Correction(ref sbyte a, int len)
        {
            int full = len & ~63;
            Vector512<byte> bias = Vector512.Create((byte)0x80);
            Vector512<int> acc = Vector512<int>.Zero;
            for (int i = 0; i < full; i += 64)
            {
                acc = Mad(acc, bias, Load(ref a, i));
            }
            if (full != len)
            {
                acc = Mad(acc, bias, LoadLast(ref a, len) & TailMask(len - full));
            }
            return Vector512.Sum(acc);
        }
    }
#endif

    // Widening multiply gives int16 products (at most 16384 in magnitude, so no overflow), then
    // pairwise widening add folds them into int32 lanes.
    private readonly struct AdvSimdKernel : ITileKernel
    {
        public static int Step => 16;
        public static bool HandlesTail => false;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<int> Mad(Vector128<int> acc, Vector128<sbyte> x, Vector128<sbyte> y)
        {
            acc = System.Runtime.Intrinsics.Arm.AdvSimd.AddPairwiseWideningAndAdd(acc, System.Runtime.Intrinsics.Arm.AdvSimd.MultiplyWideningLower(x.GetLower(), y.GetLower()));
            return System.Runtime.Intrinsics.Arm.AdvSimd.AddPairwiseWideningAndAdd(acc, System.Runtime.Intrinsics.Arm.AdvSimd.MultiplyWideningUpper(x, y));
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static int Dot(ref sbyte x, ref sbyte y, int len)
        {
            Vector128<int> acc = Vector128<int>.Zero;
            for (int i = 0; i < len; i += 16) acc = Mad(acc, Vector128.LoadUnsafe(ref x, (nuint)i), Vector128.LoadUnsafe(ref y, (nuint)i));
            return Vector128.Sum(acc);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Tile2x4(ref sbyte a0, ref sbyte a1, ref sbyte b, nint ldb, int len, ref int t)
        {
            ref sbyte b1 = ref Unsafe.Add(ref b, ldb);
            ref sbyte b2 = ref Unsafe.Add(ref b1, ldb);
            ref sbyte b3 = ref Unsafe.Add(ref b2, ldb);
            Vector128<int> c00 = default, c01 = default, c02 = default, c03 = default;
            Vector128<int> c10 = default, c11 = default, c12 = default, c13 = default;
            for (int i = 0; i < len; i += 16)
            {
                Vector128<sbyte> x0 = Vector128.LoadUnsafe(ref a0, (nuint)i), x1 = Vector128.LoadUnsafe(ref a1, (nuint)i);
                Vector128<sbyte> y = Vector128.LoadUnsafe(ref b, (nuint)i);
                c00 = Mad(c00, x0, y); c10 = Mad(c10, x1, y);
                y = Vector128.LoadUnsafe(ref b1, (nuint)i);
                c01 = Mad(c01, x0, y); c11 = Mad(c11, x1, y);
                y = Vector128.LoadUnsafe(ref b2, (nuint)i);
                c02 = Mad(c02, x0, y); c12 = Mad(c12, x1, y);
                y = Vector128.LoadUnsafe(ref b3, (nuint)i);
                c03 = Mad(c03, x0, y); c13 = Mad(c13, x1, y);
            }
            Store8(ref t, c00, c01, c02, c03, c10, c11, c12, c13);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Tile1x4(ref sbyte a0, ref sbyte b, nint ldb, int len, ref int t)
        {
            ref sbyte b1 = ref Unsafe.Add(ref b, ldb);
            ref sbyte b2 = ref Unsafe.Add(ref b1, ldb);
            ref sbyte b3 = ref Unsafe.Add(ref b2, ldb);
            Vector128<int> c0 = default, c1 = default, c2 = default, c3 = default;
            for (int i = 0; i < len; i += 16)
            {
                Vector128<sbyte> x = Vector128.LoadUnsafe(ref a0, (nuint)i);
                c0 = Mad(c0, x, Vector128.LoadUnsafe(ref b, (nuint)i));
                c1 = Mad(c1, x, Vector128.LoadUnsafe(ref b1, (nuint)i));
                c2 = Mad(c2, x, Vector128.LoadUnsafe(ref b2, (nuint)i));
                c3 = Mad(c3, x, Vector128.LoadUnsafe(ref b3, (nuint)i));
            }
            Store4(ref t, c0, c1, c2, c3);
        }

        public static int Correction(ref sbyte a, int len) => 0;
    }

    // sdot: each int32 lane accumulates the dot product of four int8 pairs.
    private readonly struct ArmDotKernel : ITileKernel
    {
        public static int Step => 16;
        public static bool HandlesTail => false;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<int> Mad(Vector128<int> acc, Vector128<sbyte> x, Vector128<sbyte> y) => Dp.DotProduct(acc, x, y);

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static int Dot(ref sbyte x, ref sbyte y, int len)
        {
            Vector128<int> acc = Vector128<int>.Zero;
            for (int i = 0; i < len; i += 16) acc = Mad(acc, Vector128.LoadUnsafe(ref x, (nuint)i), Vector128.LoadUnsafe(ref y, (nuint)i));
            return Vector128.Sum(acc);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Tile2x4(ref sbyte a0, ref sbyte a1, ref sbyte b, nint ldb, int len, ref int t)
        {
            ref sbyte b1 = ref Unsafe.Add(ref b, ldb);
            ref sbyte b2 = ref Unsafe.Add(ref b1, ldb);
            ref sbyte b3 = ref Unsafe.Add(ref b2, ldb);
            Vector128<int> c00 = default, c01 = default, c02 = default, c03 = default;
            Vector128<int> c10 = default, c11 = default, c12 = default, c13 = default;
            for (int i = 0; i < len; i += 16)
            {
                Vector128<sbyte> x0 = Vector128.LoadUnsafe(ref a0, (nuint)i), x1 = Vector128.LoadUnsafe(ref a1, (nuint)i);
                Vector128<sbyte> y = Vector128.LoadUnsafe(ref b, (nuint)i);
                c00 = Mad(c00, x0, y); c10 = Mad(c10, x1, y);
                y = Vector128.LoadUnsafe(ref b1, (nuint)i);
                c01 = Mad(c01, x0, y); c11 = Mad(c11, x1, y);
                y = Vector128.LoadUnsafe(ref b2, (nuint)i);
                c02 = Mad(c02, x0, y); c12 = Mad(c12, x1, y);
                y = Vector128.LoadUnsafe(ref b3, (nuint)i);
                c03 = Mad(c03, x0, y); c13 = Mad(c13, x1, y);
            }
            Store8(ref t, c00, c01, c02, c03, c10, c11, c12, c13);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Tile1x4(ref sbyte a0, ref sbyte b, nint ldb, int len, ref int t)
        {
            ref sbyte b1 = ref Unsafe.Add(ref b, ldb);
            ref sbyte b2 = ref Unsafe.Add(ref b1, ldb);
            ref sbyte b3 = ref Unsafe.Add(ref b2, ldb);
            Vector128<int> c0 = default, c1 = default, c2 = default, c3 = default;
            for (int i = 0; i < len; i += 16)
            {
                Vector128<sbyte> x = Vector128.LoadUnsafe(ref a0, (nuint)i);
                c0 = Mad(c0, x, Vector128.LoadUnsafe(ref b, (nuint)i));
                c1 = Mad(c1, x, Vector128.LoadUnsafe(ref b1, (nuint)i));
                c2 = Mad(c2, x, Vector128.LoadUnsafe(ref b2, (nuint)i));
                c3 = Mad(c3, x, Vector128.LoadUnsafe(ref b3, (nuint)i));
            }
            Store4(ref t, c0, c1, c2, c3);
        }

        public static int Correction(ref sbyte a, int len) => 0;
    }

    // WebAssembly SIMD128 has no int8 × int8 dot product that is defined exactly: relaxed SIMD's
    // i32x4.relaxed_dot_i8x16_i7x16_add_s may differ between engines when the second input has its top
    // bit set, so it is not used. Instead each 16-byte block is sign-extended to two int16 halves and
    // i32x4.dot_i16x8_s adds adjacent int16 products into int32 lanes. Each product is at most 16384 in
    // magnitude and a pair at most 32768, so nothing saturates or wraps before the int32 accumulator,
    // where wrapping is fine (see the class remarks). As on AVX2, the tiles extend each row once and use it 2 or 4 times.
    private readonly struct PackedSimdKernel : ITileKernel
    {
        public static int Step => 16;
        public static bool HandlesTail => false;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static (Vector128<short> Lo, Vector128<short> Hi) Load(ref sbyte p, int i)
        {
            Vector128<sbyte> v = Vector128.LoadUnsafe(ref p, (nuint)i);
            return (System.Runtime.Intrinsics.Wasm.PackedSimd.SignExtendWideningLower(v), System.Runtime.Intrinsics.Wasm.PackedSimd.SignExtendWideningUpper(v));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<int> Mad(Vector128<int> acc, (Vector128<short> Lo, Vector128<short> Hi) x, (Vector128<short> Lo, Vector128<short> Hi) y) =>
            acc + System.Runtime.Intrinsics.Wasm.PackedSimd.Dot(x.Lo, y.Lo) + System.Runtime.Intrinsics.Wasm.PackedSimd.Dot(x.Hi, y.Hi);

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static int Dot(ref sbyte x, ref sbyte y, int len)
        {
            Vector128<int> acc = Vector128<int>.Zero;
            for (int i = 0; i < len; i += 16) acc = Mad(acc, Load(ref x, i), Load(ref y, i));
            return Vector128.Sum(acc);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Tile2x4(ref sbyte a0, ref sbyte a1, ref sbyte b, nint ldb, int len, ref int t)
        {
            ref sbyte b1 = ref Unsafe.Add(ref b, ldb);
            ref sbyte b2 = ref Unsafe.Add(ref b1, ldb);
            ref sbyte b3 = ref Unsafe.Add(ref b2, ldb);
            Vector128<int> c00 = default, c01 = default, c02 = default, c03 = default;
            Vector128<int> c10 = default, c11 = default, c12 = default, c13 = default;
            for (int i = 0; i < len; i += 16)
            {
                var x0 = Load(ref a0, i);
                var x1 = Load(ref a1, i);
                var y = Load(ref b, i);
                c00 = Mad(c00, x0, y); c10 = Mad(c10, x1, y);
                y = Load(ref b1, i);
                c01 = Mad(c01, x0, y); c11 = Mad(c11, x1, y);
                y = Load(ref b2, i);
                c02 = Mad(c02, x0, y); c12 = Mad(c12, x1, y);
                y = Load(ref b3, i);
                c03 = Mad(c03, x0, y); c13 = Mad(c13, x1, y);
            }
            Store8(ref t, c00, c01, c02, c03, c10, c11, c12, c13);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Tile1x4(ref sbyte a0, ref sbyte b, nint ldb, int len, ref int t)
        {
            ref sbyte b1 = ref Unsafe.Add(ref b, ldb);
            ref sbyte b2 = ref Unsafe.Add(ref b1, ldb);
            ref sbyte b3 = ref Unsafe.Add(ref b2, ldb);
            Vector128<int> c0 = default, c1 = default, c2 = default, c3 = default;
            for (int i = 0; i < len; i += 16)
            {
                var x = Load(ref a0, i);
                c0 = Mad(c0, x, Load(ref b, i));
                c1 = Mad(c1, x, Load(ref b1, i));
                c2 = Mad(c2, x, Load(ref b2, i));
                c3 = Mad(c3, x, Load(ref b3, i));
            }
            Store4(ref t, c0, c1, c2, c3);
        }

        public static int Correction(ref sbyte a, int len) => 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store4<TV>(ref int t, TV c0, TV c1, TV c2, TV c3) where TV : struct
    {
        t = Sum(c0);
        Unsafe.Add(ref t, 1) = Sum(c1);
        Unsafe.Add(ref t, 2) = Sum(c2);
        Unsafe.Add(ref t, 3) = Sum(c3);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store8<TV>(ref int t, TV c00, TV c01, TV c02, TV c03, TV c10, TV c11, TV c12, TV c13) where TV : struct
    {
        Store4(ref t, c00, c01, c02, c03);
        Store4(ref Unsafe.Add(ref t, 4), c10, c11, c12, c13);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Sum<TV>(TV v) where TV : struct
    {
        if (typeof(TV) == typeof(Vector512<int>)) return Vector512.Sum(Unsafe.As<TV, Vector512<int>>(ref v));
        if (typeof(TV) == typeof(Vector256<int>)) return Vector256.Sum(Unsafe.As<TV, Vector256<int>>(ref v));
        return Vector128.Sum(Unsafe.As<TV, Vector128<int>>(ref v));
    }
}
