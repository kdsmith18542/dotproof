using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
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
/// </remarks>
public static class Int8MatMul
{
    /// <summary>Largest K for which every int32 dot product is exact.</summary>
    public const int MaxK = 131_071;

    /// <summary>True if <paramref name="path"/> can run on this machine.</summary>
    public static bool IsSupported(IsaPath path) => path switch
    {
        IsaPath.Scalar => true,
        IsaPath.Avx2 => System.Runtime.Intrinsics.X86.Avx2.IsSupported,
        IsaPath.AvxVnni => System.Runtime.Intrinsics.X86.AvxVnni.IsSupported,
        IsaPath.AdvSimd => System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported,
        IsaPath.ArmDot => Dp.IsSupported,
        _ => false,
    };

    /// <summary>All paths that can run on this machine.</summary>
    public static IReadOnlyList<IsaPath> SupportedPaths() =>
        Enum.GetValues<IsaPath>().Where(IsSupported).ToArray();

    /// <summary>Computes C = A × Bᵀ on the given path.</summary>
    /// <param name="a">A, M rows of K, row-major.</param>
    /// <param name="bT">B transposed, N rows of K, row-major.</param>
    /// <param name="c">C, M rows of N, row-major.</param>
    public static void Multiply(IsaPath path, ReadOnlySpan<sbyte> a, ReadOnlySpan<sbyte> bT, Span<int> c, int m, int n, int k)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(m);
        ArgumentOutOfRangeException.ThrowIfNegative(n);
        ArgumentOutOfRangeException.ThrowIfNegative(k);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(k, MaxK);
        if (a.Length < (long)m * k) throw new ArgumentException("A is smaller than M×K.", nameof(a));
        if (bT.Length < (long)n * k) throw new ArgumentException("Bᵀ is smaller than N×K.", nameof(bT));
        if (c.Length < (long)m * n) throw new ArgumentException("C is smaller than M×N.", nameof(c));
        if (!IsSupported(path)) throw new PlatformNotSupportedException($"{path} is not supported on this machine.");

        if (path == IsaPath.AvxVnni)
        {
            MultiplyAvxVnni(a, bT, c, m, n, k);
            return;
        }

        for (int i = 0; i < m; i++)
        {
            ReadOnlySpan<sbyte> row = a.Slice(i * k, k);
            for (int j = 0; j < n; j++)
            {
                c[i * n + j] = Dot(path, row, bT.Slice(j * k, k));
            }
        }
    }

    /// <summary>Exact int32 dot product of two int8 vectors of equal length on the given path.</summary>
    public static int Dot(IsaPath path, ReadOnlySpan<sbyte> x, ReadOnlySpan<sbyte> y)
    {
        if (x.Length != y.Length) throw new ArgumentException("Vectors differ in length.");
        if (x.Length > MaxK) throw new ArgumentOutOfRangeException(nameof(x), $"Length exceeds {MaxK}.");
        return path switch
        {
            IsaPath.Scalar => DotScalar(x, y, 0, 0),
            IsaPath.Avx2 => DotAvx2(x, y),
            IsaPath.AvxVnni => DotAvxVnni(x, y),
            IsaPath.AdvSimd => DotAdvSimd(x, y),
            IsaPath.ArmDot => DotArmDot(x, y),
            _ => throw new ArgumentOutOfRangeException(nameof(path)),
        };
    }

    private static int DotScalar(ReadOnlySpan<sbyte> x, ReadOnlySpan<sbyte> y, int start, int acc)
    {
        for (int i = start; i < x.Length; i++)
        {
            acc = unchecked(acc + x[i] * y[i]);
        }
        return acc;
    }

    // AVX2 has no int8 x int8 multiply. vpmaddubsw is u8 x s8 and saturates at int16, so it is
    // not used. Instead each 16-byte block is sign-extended to int16 and vpmaddwd adds adjacent
    // int16 products into int32. With int8 inputs a pair sums to at most 2 x 16384, so it never saturates.
    private static int DotAvx2(ReadOnlySpan<sbyte> x, ReadOnlySpan<sbyte> y)
    {
        ref sbyte px = ref MemoryMarshal.GetReference(x);
        ref sbyte py = ref MemoryMarshal.GetReference(y);
        Vector256<int> acc = Vector256<int>.Zero;
        int i = 0;
        for (; i <= x.Length - 16; i += 16)
        {
            Vector256<short> wx = System.Runtime.Intrinsics.X86.Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref px, (nuint)i));
            Vector256<short> wy = System.Runtime.Intrinsics.X86.Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref py, (nuint)i));
            acc = System.Runtime.Intrinsics.X86.Avx2.Add(acc, System.Runtime.Intrinsics.X86.Avx2.MultiplyAddAdjacent(wx, wy));
        }
        return DotScalar(x, y, i, Vector256.Sum(acc));
    }

    // vpdpbusd multiplies unsigned bytes by signed bytes. (y + 128) as an unsigned byte is y XOR 0x80,
    // so dpbusd(y ^ 0x80, x) = x·y + 128·Σx. The correction 128·Σx depends only on x, so Multiply
    // computes it once per row of A and reuses it for every column, leaving one dpbusd per 32 bytes
    // in the inner loop. Both sums may wrap; the difference is still exact (see the class remarks).
    // Only the first VnniLength(k) elements go through the vector loop; the rest use DotScalar.
    private static int DotAvxVnni(ReadOnlySpan<sbyte> x, ReadOnlySpan<sbyte> y)
    {
        ref sbyte px = ref MemoryMarshal.GetReference(x);
        int vlen = VnniLength(x.Length);
        int vectorPart = unchecked(VnniBiasedSum(ref px, ref MemoryMarshal.GetReference(y), vlen) - VnniCorrection(ref px, vlen));
        return DotScalar(x, y, vlen, vectorPart);
    }

    private static void MultiplyAvxVnni(ReadOnlySpan<sbyte> a, ReadOnlySpan<sbyte> bT, Span<int> c, int m, int n, int k)
    {
        int vlen = VnniLength(k);
        for (int i = 0; i < m; i++)
        {
            ReadOnlySpan<sbyte> row = a.Slice(i * k, k);
            ref sbyte pa = ref MemoryMarshal.GetReference(row);
            int correction = VnniCorrection(ref pa, vlen);
            for (int j = 0; j < n; j++)
            {
                ReadOnlySpan<sbyte> col = bT.Slice(j * k, k);
                int vectorPart = unchecked(VnniBiasedSum(ref pa, ref MemoryMarshal.GetReference(col), vlen) - correction);
                c[i * n + j] = DotScalar(row, col, vlen, vectorPart);
            }
        }
    }

    // Length covered by the vector loops: K rounded down to a multiple of 32.
    private static int VnniLength(int length) => length & ~31;

    // Σ (y[i] ^ 0x80) × x[i] over the first vlen elements, wrapping. vlen must be a multiple of 32.
    // Four accumulators let independent vpdpbusd instructions overlap instead of waiting on one chain.
    private static int VnniBiasedSum(ref sbyte px, ref sbyte py, int vlen)
    {
        Vector256<byte> bias = Vector256.Create((byte)0x80);
        Vector256<int> acc0 = Vector256<int>.Zero, acc1 = Vector256<int>.Zero, acc2 = Vector256<int>.Zero, acc3 = Vector256<int>.Zero;
        int i = 0;
        for (; i <= vlen - 128; i += 128)
        {
            acc0 = System.Runtime.Intrinsics.X86.AvxVnni.MultiplyWideningAndAdd(acc0, Vector256.LoadUnsafe(ref py, (nuint)i).AsByte() ^ bias, Vector256.LoadUnsafe(ref px, (nuint)i));
            acc1 = System.Runtime.Intrinsics.X86.AvxVnni.MultiplyWideningAndAdd(acc1, Vector256.LoadUnsafe(ref py, (nuint)(i + 32)).AsByte() ^ bias, Vector256.LoadUnsafe(ref px, (nuint)(i + 32)));
            acc2 = System.Runtime.Intrinsics.X86.AvxVnni.MultiplyWideningAndAdd(acc2, Vector256.LoadUnsafe(ref py, (nuint)(i + 64)).AsByte() ^ bias, Vector256.LoadUnsafe(ref px, (nuint)(i + 64)));
            acc3 = System.Runtime.Intrinsics.X86.AvxVnni.MultiplyWideningAndAdd(acc3, Vector256.LoadUnsafe(ref py, (nuint)(i + 96)).AsByte() ^ bias, Vector256.LoadUnsafe(ref px, (nuint)(i + 96)));
        }
        for (; i < vlen; i += 32)
        {
            acc0 = System.Runtime.Intrinsics.X86.AvxVnni.MultiplyWideningAndAdd(acc0, Vector256.LoadUnsafe(ref py, (nuint)i).AsByte() ^ bias, Vector256.LoadUnsafe(ref px, (nuint)i));
        }
        return Vector256.Sum((acc0 + acc1) + (acc2 + acc3));
    }

    // 128 × Σ x[i] over the first vlen elements, wrapping: the term VnniBiasedSum adds on top of x·y.
    private static int VnniCorrection(ref sbyte px, int vlen)
    {
        Vector256<byte> bias = Vector256.Create((byte)0x80);
        Vector256<int> acc = Vector256<int>.Zero;
        for (int i = 0; i < vlen; i += 32)
        {
            acc = System.Runtime.Intrinsics.X86.AvxVnni.MultiplyWideningAndAdd(acc, bias, Vector256.LoadUnsafe(ref px, (nuint)i));
        }
        return Vector256.Sum(acc);
    }

    // Widening multiply gives int16 products (at most 16384 in magnitude, so no overflow), then
    // pairwise widening add folds them into int32 lanes.
    private static int DotAdvSimd(ReadOnlySpan<sbyte> x, ReadOnlySpan<sbyte> y)
    {
        ref sbyte px = ref MemoryMarshal.GetReference(x);
        ref sbyte py = ref MemoryMarshal.GetReference(y);
        Vector128<int> acc = Vector128<int>.Zero;
        int i = 0;
        for (; i <= x.Length - 16; i += 16)
        {
            Vector128<sbyte> vx = Vector128.LoadUnsafe(ref px, (nuint)i);
            Vector128<sbyte> vy = Vector128.LoadUnsafe(ref py, (nuint)i);
            Vector128<short> lo = System.Runtime.Intrinsics.Arm.AdvSimd.MultiplyWideningLower(vx.GetLower(), vy.GetLower());
            Vector128<short> hi = System.Runtime.Intrinsics.Arm.AdvSimd.MultiplyWideningUpper(vx, vy);
            acc = System.Runtime.Intrinsics.Arm.AdvSimd.AddPairwiseWideningAndAdd(acc, lo);
            acc = System.Runtime.Intrinsics.Arm.AdvSimd.AddPairwiseWideningAndAdd(acc, hi);
        }
        return DotScalar(x, y, i, Vector128.Sum(acc));
    }

    // sdot: each int32 lane accumulates the dot product of four int8 pairs.
    private static int DotArmDot(ReadOnlySpan<sbyte> x, ReadOnlySpan<sbyte> y)
    {
        ref sbyte px = ref MemoryMarshal.GetReference(x);
        ref sbyte py = ref MemoryMarshal.GetReference(y);
        Vector128<int> acc = Vector128<int>.Zero;
        int i = 0;
        for (; i <= x.Length - 16; i += 16)
        {
            acc = Dp.DotProduct(acc, Vector128.LoadUnsafe(ref px, (nuint)i), Vector128.LoadUnsafe(ref py, (nuint)i));
        }
        return DotScalar(x, y, i, Vector128.Sum(acc));
    }
}
