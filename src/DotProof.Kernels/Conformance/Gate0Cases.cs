using System.Buffers.Binary;
using System.Security.Cryptography;

namespace DotProof.Kernels.Conformance;

/// <summary>How a case fills its matrices.</summary>
public enum Fill
{
    /// <summary>Seeded pseudo-random values over the full int8 range.</summary>
    Random,
    /// <summary>Every value is -128 in both matrices: the largest positive products.</summary>
    AllMin,
    /// <summary>A is all -128 and B is all 127: the largest negative products.</summary>
    MinTimesMax,
    /// <summary>Alternating -128 and 127.</summary>
    Alternating,
}

/// <summary>One Gate 0 test case: C[M,N] = A[M,K] × B[K,N].</summary>
public sealed record Gate0Case(string Name, int M, int N, int K, Fill Fill, ulong Seed)
{
    /// <summary>Builds A (M×K) and Bᵀ (N×K) deterministically from the case definition.</summary>
    public (sbyte[] A, sbyte[] BT) Build()
    {
        var a = new sbyte[M * K];
        var bT = new sbyte[N * K];
        switch (Fill)
        {
            case Fill.Random:
                var rng = new SplitMix64(Seed);
                rng.Fill(a);
                rng.Fill(bT);
                break;
            case Fill.AllMin:
                Array.Fill(a, sbyte.MinValue);
                Array.Fill(bT, sbyte.MinValue);
                break;
            case Fill.MinTimesMax:
                Array.Fill(a, sbyte.MinValue);
                Array.Fill(bT, sbyte.MaxValue);
                break;
            case Fill.Alternating:
                for (int i = 0; i < a.Length; i++) a[i] = (i & 1) == 0 ? sbyte.MinValue : sbyte.MaxValue;
                for (int i = 0; i < bT.Length; i++) bT[i] = (i % 3) == 0 ? sbyte.MaxValue : sbyte.MinValue;
                break;
        }
        return (a, bT);
    }

    /// <summary>Runs the case on <paramref name="path"/> and returns the SHA-256 of C as little-endian int32s.</summary>
    public string Run(IsaPath path)
    {
        (sbyte[] a, sbyte[] bT) = Build();
        var c = new int[M * N];
        Int8MatMul.Multiply(path, a, bT, c, M, N, K);
        return Hash(c);
    }

    /// <summary>Lowercase hex SHA-256 of the values as little-endian int32s.</summary>
    public static string Hash(ReadOnlySpan<int> values)
    {
        var bytes = new byte[values.Length * sizeof(int)];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(i * sizeof(int)), values[i]);
        }
        return Convert.ToHexStringLower(SHA256.HashData(bytes));
    }

    /// <summary>
    /// The Gate 0 cases. K covers 1 up to <see cref="Int8MatMul.MaxK"/>, including lengths that
    /// are not multiples of 16 or 32 so every path exercises its scalar tail.
    /// </summary>
    public static IReadOnlyList<Gate0Case> All { get; } =
    [
        new("k1", 1, 1, 1, Fill.Random, 1),
        new("k15", 3, 5, 15, Fill.Random, 2),
        new("k16", 4, 4, 16, Fill.Random, 3),
        new("k17", 4, 4, 17, Fill.Random, 4),
        new("k31", 2, 3, 31, Fill.Random, 5),
        new("k32", 2, 3, 32, Fill.Random, 6),
        new("k33", 2, 3, 33, Fill.Random, 7),
        new("k64", 8, 8, 64, Fill.Random, 8),
        new("k100", 5, 7, 100, Fill.Random, 9),
        new("k4096", 4, 8, 4096, Fill.Random, 10),
        new("k8192", 2, 4, 8192, Fill.Random, 11),
        new("k8191-alternating", 2, 2, 8191, Fill.Alternating, 0),
        new("kmax-allmin", 1, 1, Int8MatMul.MaxK, Fill.AllMin, 0),
        new("kmax-min-times-max", 1, 1, Int8MatMul.MaxK, Fill.MinTimesMax, 0),
    ];
}

/// <summary>
/// SplitMix64. Used instead of <see cref="Random"/> because its output is fixed by this code,
/// not by the runtime version, so test inputs are identical on every machine.
/// </summary>
public struct SplitMix64(ulong seed)
{
    private ulong _state = seed;

    /// <summary>Returns the next 64-bit value.</summary>
    public ulong Next()
    {
        ulong z = unchecked(_state += 0x9E3779B97F4A7C15UL);
        z = unchecked((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL);
        z = unchecked((z ^ (z >> 27)) * 0x94D049BB133111EBUL);
        return z ^ (z >> 31);
    }

    /// <summary>Fills <paramref name="values"/> with pseudo-random int8 values.</summary>
    public void Fill(Span<sbyte> values)
    {
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = unchecked((sbyte)(Next() >> 56));
        }
    }
}
