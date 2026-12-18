using System.Numerics;

namespace DotProof.Kernels;

/// <summary>Which elements of a head RoPE rotates together.</summary>
public enum RopeLayout
{
    /// <summary>Pairs (x[2i], x[2i+1]), as in the original Llama code.</summary>
    Interleaved,
    /// <summary>Pairs (x[i], x[i + d/2]), the "rotate half" layout used by Hugging Face Llama, Qwen and others.</summary>
    Half,
}

/// <summary>
/// The rotation frequencies for one head size and base: θ_i = base^(−2i/d) radians per position,
/// for i = 0 .. d/2 − 1. Built with integer-only math, so the same on every machine.
/// </summary>
/// <remarks>
/// Each frequency is stored in turns per position (θ_i / 2π) as an unsigned Q0.64, rounded to
/// nearest. The angle for a position is then position × frequency, which wraps modulo 2^64 exactly
/// as the angle wraps modulo 2π, so large positions lose no precision to range reduction. The stored
/// frequency is within 2^−65 turns of the true one, so even at position 2^31 the angle is off by
/// less than 2^−34 turns.
/// </remarks>
public sealed class RopeTable
{
    /// <summary>Head size d (even).</summary>
    public int HeadDim { get; }

    /// <summary>The base (10000 in Llama 2, 500000 in Llama 3).</summary>
    public int Base { get; }

    /// <summary>Which elements are paired.</summary>
    public RopeLayout Layout { get; }

    /// <summary>θ_i / 2π as Q0.64, for i = 0 .. d/2 − 1.</summary>
    public IReadOnlyList<ulong> TurnsPerPosition => _turns;

    private readonly ulong[] _turns;

    /// <summary>Builds the table. Costs a few milliseconds for d = 128; build once and reuse.</summary>
    public RopeTable(int headDim, int ropeBase, RopeLayout layout)
    {
        if (headDim < 2 || headDim % 2 != 0 || headDim > 1 << 16)
            throw new ArgumentOutOfRangeException(nameof(headDim), "Head size must be even, from 2 to 65536.");
        ArgumentOutOfRangeException.ThrowIfLessThan(ropeBase, 2);
        if (!Enum.IsDefined(layout)) throw new ArgumentOutOfRangeException(nameof(layout));
        HeadDim = headDim;
        Base = ropeBase;
        Layout = layout;

        // θ_i = exp(−(2i/d)·ln base); turns = θ_i / 2π, rounded to 64 fractional bits.
        BigInteger lnBase = ExactMath.Ln(ropeBase);
        BigInteger twoPi = 2 * ExactMath.Pi;
        _turns = new ulong[headDim / 2];
        for (int i = 0; i < _turns.Length; i++)
        {
            BigInteger theta = ExactMath.Exp(-(lnBase * (2 * i)) / headDim);
            _turns[i] = (ulong)ExactMath.Round(ExactMath.Div(theta, twoPi), 64); // < 2^64/2π
        }
    }
}

/// <summary>
/// Fixed-point rotary position embedding (RoPE) on Q16.16 values.
/// </summary>
/// <remarks>
/// <para>
/// For pair i at position p, the angle in turns is p·f_i mod 1, with f_i from <see cref="RopeTable"/>,
/// computed exactly modulo 2^64. cos and sin come from a 1024-entry table of the angles k/1024 turns
/// (Q40, built with integer-only math) and a Taylor step for the rest of the angle, which is under
/// 2π/1024 radians: cos d ≈ 1 − d²/2 + d⁴/24, sin d ≈ d − d³/6 (dropped terms are below 2^−43).
/// cos and sin are within a few 2^−40 of the true values.
/// </para>
/// <para>
/// Each pair (a, b) becomes (a·cos − b·sin, a·sin + b·cos), rounded half up to Q16.16 and clamped to int32.
/// </para>
/// </remarks>
public static class Rope
{
    private const int TableBits = 10;
    private const int TableSize = 1 << TableBits;
    private const int TrigFracBits = 40;

    // cos and sin of k/1024 turns, Q40, and 2π in Q50.
    private static readonly long[] CosTable = new long[TableSize];
    private static readonly long[] SinTable = new long[TableSize];
    private static readonly long TwoPiQ50 = (long)ExactMath.Round(2 * ExactMath.Pi, 50);

    static Rope()
    {
        BigInteger twoPi = 2 * ExactMath.Pi;
        for (int k = 0; k < TableSize; k++)
        {
            (BigInteger cos, BigInteger sin) = ExactMath.CosSin(twoPi * k / TableSize);
            CosTable[k] = (long)ExactMath.Round(cos, TrigFracBits);
            SinTable[k] = (long)ExactMath.Round(sin, TrigFracBits);
        }
    }

    internal static ReadOnlySpan<long> Cosines => CosTable;
    internal static ReadOnlySpan<long> Sines => SinTable;

    /// <summary>
    /// Rotates every head in <paramref name="x"/> in place for one position.
    /// </summary>
    /// <param name="x">One or more heads of <see cref="RopeTable.HeadDim"/> values each, back to back, Q16.16.</param>
    /// <param name="position">Token position, from 0.</param>
    /// <param name="table">Frequencies for this head size, base and layout.</param>
    public static void Apply(Span<int> x, int position, RopeTable table)
    {
        ArgumentNullException.ThrowIfNull(table);
        ArgumentOutOfRangeException.ThrowIfNegative(position);
        int d = table.HeadDim;
        if (x.Length % d != 0) throw new ArgumentException("Length is not a whole number of heads.", nameof(x));
        int half = d / 2;
        IReadOnlyList<ulong> turns = table.TurnsPerPosition;

        Span<long> cos = half <= 256 ? stackalloc long[half] : new long[half];
        Span<long> sin = half <= 256 ? stackalloc long[half] : new long[half];
        for (int i = 0; i < half; i++)
        {
            ulong phase = unchecked((ulong)position * turns[i]); // turns, Q0.64; wraps exactly like the angle
            (cos[i], sin[i]) = CosSin(phase);
        }

        bool interleaved = table.Layout == RopeLayout.Interleaved;
        for (int head = 0; head < x.Length; head += d)
        {
            Span<int> h = x.Slice(head, d);
            for (int i = 0; i < half; i++)
            {
                int ia = interleaved ? 2 * i : i;
                int ib = interleaved ? 2 * i + 1 : i + half;
                Int128 a = h[ia], b = h[ib];
                Int128 c = cos[i], s = sin[i];
                h[ia] = FixedPoint.Saturate(FixedPoint.RoundShift(a * c - b * s, TrigFracBits)); // |·| < 2^72
                h[ib] = FixedPoint.Saturate(FixedPoint.RoundShift(a * s + b * c, TrigFracBits));
            }
        }
    }

    /// <summary>cos and sin, Q40, of an angle given in turns as Q0.64.</summary>
    internal static (long Cos, long Sin) CosSin(ulong angle)
    {
        int k = (int)(angle >> (64 - TableBits));
        long rest = (long)((angle << TableBits) >> (TableBits + 10));                  // turns, Q0.54, < 2^44
        long d = (long)FixedPoint.RoundShift((Int128)rest * TwoPiQ50, 64);            // radians, Q40, < 2^33
        long d2 = (long)FixedPoint.RoundShift((Int128)d * d, TrigFracBits);
        long d3 = FixedPoint.RoundShift(d2 * d, TrigFracBits);
        long d4 = FixedPoint.RoundShift(d2 * d2, TrigFracBits);
        long cosD = (1L << TrigFracBits) - FixedPoint.RoundShift(d2, 1) + FixedPoint.DivRound(d4, 24);
        long sinD = d - FixedPoint.DivRound(d3, 6);
        Int128 ck = CosTable[k], sk = SinTable[k];
        return ((long)FixedPoint.RoundShift(ck * cosD - sk * sinD, TrigFracBits),
                (long)FixedPoint.RoundShift(sk * cosD + ck * sinD, TrigFracBits));
    }
}
