using System.Numerics;

namespace DotProof.Model;

/// <summary>
/// Turns float32 weights into the integer forms the model runs on, using integer arithmetic only.
/// </summary>
/// <remarks>
/// <para>
/// Each float32 is read from its bits as mantissa × 2^exponent, which is exact, so every result below is
/// a correctly rounded function of the file's bits and is the same on every machine. No floating-point
/// instruction is involved, so nothing depends on how a CPU or runtime rounds.
/// </para>
/// <para>
/// A weight row is quantized symmetrically: s = max|w| / 127, q = round(w / s), so q is in [−127, 127].
/// The scale is stored as round(s × 2^<see cref="ScaleBits"/>) in a long. Rounding is half away from zero.
/// </para>
/// </remarks>
public static class ExactQuant
{
    /// <summary>Fractional bits of a stored row scale.</summary>
    public const int ScaleBits = 48;

    /// <summary>Largest stored scale; keeps acc × scale × amax within 125 bits (see <see cref="Linear"/>).</summary>
    public const long MaxScale = 1L << 62;

    /// <summary>Splits a finite float32 into |value| = mantissa × 2^exponent and its sign.</summary>
    public static (uint Mantissa, int Exponent, bool Negative) Decode(uint bits)
    {
        uint e = (bits >> 23) & 0xFF;
        uint f = bits & 0x7F_FFFF;
        if (e == 0xFF) throw new InvalidDataException("The weights contain an infinity or NaN.");
        return e == 0 ? (f, -149, (bits >> 31) != 0) : (f | 0x80_0000, (int)e - 150, (bits >> 31) != 0);
    }

    /// <summary>round(value × 2^shift), half away from zero, clamped to int32. Used for norm gains (shift 16 gives Q16.16).</summary>
    public static int ToFixed(uint bits, int shift)
    {
        (uint m, int e, bool neg) = Decode(bits);
        BigInteger mag = RoundScaled(m, e + shift);
        if (mag > int.MaxValue) return neg ? int.MinValue : int.MaxValue;
        return neg ? -(int)mag : (int)mag;
    }

    /// <summary>
    /// Quantizes one row of float32 bits to int8 and returns the row's scale, round(max|w| / 127 × 2^48).
    /// A row of zeros gives zeros and scale 0.
    /// </summary>
    public static long QuantizeRow(ReadOnlySpan<uint> bits, Span<sbyte> q)
    {
        if (q.Length != bits.Length) throw new ArgumentException("Output length differs from input.", nameof(q));
        uint maxMagnitude = 0;
        foreach (uint b in bits)
        {
            (_, _, _) = Decode(b); // rejects NaN and infinity
            maxMagnitude = Math.Max(maxMagnitude, b & 0x7FFF_FFFF); // finite magnitudes order like their bits
        }
        if (maxMagnitude == 0)
        {
            q.Clear();
            return 0;
        }

        (uint mMax, int eMax, _) = Decode(maxMagnitude);
        // scale = mMax × 2^eMax × 2^48 / 127
        BigInteger scale = RoundRatio(mMax, eMax + ScaleBits, 127);
        if (scale >= MaxScale) throw new InvalidDataException("A weight is too large for the stored scale.");

        for (int i = 0; i < bits.Length; i++)
        {
            (uint m, int e, bool neg) = Decode(bits[i]);
            int d = e - eMax; // ≤ 0, because |w| ≤ max|w| and both are normalized the same way
            int v;
            if (m == 0 || d < -100)
            {
                v = 0; // |w| / s < 127 × 2^−99 rounds to 0
            }
            else
            {
                // q = round(m × 127 / (mMax × 2^−d)), all within 128 bits: 2 × mMax × 2^100 < 2^125.
                UInt128 num = (UInt128)m * 127;
                UInt128 den = (UInt128)mMax << -d;
                v = (int)((2 * num + den) / (2 * den));
            }
            q[i] = (sbyte)(neg ? -v : v);
        }
        return (long)scale;
    }

    // round(m × 2^p), half away from zero, for m ≥ 0.
    private static BigInteger RoundScaled(uint m, int p)
    {
        if (p >= 0) return (BigInteger)m << p;
        if (p < -40) return BigInteger.Zero; // m < 2^24, so m × 2^p < 1/2
        return ((BigInteger)m + (BigInteger.One << (-p - 1))) >> -p;
    }

    // round(m × 2^p / divisor), half away from zero, for m ≥ 0 and divisor > 0.
    private static BigInteger RoundRatio(uint m, int p, int divisor)
    {
        BigInteger num = m, den = divisor;
        if (p >= 0) num <<= p; else den <<= -p;
        return (2 * num + den) / (2 * den);
    }
}
