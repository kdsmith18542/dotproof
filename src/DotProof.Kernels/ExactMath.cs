using System.Numerics;

namespace DotProof.Kernels;

/// <summary>
/// Integer-only arbitrary-precision math used to build the Gate 1 lookup tables.
/// </summary>
/// <remarks>
/// Every value is a <see cref="BigInteger"/> with <see cref="Bits"/> fractional bits, and every
/// operation is an integer add, multiply, divide or shift. No floating point is involved, so the
/// tables are the same on every machine and every runtime. Series stop when a term becomes zero
/// at this precision. The tables keep 30 to 64 bits, far fewer than the 128 computed here, so the
/// truncation in each step never reaches them (except at an exact tie, which is still deterministic).
/// </remarks>
internal static class ExactMath
{
    /// <summary>Fractional bits of every intermediate value.</summary>
    public const int Bits = 128;

    public static readonly BigInteger One = BigInteger.One << Bits;

    public static readonly BigInteger Ln2 = 2 * AtanhOfInverse(3);

    // Machin's formula: π = 16·atan(1/5) − 4·atan(1/239).
    public static readonly BigInteger Pi = 16 * AtanOfInverse(5) - 4 * AtanOfInverse(239);

    public static BigInteger Mul(BigInteger a, BigInteger b) => (a * b) >> Bits;

    public static BigInteger Div(BigInteger a, BigInteger b) => (a << Bits) / b;

    /// <summary>Rounds a value with <see cref="Bits"/> fractional bits to <paramref name="fracBits"/> fractional bits, half up.</summary>
    public static BigInteger Round(BigInteger value, int fracBits)
    {
        int shift = Bits - fracBits;
        return (value + (BigInteger.One << (shift - 1))) >> shift;
    }

    /// <summary>atanh(1/k) = Σ 1 / ((2n+1)·k^(2n+1)), for k ≥ 2.</summary>
    private static BigInteger AtanhOfInverse(int k)
    {
        BigInteger power = One / k; // 1/k^(2n+1)
        BigInteger kk = (BigInteger)k * k;
        BigInteger sum = 0;
        for (int n = 0; !power.IsZero; n++)
        {
            sum += power / (2 * n + 1);
            power /= kk;
        }
        return sum;
    }

    /// <summary>atan(1/k) = Σ (−1)^n / ((2n+1)·k^(2n+1)), for k ≥ 2.</summary>
    private static BigInteger AtanOfInverse(int k)
    {
        BigInteger power = One / k;
        BigInteger kk = (BigInteger)k * k;
        BigInteger sum = 0;
        for (int n = 0; !power.IsZero; n++)
        {
            BigInteger term = power / (2 * n + 1);
            sum += (n & 1) == 0 ? term : -term;
            power /= kk;
        }
        return sum;
    }

    /// <summary>Natural log of a positive integer.</summary>
    public static BigInteger Ln(BigInteger value)
    {
        if (value.Sign <= 0) throw new ArgumentOutOfRangeException(nameof(value));
        // value = 2^e · m with m in [1, 2); ln m = 2·atanh((m−1)/(m+1)), and (m−1)/(m+1) ≤ 1/3.
        int e = (int)value.GetBitLength() - 1;
        BigInteger m = (value << Bits) >> e;
        BigInteger y = Div(m - One, m + One);
        BigInteger y2 = Mul(y, y);
        BigInteger power = y;
        BigInteger sum = 0;
        for (int n = 0; !power.IsZero; n++)
        {
            sum += power / (2 * n + 1);
            power = Mul(power, y2);
        }
        return e * Ln2 + 2 * sum;
    }

    /// <summary>e^x for any x.</summary>
    public static BigInteger Exp(BigInteger x)
    {
        // x = k·ln 2 + r with r in [0, ln 2); e^x = 2^k · e^r.
        BigInteger k = BigInteger.Divide(x, Ln2);
        if (x.Sign < 0 && k * Ln2 != x) k -= 1; // floor
        BigInteger r = x - k * Ln2;
        BigInteger term = One;
        BigInteger sum = 0;
        for (int n = 1; !term.IsZero; n++)
        {
            sum += term;
            term = Mul(term, r) / n;
        }
        int shift = (int)k;
        return shift >= 0 ? sum << shift : sum >> -shift;
    }

    /// <summary>cos x and sin x for x in [0, 2π].</summary>
    public static (BigInteger Cos, BigInteger Sin) CosSin(BigInteger x)
    {
        // Reduce to [−π, π] so the Taylor terms stay small.
        if (x > Pi) x -= 2 * Pi;
        BigInteger x2 = Mul(x, x);
        BigInteger cos = 0, sin = 0;
        BigInteger cosTerm = One; // (−1)^n x^(2n) / (2n)!
        BigInteger sinTerm = x;   // (−1)^n x^(2n+1) / (2n+1)!
        for (int n = 0; !cosTerm.IsZero || !sinTerm.IsZero; n++)
        {
            cos += cosTerm;
            sin += sinTerm;
            cosTerm = -Mul(cosTerm, x2) / ((2 * n + 1) * (2 * n + 2));
            sinTerm = -Mul(sinTerm, x2) / ((2 * n + 2) * (2 * n + 3));
        }
        return (cos, sin);
    }
}
