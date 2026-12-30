namespace DotProof.Kernels.Conformance;

/// <summary>
/// Checks <see cref="Attention"/>'s vector paths against <see cref="IsaPath.Scalar"/>, at the sizes and values where
/// they could go wrong: around each vector width and block, sums that would overflow 64 bits, and the longest head and
/// longest context DotProof accepts. The unit tests and the Gate 0 runner (for WebAssembly) both run it.
/// </summary>
public static class AttentionSweep
{
    /// <summary>The longest head: one head as wide as the widest even model.</summary>
    public const int LongestHead = Int8MatMul.MaxK - 1;

    /// <summary>The longest context a model config may have.</summary>
    public const int LongestContext = 1 << 20;

    private const long UnitScale = 1L << 32; // no division by a square root, so low bits of the sum show

    /// <summary>Runs every check on <paramref name="path"/> and returns a description of each failure.</summary>
    public static IEnumerable<string> Failures(IsaPath path)
    {
        var rng = new SplitMix64(11);
        int[] widths = [.. Enumerable.Range(1, 40), 63, 64, 65, 126, 128, 130, 256, 300];
        int[] counts = [0, 1, 2, 3, 4, 5, 8, 19];
        // Bits of each random value: activations a model produces, then ones around the 64-bit limit, then the whole int32 range.
        foreach (int bits in new[] { 18, 28, 29, 30, 31, 32 })
        {
            foreach (int width in widths)
            {
                foreach (int count in counts)
                {
                    int[] q = Random(ref rng, width, bits), rows = Random(ref rng, width * count, bits), p = Probabilities(ref rng, count);
                    long scale = (count & 1) == 0 ? Attention.InverseSqrtQ32(width) : (long)(rng.Next() % (ulong)(UnitScale + 1));
                    if (!SameScores(path, q, rows, count, scale)) yield return $"{path}: scores differ from Scalar for {count} keys of {width} values of {bits} bits.";
                    if (!SameSums(path, p, rows, width)) yield return $"{path}: weighted sums differ from Scalar for {count} rows of {width} values of {bits} bits.";
                }
            }
        }

        // One extreme value among small ones, in every lane and in the tail: the bound has to see it.
        for (int at = 0; at < 37; at++)
        {
            foreach (int extreme in new[] { int.MinValue, int.MaxValue })
            {
                int[] q = Filled(37, int.MinValue), keys = Random(ref rng, 3 * 37, 18);
                keys[37 + at] = extreme;
                if (!SameScores(path, q, keys, 3, UnitScale)) yield return $"{path}: scores differ from Scalar with {extreme} at element {at}.";
            }
        }

        // Exact dot products at and next to ±2^63.
        foreach ((int a, int b, int c, int d) in new[]
        {
            (int.MinValue, int.MinValue, int.MinValue, int.MinValue),     // 2^63
            (int.MinValue, int.MinValue, int.MinValue, int.MinValue + 1), // 2^63 − 2^31
            (int.MinValue, int.MaxValue, int.MinValue, int.MaxValue),     // −2^63 + 2^32
        })
        {
            foreach (int width in new[] { 2, 16, 18, 34 })
            {
                int[] q = new int[width], keys = new int[width];
                (q[0], keys[0], q[width - 1], keys[width - 1]) = (a, b, c, d);
                foreach (long scale in new[] { 1, 1 << 16, UnitScale })
                    if (!SameScores(path, q, keys, 1, scale)) yield return $"{path}: score differs from Scalar at the 64-bit limit, width {width}.";
            }
        }

        // The longest head. Same-sign extremes reach 2^79; halves of opposite sign cancel, so the partial sums are huge and
        // every bit of the small total has to survive.
        int[] min = Filled(LongestHead, int.MinValue), max = Filled(LongestHead, int.MaxValue);
        int[] halves = [.. Filled(LongestHead / 2, int.MinValue), .. Filled(LongestHead / 2, int.MaxValue)];
        int[] wide = Random(ref rng, LongestHead, 32), wide2 = Random(ref rng, LongestHead, 32);
        foreach ((string name, int[] q, int[] keys) in new[]
        {
            ("min·min", min, min), ("min·max", min, max), ("max·max", max, max), ("min·halves", min, halves), ("max·halves", max, halves), ("random", wide, wide2),
        })
        {
            foreach (long scale in new[] { 1, 1 << 10, UnitScale })
                if (!SameScores(path, q, keys, 1, scale)) yield return $"{path}: score of the longest head differs from Scalar for {name}.";
        }

        // The longest context, with even weights as softmax gives them, then the largest total allowed on extreme values.
        var even = new int[LongestContext];
        Softmax.Apply(new int[LongestContext], even);
        int[] mixed = Random(ref rng, 3 * LongestContext, 32);
        if (!SameSums(path, even, Filled(3 * LongestContext, int.MinValue), 3)) yield return $"{path}: weighted sum over the longest context differs from Scalar.";
        if (!SameSums(path, even, mixed, 3)) yield return $"{path}: weighted sum over the longest context differs from Scalar on random values.";
        int[] largest = [int.MaxValue, 1, int.MaxValue]; // adds up to 2^32 − 1
        foreach (int width in new[] { 1, 8, 9, 33 })
        {
            int[] rows = [.. Filled(2 * width, int.MinValue), .. Filled(width, int.MaxValue)];
            if (!SameSums(path, largest, rows, width) || !SameSums(path, largest, Filled(3 * width, int.MinValue), width))
                yield return $"{path}: weighted sum with the largest total differs from Scalar.";
        }
    }

    private static bool SameScores(IsaPath path, int[] q, int[] keys, int count, long scale)
    {
        int[] expected = new int[count], got = Filled(count, 0x5A5A5A5A);
        Attention.Scores(IsaPath.Scalar, q, keys, scale, expected);
        Attention.Scores(path, q, keys, scale, got);
        return got.AsSpan().SequenceEqual(expected);
    }

    private static bool SameSums(IsaPath path, int[] p, int[] values, int width)
    {
        int[] expected = new int[width], got = Filled(width, 0x5A5A5A5A);
        Attention.WeightedSum(IsaPath.Scalar, p, values, expected);
        Attention.WeightedSum(path, p, values, got);
        return got.AsSpan().SequenceEqual(expected);
    }

    private static int[] Filled(int n, int value)
    {
        var a = new int[n];
        Array.Fill(a, value);
        return a;
    }

    private static int[] Random(ref SplitMix64 rng, int n, int bits)
    {
        var a = new int[n];
        for (int i = 0; i < n; i++) a[i] = (int)((long)rng.Next() >> (64 - bits));
        return a;
    }

    private static int[] Probabilities(ref SplitMix64 rng, int n)
    {
        var p = new int[n];
        Softmax.Apply(Random(ref rng, n, 20), p);
        return p;
    }
}
