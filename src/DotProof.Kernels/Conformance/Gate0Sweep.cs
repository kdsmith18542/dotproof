namespace DotProof.Kernels.Conformance;

/// <summary>
/// The Gate 0 checks that go beyond the golden cases: every length up to 300 against a 64-bit reference,
/// extreme values at <see cref="Int8MatMul.MaxK"/>, and blocked and threaded multiplies of awkward shapes
/// against <see cref="IsaPath.Scalar"/>. The unit tests run the same checks; this copy lets the Gate 0
/// runner make them where the test runner can't go, such as WebAssembly.
/// </summary>
public static class Gate0Sweep
{
    /// <summary>
    /// Shapes around the 2×4 tile, each path's vector step, the 64-row × 256-column work item and the 4096-byte K block,
    /// plus empty ones. The last few are large enough to be split across threads.
    /// </summary>
    public static IReadOnlyList<(int M, int N, int K)> Shapes { get; } =
    [
        (0, 5, 10), (5, 0, 10), (4, 4, 0), (1, 1, 1), (2, 4, 16), (3, 5, 17),
        (1, 257, 33), (65, 7, 4097), (5, 9, 8223), (130, 300, 40),
        (64, 256, 4096), (65, 257, 4127), (1, 1000, 5000), (70, 520, 300), (128, 512, 256),
        // Around the 64-byte AVX-512 step and its 256-byte unrolled dot product.
        (3, 5, 63), (2, 4, 64), (3, 7, 65), (1, 3, 255), (1, 3, 319), (66, 300, 4160), (3, 6, 4100),
    ];

    /// <summary>Thread counts each shape is multiplied with.</summary>
    public static IReadOnlyList<int> ThreadCounts { get; } = [1, 2, 3, 8];

    /// <summary>Runs every check on <paramref name="path"/> and returns a description of each failure.</summary>
    public static IEnumerable<string> Failures(IsaPath path)
    {
        var rng = new SplitMix64(7);
        for (int len = 0; len <= 300; len++)
        {
            var x = new sbyte[len];
            var y = new sbyte[len];
            rng.Fill(x);
            rng.Fill(y);
            long expected = 0;
            for (int i = 0; i < len; i++) expected += x[i] * y[i];
            int got = Int8MatMul.Dot(path, x, y);
            if (got != expected) yield return $"{path}: dot of length {len} gave {got}, expected {expected}.";
        }

        int k = Int8MatMul.MaxK;
        var min = new sbyte[k];
        var max = new sbyte[k];
        Array.Fill(min, sbyte.MinValue);
        Array.Fill(max, sbyte.MaxValue);
        if (Int8MatMul.Dot(path, min, min) != k * 16384) yield return $"{path}: -128 · -128 at K = {k} is wrong.";
        if (Int8MatMul.Dot(path, min, max) != k * -16256) yield return $"{path}: -128 · 127 at K = {k} is wrong.";

        foreach ((int m, int n, int kk) in Shapes)
        {
            var r = new SplitMix64((ulong)(m * 1_000_003 + n * 1009 + kk));
            var a = new sbyte[m * kk];
            var bT = new sbyte[n * kk];
            r.Fill(a);
            r.Fill(bT);
            var expected = new int[m * n];
            Int8MatMul.Multiply(IsaPath.Scalar, a, bT, expected, m, n, kk);
            foreach (int threads in ThreadCounts)
            {
                var c = new int[m * n];
                Array.Fill(c, 0x5A5A5A5A); // every output must be overwritten
                Int8MatMul.Multiply(path, a, bT, c, m, n, kk, threads);
                if (!c.AsSpan().SequenceEqual(expected)) yield return $"{path} with {threads} threads differs from Scalar at {m}x{n}x{kk}.";
            }
        }
    }
}
