namespace DotProof.Kernels;

/// <summary>
/// Fixed-point softmax: p[i] = e^(x[i] − max x) / Σ e^(x[j] − max x), with logits in Q16.16
/// and probabilities in Q2.30 (1.0 is 2^30).
/// </summary>
/// <remarks>
/// Each e^(x − max) is computed in Q30 with <see cref="FixedExp"/>, so the largest logit always
/// gives exactly 2^30 and the sum is at least 2^30. Each probability is e·2^30 / Σ rounded half up.
/// The probabilities sum to 2^30 give or take n/2. A logit more than about 21.5 below the maximum
/// gives 0, since e^−21.5 is under half a Q30 step.
/// For attention, pass only the positions a query may see (the causal mask is the length).
/// </remarks>
public static class Softmax
{
    /// <summary>Computes the softmax of <paramref name="x"/> into <paramref name="p"/>. They may not overlap.</summary>
    /// <param name="x">Logits, Q16.16.</param>
    /// <param name="p">Probabilities, Q2.30, same length as x.</param>
    public static void Apply(ReadOnlySpan<int> x, Span<int> p)
    {
        int n = x.Length;
        if (p.Length != n) throw new ArgumentException("Output length differs from x.", nameof(p));
        ArgumentOutOfRangeException.ThrowIfGreaterThan(n, FixedPoint.MaxLength, nameof(x));
        if (n == 0) return;

        int max = int.MinValue;
        for (int i = 0; i < n; i++) if (x[i] > max) max = x[i];

        // Σ ≤ n·2^30 ≤ 2^54. p holds the exponentials until the last pass.
        long sum = 0;
        for (int i = 0; i < n; i++)
        {
            int e = FixedExp.ExpNegQ30((long)x[i] - max);
            p[i] = e;
            sum += e;
        }

        for (int i = 0; i < n; i++)
        {
            p[i] = (int)FixedPoint.DivRound((long)p[i] << FixedPoint.ProbFracBits, sum); // e·2^30 ≤ 2^60
        }
    }
}
