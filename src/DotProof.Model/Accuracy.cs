using DotProof.Kernels;

namespace DotProof.Model;

/// <summary>
/// How closely an integer model predicts a fixed text compared with the float weights it came from. Every model reads
/// the same tokens, whatever it would have picked itself, and is asked for the next one after each.
/// </summary>
/// <param name="Predictions">How many next tokens were predicted: one fewer than each text has.</param>
/// <param name="SameTop">Predictions where the integer model's most likely token is the float model's.</param>
/// <param name="FloatRight">Predictions where the float model's most likely token is the text's.</param>
/// <param name="IntegerRight">The same for the integer model.</param>
/// <param name="FloatLoss">The float model's summed loss, −ln p(the text's token), in nats.</param>
/// <param name="IntegerLoss">The same for the integer model.</param>
/// <param name="WeightsOnlySameTop">As <paramref name="SameTop"/>, for the integer model's weights run in floating point (<see cref="FloatReference.FromQuantized"/>).</param>
/// <param name="WeightsOnlyLoss">Its summed loss.</param>
/// <remarks>The float numbers come from floating-point arithmetic, so their last digits can differ between machines. This is a report, never a check.</remarks>
public sealed record Accuracy(int Predictions, int SameTop, int FloatRight, int IntegerRight, double FloatLoss, double IntegerLoss, int WeightsOnlySameTop, double WeightsOnlyLoss)
{
    public static Accuracy operator +(Accuracy a, Accuracy b) => new(a.Predictions + b.Predictions, a.SameTop + b.SameTop, a.FloatRight + b.FloatRight,
        a.IntegerRight + b.IntegerRight, a.FloatLoss + b.FloatLoss, a.IntegerLoss + b.IntegerLoss, a.WeightsOnlySameTop + b.WeightsOnlySameTop, a.WeightsOnlyLoss + b.WeightsOnlyLoss);

    /// <summary>Runs one text through the float model and the integer model.</summary>
    /// <param name="weightsOnly">The integer model's weights in floating point, or null to leave its two numbers 0.</param>
    public static Accuracy Measure(QuantizedModel model, FloatReference reference, FloatReference? weightsOnly, IReadOnlyList<int> tokens, IsaPath path = IsaPath.Scalar, int maxThreads = 1)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(reference);
        ArgumentNullException.ThrowIfNull(tokens);
        if (tokens.Count < 2) throw new ArgumentException("The text needs at least two tokens.", nameof(tokens));
        var transformer = new Transformer(model, path, maxThreads, tokens.Count - 1);
        var raw = new int[model.Config.VocabSize];
        var total = new Accuracy(0, 0, 0, 0, 0, 0, 0, 0);
        for (int pos = 0; pos + 1 < tokens.Count; pos++)
        {
            int next = tokens[pos + 1];
            double[] f = reference.Forward(tokens[pos], pos);
            double[]? w = weightsOnly?.Forward(tokens[pos], pos);
            transformer.Forward([tokens[pos]], pos, raw);
            double[] q = Array.ConvertAll(raw, v => v / (double)FixedPoint.One);
            int fTop = Top(f), qTop = Sampler.ArgMax(raw);
            total += new Accuracy(1, qTop == fTop ? 1 : 0, fTop == next ? 1 : 0, qTop == next ? 1 : 0, Loss(f, next), Loss(q, next), w is not null && Top(w) == fTop ? 1 : 0, w is null ? 0 : Loss(w, next));
        }
        return total;
    }

    /// <summary>−ln of the probability a softmax over <paramref name="logits"/> gives <paramref name="token"/>.</summary>
    internal static double Loss(double[] logits, int token)
    {
        double max = logits.Max(), sum = 0;
        foreach (double v in logits) sum += Math.Exp(v - max);
        return Math.Log(sum) - (logits[token] - max);
    }

    /// <summary>Index of the largest value; the lowest index on a tie, as <see cref="Sampler.ArgMax"/>.</summary>
    internal static int Top(double[] logits)
    {
        int best = 0;
        for (int i = 1; i < logits.Length; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }
}
