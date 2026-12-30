using DotProof.Kernels;

namespace DotProof.Model;

/// <summary>A model to compare with the float weights: its logits after each token of a text, in order from position 0.</summary>
/// <param name="Name">What the report calls it.</param>
/// <param name="Forward">Runs one token at one position and returns the logits.</param>
public sealed record AccuracyModel(string Name, Func<int, int, double[]> Forward)
{
    /// <summary>An integer model, with room for texts of up to <paramref name="positions"/> tokens.</summary>
    public static AccuracyModel Integer(string name, QuantizedModel model, int positions, IsaPath path = IsaPath.Scalar, int maxThreads = 1)
    {
        ArgumentNullException.ThrowIfNull(model);
        var transformer = new Transformer(model, path, maxThreads, positions);
        var raw = new int[model.Config.VocabSize];
        return new(name, (token, position) =>
        {
            transformer.Forward([token], position, raw);
            return Array.ConvertAll(raw, v => v / (double)FixedPoint.One);
        });
    }
}

/// <summary>One model's counts in an <see cref="Accuracy"/> report.</summary>
/// <param name="Name">The model's name.</param>
/// <param name="SameTop">Predictions where its most likely token is the float model's.</param>
/// <param name="Right">Predictions where its most likely token is the text's.</param>
/// <param name="Loss">Its summed loss, −ln p(the text's token), in nats.</param>
public sealed record AccuracyScore(string Name, int SameTop, int Right, double Loss);

/// <summary>
/// How closely models predict a fixed text compared with the float weights they came from. Every model reads
/// the same tokens, whatever it would have picked itself, and is asked for the next one after each.
/// </summary>
/// <param name="Predictions">How many next tokens were predicted: one fewer than each text has.</param>
/// <param name="FloatRight">Predictions where the float model's most likely token is the text's.</param>
/// <param name="FloatLoss">The float model's summed loss.</param>
/// <param name="Models">The compared models' counts, in the order they were given.</param>
/// <remarks>The float numbers come from floating-point arithmetic, so their last digits can differ between machines. This is a report, never a check.</remarks>
public sealed record Accuracy(int Predictions, int FloatRight, double FloatLoss, IReadOnlyList<AccuracyScore> Models)
{
    /// <summary>Adds two texts' counts for the same models.</summary>
    public static Accuracy operator +(Accuracy a, Accuracy b)
    {
        if (!a.Models.Select(m => m.Name).SequenceEqual(b.Models.Select(m => m.Name))) throw new ArgumentException("The reports are for different models.");
        return new(a.Predictions + b.Predictions, a.FloatRight + b.FloatRight, a.FloatLoss + b.FloatLoss,
            [.. a.Models.Zip(b.Models, (x, y) => new AccuracyScore(x.Name, x.SameTop + y.SameTop, x.Right + y.Right, x.Loss + y.Loss))]);
    }

    /// <summary>Runs one text through the float model and each of <paramref name="models"/>.</summary>
    public static Accuracy Measure(FloatReference reference, IReadOnlyList<AccuracyModel> models, IReadOnlyList<int> tokens)
    {
        ArgumentNullException.ThrowIfNull(reference);
        ArgumentNullException.ThrowIfNull(models);
        ArgumentNullException.ThrowIfNull(tokens);
        if (tokens.Count < 2) throw new ArgumentException("The text needs at least two tokens.", nameof(tokens));
        var total = new Accuracy(0, 0, 0, [.. models.Select(m => new AccuracyScore(m.Name, 0, 0, 0))]);
        for (int pos = 0; pos + 1 < tokens.Count; pos++)
        {
            int next = tokens[pos + 1];
            double[] f = reference.Forward(tokens[pos], pos);
            int fTop = Top(f);
            total += new Accuracy(1, fTop == next ? 1 : 0, Loss(f, next), [.. models.Select(m =>
            {
                double[] q = m.Forward(tokens[pos], pos);
                int top = Top(q);
                return new AccuracyScore(m.Name, top == fTop ? 1 : 0, top == next ? 1 : 0, Loss(q, next));
            })]);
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
