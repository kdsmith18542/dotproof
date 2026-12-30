using DotProof.Model;
using DotProof.Model.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>The float yardstick reads Hugging Face files, and the accuracy report counts what it says it does.</summary>
public class AccuracyTests
{
    private static readonly int[] Text = [.. SyntheticCheck.Prompt, 17, 300, 44, 9, 511, 120, 3, 256];

    private static FloatReference FromFile(int maxPositions = 0, int maxThreads = 1)
    {
        using var file = new SafetensorsFile(new MemoryStream(SyntheticSafetensors.ModelFile("F32")));
        return FloatReference.FromSafetensors(file, SyntheticSettingsCheck.Model.Config, maxPositions, maxThreads);
    }

    [Fact]
    public void The_float_model_is_the_same_from_either_file_format()
    {
        var checkpoint = new FloatReference(SyntheticSettingsCheck.Checkpoint, SyntheticSettingsCheck.Settings);
        FloatReference safetensors = FromFile(Text.Length, maxThreads: 4);
        for (int pos = 0; pos < Text.Length; pos++) Assert.Equal(checkpoint.Forward(Text[pos], pos), safetensors.Forward(Text[pos], pos));
        Assert.Throws<ArgumentOutOfRangeException>(() => safetensors.Forward(0, Text.Length));
    }

    [Fact]
    public void A_file_that_is_not_the_model_is_refused()
    {
        using var file = new SafetensorsFile(new MemoryStream(SyntheticSafetensors.ModelFile("F32")));
        Assert.Throws<InvalidDataException>(() => FloatReference.FromSafetensors(file, SyntheticSettingsCheck.Model.Config with { Layers = 2 }));
    }

    [Fact]
    public void Loss_is_the_negative_log_probability()
    {
        Assert.Equal(Math.Log(4), Accuracy.Loss([5, 5, 5, 5], 2), 1e-12);
        Assert.Equal(-Math.Log(0.75), Accuracy.Loss([1000, 1000 + Math.Log(3)], 1), 1e-9); // no overflow
        Assert.Equal(1, Accuracy.Top([0, 7, 7]));
    }

    [Fact]
    public void Accuracy_compares_each_model_with_the_float_model_and_the_text()
    {
        QuantizedModel model = SyntheticSettingsCheck.Model;
        var reference = new FloatReference(SyntheticSettingsCheck.Checkpoint, SyntheticSettingsCheck.Settings);

        // The same counts, worked out here from the logits.
        int same = 0, floatRight = 0, integerRight = 0;
        double floatLoss = 0, integerLoss = 0;
        var transformer = new Transformer(model);
        var raw = new int[model.Config.VocabSize];
        for (int pos = 0; pos + 1 < Text.Length; pos++)
        {
            double[] f = reference.Forward(Text[pos], pos);
            transformer.Forward([Text[pos]], pos, raw);
            int fTop = Array.IndexOf(f, f.Max()), qTop = Sampler.ArgMax(raw);
            if (fTop == qTop) same++;
            if (fTop == Text[pos + 1]) floatRight++;
            if (qTop == Text[pos + 1]) integerRight++;
            floatLoss += Accuracy.Loss(f, Text[pos + 1]);
            integerLoss += Accuracy.Loss(Array.ConvertAll(raw, v => v / 65536.0), Text[pos + 1]);
        }

        // The float model against itself, second here, loses nothing.
        var itself = new FloatReference(SyntheticSettingsCheck.Checkpoint, SyntheticSettingsCheck.Settings);
        AccuracyModel[] models = [AccuracyModel.Integer("integer", model, Text.Length), new("itself", itself.Forward)];
        Accuracy a = Accuracy.Measure(reference, models, Text);
        Assert.Equal((Text.Length - 1, floatRight), (a.Predictions, a.FloatRight));
        Assert.Equal(floatLoss, a.FloatLoss, 1e-9);
        Assert.Equal(("integer", same, integerRight), (a.Models[0].Name, a.Models[0].SameTop, a.Models[0].Right));
        Assert.Equal(integerLoss, a.Models[0].Loss, 1e-9);
        Assert.Equal(new AccuracyScore("itself", a.Predictions, floatRight, a.FloatLoss), a.Models[1]);

        Accuracy twice = a + Accuracy.Measure(reference, models, Text);
        Assert.Equal((2 * a.Predictions, 2 * same), (twice.Predictions, twice.Models[0].SameTop));
        Assert.Throws<ArgumentException>(() => a + Accuracy.Measure(reference, models[..1], Text));
        Assert.Throws<ArgumentException>(() => Accuracy.Measure(reference, models, [1]));
    }

    [Fact]
    public void Weights_run_in_floating_point_stay_near_the_integer_model()
    {
        QuantizedModel model = SyntheticSettingsCheck.Model;
        FloatReference f = FloatReference.FromQuantized(model);
        var transformer = new Transformer(model);
        var raw = new int[model.Config.VocabSize];
        double error = 0, size = 0;
        for (int pos = 0; pos < Text.Length; pos++)
        {
            double[] logits = f.Forward(Text[pos], pos);
            transformer.Forward([Text[pos]], pos, raw);
            for (int i = 0; i < raw.Length; i++) { error += Math.Abs(logits[i] - raw[i] / 65536.0); size += Math.Abs(logits[i]); }
        }
        Assert.True(error < 0.1 * size, $"mean error is {error / size:P1} of the mean logit");
    }
}
