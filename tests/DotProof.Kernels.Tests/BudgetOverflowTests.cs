using System.Numerics;
using DotProof.Model;
using DotProof.Model.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>Configs that are allowed but take more multiply-adds than a long can count: the counts must not wrap around.</summary>
public sealed class BudgetOverflowTests
{
    private static readonly ModelConfig Huge = new(Dim: 131_070, HiddenDim: 16_000, Layers: 1023, Heads: 65_535, KvHeads: 1, VocabSize: 16_000, SeqLen: 1 << 20, SharedClassifier: true);

    private static long Exact(ModelConfig c, long rows, long logits)
    {
        BigInteger dim = c.Dim, perRow = c.Layers * (2 * dim * dim + 2 * c.KvDim * dim + 3 * dim * c.HiddenDim);
        BigInteger total = (rows * perRow + logits * c.VocabSize * dim) * (c.Settings.ActivationBits / 8) + c.Layers * 2 * dim * (new BigInteger(rows) * (rows + 1) / 2);
        return (long)BigInteger.Min(total, long.MaxValue);
    }

    [Theory]
    [InlineData(100, 5)]
    [InlineData(200_000, 1)]
    [InlineData(300_000, 7)]
    [InlineData(500_000, 1)]
    [InlineData(1 << 20, 1)]
    [InlineData(int.MaxValue, int.MaxValue)] // not a run the model can do, but the count is public
    public void Multiply_adds_are_exact_or_the_largest_long(int prompt, int steps)
    {
        Assert.Null(Huge.Problem());
        Assert.Equal(Exact(Huge, (long)prompt + steps - 1, steps), BudgetPlanner.Macs(Huge, prompt, steps).Total);
        Assert.Equal(Exact(Huge, (long)prompt + steps, 1), BudgetPlanner.StepMacs(Huge, prompt, steps));
    }

    [Theory]
    [InlineData(300_000)]
    [InlineData(500_000)]
    [InlineData(700_000)]
    [InlineData(1 << 20)]
    public void A_run_too_large_to_count_fits_no_limit(int prompt)
    {
        foreach (long limit in new[] { 0, 1_000_000_000_000_000_000, long.MaxValue })
        {
            BudgetPlan plan = BudgetPlanner.Plan(Huge, 1024, new RunShape(prompt, 1), new Budget(long.MaxValue, limit));
            Assert.False(plan.Fits);
            Assert.Equal(0, plan.MaxNewTokensWithinMacs);
            Assert.Equal(long.MaxValue, plan.TotalMacs);
        }
        Assert.True(BudgetPlanner.Plan(Huge, 1024, new RunShape(prompt, 1), new Budget(long.MaxValue)).Fits); // no limit
    }

    [Fact]
    public void Store_reads_too_large_to_count_are_the_largest_long()
    {
        var run = new RunShape(1 << 20, 1);
        long minimum = BudgetPlanner.Memory(Huge, 1024, run, 0, 1).Total;
        BudgetPlan plan = BudgetPlanner.Plan(Huge, 1024, run, new Budget(minimum));
        Assert.True(plan.Fits);
        Assert.Equal(long.MaxValue, plan.RunBytesRead);
        Assert.InRange(plan.RunTilesRead, 1, long.MaxValue);
    }

    [Theory]
    [InlineData(100_000)] // each step can be counted, but not their sum
    [InlineData(300_000)] // not even one step can be
    public void A_spot_check_keeps_to_its_limit(int prompt)
    {
        foreach (long limit in new[] { 1_000_000_000_000_000_000, long.MaxValue })
        {
            (int[] steps, long used) = SpotCheck.Pick(Huge, prompt, 10, limit, seed: 5);
            BigInteger cost = BigInteger.Zero;
            foreach (int s in steps) cost += BudgetPlanner.StepMacs(Huge, prompt, s);
            Assert.Equal(cost, used);
            Assert.InRange(used, 0, limit);
            if (prompt == 300_000) Assert.Empty(steps);
        }
    }

    // The steps that 0.1.0-preview.5 picked for these seeds, so a check can be repeated with any version.
    [Theory]
    [InlineData(0, 4_000_000, new[] { 0, 18 }, 3983488)]
    [InlineData(1, 4_000_000, new[] { 0, 4, 9 }, 3967872)]
    [InlineData(12345, 1_000_000, new[] { 1 }, 856448)]
    [InlineData(12345, 4_000_000, new[] { 7, 11 }, 3953920)]
    [InlineData(ulong.MaxValue, 4_000_000, new[] { 21 }, 3701888)]
    public void A_seed_keeps_picking_the_same_steps(ulong seed, long budget, int[] steps, long macs)
    {
        (int[] picked, long used) = SpotCheck.Pick(SyntheticCheck.Model.Config, 5, 40, budget, seed);
        Assert.Equal(steps, picked);
        Assert.Equal(macs, used);
    }

    // The numbers come from the same generator written in Python.
    [Theory]
    [InlineData(100, 6, 0, new[] { 2, 9, 47, 50, 57, 85 })]
    [InlineData(100, 6, 12345, new[] { 19, 31, 41, 59, 68, 87 })]
    [InlineData(100, 6, ulong.MaxValue, new[] { 6, 11, 13, 27, 53, 94 })]
    [InlineData(5, 20, 7, new[] { 0, 1, 2, 3, 4 })]
    [InlineData(5, 0, 7, new int[0])]
    [InlineData(0, 5, 7, new int[0])]
    public void A_seed_picks_the_same_texts_everywhere(int count, int most, ulong seed, int[] expected) => Assert.Equal(expected, SpotCheck.Pick(count, most, seed));

    [Fact]
    public void Every_text_is_picked_about_equally_often()
    {
        var times = new int[10];
        for (ulong seed = 1; seed <= 10_000; seed++)
            foreach (int i in SpotCheck.Pick(10, 3, seed * 0x9E3779B97F4A7C15UL)) times[i]++;
        Assert.All(times, t => Assert.InRange(t, 2800, 3200));
    }
}
