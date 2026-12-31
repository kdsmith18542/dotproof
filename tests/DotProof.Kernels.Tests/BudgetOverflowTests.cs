using System.Numerics;
using DotProof.Model;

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
}
