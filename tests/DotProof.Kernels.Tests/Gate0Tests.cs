using System.Text.Json;
using DotProof.Kernels;
using DotProof.Kernels.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>
/// Gate 0: every ISA path gives bit-identical int8 matmul results, on this machine and against
/// golden hashes produced on another machine. The golden file holds scalar results, so a CI
/// run on x64 and on Arm64 proves that both architectures agree with each other.
/// </summary>
public class Gate0Tests
{
    private static readonly Dictionary<string, string> Golden =
        JsonSerializer.Deserialize<Dictionary<string, string>>(
            File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "gate0-golden.json")))!;

    public static TheoryData<string, IsaPath> CasesTimesPaths()
    {
        var data = new TheoryData<string, IsaPath>();
        foreach (Gate0Case c in Gate0Case.All)
            foreach (IsaPath p in Enum.GetValues<IsaPath>())
                data.Add(c.Name, p);
        return data;
    }

    [Theory]
    [MemberData(nameof(CasesTimesPaths))]
    public void Path_matches_golden_hash(string caseName, IsaPath path)
    {
        Assert.SkipUnless(Int8MatMul.IsSupported(path), $"{path} is not supported on this machine.");
        Gate0Case c = Gate0Case.All.Single(x => x.Name == caseName);
        Assert.Equal(Golden[caseName], c.Run(path));
    }

    [Fact]
    public void Golden_file_covers_every_case()
    {
        Assert.Equal(Gate0Case.All.Select(c => c.Name).Order(), Golden.Keys.Order());
    }

    [Fact]
    public void Extreme_values_at_max_k_are_exact()
    {
        int k = Int8MatMul.MaxK;
        var min = Enumerable.Repeat(sbyte.MinValue, k).ToArray();
        var max = Enumerable.Repeat(sbyte.MaxValue, k).ToArray();
        foreach (IsaPath path in Int8MatMul.SupportedPaths())
        {
            Assert.Equal(k * 16384, Int8MatMul.Dot(path, min, min));
            Assert.Equal(k * -16256, Int8MatMul.Dot(path, min, max));
        }
    }

    [Fact]
    public void Every_length_up_to_300_matches_a_64_bit_reference()
    {
        var rng = new SplitMix64(7);
        foreach (IsaPath path in Int8MatMul.SupportedPaths())
        {
            for (int len = 0; len <= 300; len++)
            {
                var x = new sbyte[len];
                var y = new sbyte[len];
                rng.Fill(x);
                rng.Fill(y);
                long expected = 0;
                for (int i = 0; i < len; i++) expected += x[i] * y[i];
                Assert.Equal(expected, Int8MatMul.Dot(path, x, y));
            }
        }
    }

    [Fact]
    public void K_above_the_exactness_bound_is_refused()
    {
        var big = new sbyte[Int8MatMul.MaxK + 1];
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            Int8MatMul.Multiply(IsaPath.Scalar, big, big, new int[1], 1, 1, big.Length));
    }

    [Fact]
    public void Unsupported_path_is_refused_not_silently_replaced()
    {
        IsaPath? missing = Enum.GetValues<IsaPath>().Cast<IsaPath?>().FirstOrDefault(p => !Int8MatMul.IsSupported(p!.Value));
        Assert.SkipWhen(missing is null, "Every path is supported here.");
        Assert.Throws<PlatformNotSupportedException>(() =>
            Int8MatMul.Multiply(missing!.Value, new sbyte[16], new sbyte[16], new int[1], 1, 1, 16));
    }
}
