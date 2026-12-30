using DotProof.Tools;

namespace DotProof.Kernels.Tests;

/// <summary>The runners' option reader: every argument is either accepted by the command or an error, never skipped.</summary>
public class CommandLineTests
{
    private static readonly CommandSpec Verify = new(["--trust", "--revocations", "--at", "--prompt"], ["--verbose"], Files: true);

    private static CommandLine Parse(params string[] args) => CommandLine.Parse("verify", args, Verify);

    private static string Error(params string[] args) => Assert.Throws<ArgumentException>(() => Parse(args)).Message;

    [Fact]
    public void ReadsOptionsFlagsAndFilesInAnyOrder()
    {
        CommandLine line = Parse("a.json", "--trust", "key.json", "--verbose", "b.json", "--at", "-1", "--revocations", "r1, r2");
        Assert.Equal("key.json", line.Value("--trust"));
        Assert.Equal("-1", line.Value("--at"));
        Assert.Equal(["r1", "r2"], line.List("--revocations"));
        Assert.True(line.Has("--verbose"));
        Assert.Equal(["a.json", "b.json"], line.Files);
    }

    [Fact]
    public void MissingOptionsAreNullOrEmpty()
    {
        CommandLine line = Parse();
        Assert.Null(line.Value("--trust"));
        Assert.Empty(line.List("--revocations"));
        Assert.False(line.Has("--verbose"));
        Assert.Empty(line.Files);
    }

    [Theory]
    [InlineData("--links")]
    [InlineData("--revocation")]
    [InlineData("--Revocations")]
    [InlineData("--revocations=r.json")]
    [InlineData("--")]
    public void AnUnknownOptionIsAnError(string option)
    {
        Assert.StartsWith($"Unknown option {option} for verify.", Error("--trust", "key.json", option, "r.json", "a.json"));
        Assert.StartsWith($"Unknown option {option} for verify.", Error("--trust", "key.json", "a.json", option));
    }

    [Fact]
    public void AnOptionGivenTwiceIsAnError()
    {
        Assert.Equal("--revocations is given twice.", Error("--revocations", "r1", "--revocations", "r2"));
        Assert.Equal("--verbose is given twice.", Error("--verbose", "--verbose"));
    }

    [Fact]
    public void AnOptionWithoutAValueIsAnError()
    {
        Assert.Equal("--revocations needs a value.", Error("a.json", "--revocations"));
        Assert.Equal("--trust needs a value.", Error("--trust", "--revocations", "r.json"));
        Assert.Equal("--revocations needs a value.", Error("--revocations", ""));
        Assert.Equal("--revocations needs a value.", Assert.Throws<ArgumentException>(() => Parse("--revocations", ",").List("--revocations")).Message);
    }

    [Fact]
    public void APromptMayBeAnyText()
    {
        Assert.Equal("--verbose", Parse("--prompt", "--verbose").Value("--prompt"));
        Assert.Equal("", Parse("--prompt", "").Value("--prompt"));
    }

    [Fact]
    public void AFileIsAnErrorWhereNoneIsTaken()
    {
        var spec = new CommandSpec(["--check"], ["--golden"]);
        Assert.Equal("Unexpected argument \"extra\".", Assert.Throws<ArgumentException>(() => CommandLine.Parse("", ["--golden", "extra"], spec)).Message);
    }
}
