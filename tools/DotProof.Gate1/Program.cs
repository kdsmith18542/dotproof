using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using DotProof.Kernels;
using DotProof.Kernels.Conformance;
using DotProof.Tools;

// Gate 1 runner. Prints the SHA-256 of every Gate 1 case and the accuracy of each operation against a
// double-precision reference. With --golden it prints only the hashes as JSON, which is how
// tests/DotProof.Kernels.Tests/gate1-golden.json is produced. With --check FILE it fails if any hash
// differs from FILE or any accuracy bound is missed.
CommandLine options;
try
{
    options = CommandLine.Parse("", args, new CommandSpec(["--check"], ["--golden"]));
}
catch (ArgumentException e)
{
    Console.Error.WriteLine($"error: {e.Message}");
    return 2;
}
var hashes = Gate1Cases.All.ToDictionary(c => c.Name, c => c.Run());
if (options.Has("--golden"))
{
    Console.WriteLine(JsonSerializer.Serialize(hashes, new JsonSerializerOptions { WriteIndented = true }));
    return 0;
}

Console.WriteLine($"{RuntimeInformation.OSDescription} | {RuntimeInformation.ProcessArchitecture} | .NET {Environment.Version}");
int failures = 0;

Dictionary<string, string>? golden = null;
if (options.Value("--check") is string goldenFile)
{
    golden = JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(goldenFile))!;
    foreach (string name in golden.Keys.Except(hashes.Keys))
    {
        Console.WriteLine($"{name,-44} MISSING from this build");
        failures++;
    }
}

foreach ((string name, string hash) in hashes)
{
    string verdict = golden is null ? "" : !golden.TryGetValue(name, out string? g) ? " NOT IN GOLDEN FILE" : g == hash ? " same" : " DIFFERENT";
    if (verdict is " NOT IN GOLDEN FILE" or " DIFFERENT") failures++;
    Console.WriteLine($"{name,-44} {hash[..16]}{verdict}");
}

Console.WriteLine();
foreach (AccuracyResult r in Gate1Accuracy.RunAll())
{
    if (!r.Passed) failures++;
    Console.WriteLine($"{r.Name,-40} max error {r.MaxError,10:G4} {r.Unit,-10} bound {r.Bound:G4} over {r.Samples:N0} values {(r.Passed ? "ok" : "OVER BOUND")}");
}

// Throughput, informational: one Llama-sized layer's worth of each operation.
Console.WriteLine();
var rmsX = Gate1Cases.Uniform(4096, 8.0, 1);
var rmsG = Gate1Cases.Uniform(4096, 0.5, 1.5, 2);
var outBuf = new int[32000];
var logits = Gate1Cases.Uniform(32000, 30.0, 3);
var siluX = Gate1Cases.Uniform(11008, 8.0, 4);
var heads = Gate1Cases.Uniform(32 * 128, 8.0, 5);
var table = new RopeTable(128, 500_000, RopeLayout.Half);
long eps = RmsNorm.EpsilonToQ32(1e-5);
Time("rmsnorm n=4096", () => RmsNorm.Apply(rmsX, rmsG, eps, outBuf.AsSpan(0, 4096)));
Time("softmax n=32000", () => Softmax.Apply(logits, outBuf));
Time("silu n=11008", () => Silu.Apply(siluX, outBuf.AsSpan(0, 11008)));
Time("rope 32 heads x 128", () => Rope.Apply(heads, 1000, table));

Console.WriteLine(failures == 0 ? "\nPASS" : $"\nFAIL: {failures} problem(s).");
return failures == 0 ? 0 : 1;

static void Time(string name, Action run)
{
    for (int w = 0; w < 20; w++) run();
    const int reps = 200;
    var sw = Stopwatch.StartNew();
    for (int r = 0; r < reps; r++) run();
    sw.Stop();
    Console.WriteLine($"{name,-24} {sw.Elapsed.TotalMicroseconds / reps,10:F1} µs per call (single thread, informational)");
}
