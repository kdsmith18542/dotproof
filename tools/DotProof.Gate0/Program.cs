using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Serialization;
using DotProof.Kernels;
using DotProof.Kernels.Conformance;
using DotProof.Tools;

// Gate 0 runner. Prints, for every case and every ISA path this machine supports, the SHA-256 of
// the int32 output and the throughput. With --golden it prints only the scalar reference hashes as JSON,
// which is how tests/DotProof.Kernels.Tests/gate0-golden.json is produced.
// CI also passes --require (paths this machine must have) and --paths-file (what it had); see below.
// --check FILE also compares every path's hashes with a golden file, and --sweep runs the length, extreme-value and
// blocking checks the unit tests make, and those of attention's sums. The WebAssembly job uses both, because the test runner doesn't run there.
CommandLine options;
try
{
    options = CommandLine.Parse("", args, new CommandSpec(["--check", "--paths-file", "--require"], ["--golden", "--sweep"]));
}
catch (ArgumentException e)
{
    Console.Error.WriteLine($"error: {e.Message}");
    return 2;
}
if (options.Has("--golden"))
{
    var scalarHashes = Gate0Case.All.ToDictionary(c => c.Name, c => c.Run(IsaPath.Scalar));
    Console.WriteLine(JsonSerializer.Serialize(scalarHashes, Gate0Json.Default.DictionaryStringString));
    return 0;
}

Console.WriteLine($"{RuntimeInformation.OSDescription} | {RuntimeInformation.ProcessArchitecture} | .NET {Environment.Version}");
IReadOnlyList<IsaPath> paths = Int8MatMul.SupportedPaths();
Console.WriteLine($"Paths: {string.Join(", ", paths)}");

// --paths-file FILE writes one line per path, "<name>\tsupported" or "<name>\tunsupported", so CI
// can check that every path ran on at least one machine. Written before --require is checked, so a
// failing machine still reports what it had.
string? pathsFile = options.Value("--paths-file");
if (pathsFile is not null)
{
    File.WriteAllText(pathsFile, string.Concat(Enum.GetValues<IsaPath>().Select(p =>
        $"{p}\t{(Int8MatMul.IsSupported(p) ? "supported" : "unsupported")}\n")));
}

// --require A,B,... fails the run if a listed path can't run here. Tests skip unsupported paths,
// so without this a CI machine that lost a path (a different CPU, a runtime switch) would still pass.
string? required = options.Value("--require");
if (required is not null)
{
    var missing = new List<string>();
    foreach (string name in required.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
    {
        if (!Enum.TryParse(name, ignoreCase: false, out IsaPath p) || !Enum.IsDefined(p))
        {
            Console.Error.WriteLine($"--require: unknown path '{name}'. Known: {string.Join(", ", Enum.GetValues<IsaPath>())}.");
            return 2;
        }
        if (!Int8MatMul.IsSupported(p)) missing.Add(name);
    }
    if (missing.Count > 0)
    {
        Console.WriteLine($"\nFAIL: required path(s) not supported on this machine: {string.Join(", ", missing)}.");
        return 1;
    }
}

Dictionary<string, string>? golden = null;
string? goldenFile = options.Value("--check");
if (goldenFile is not null)
{
    golden = JsonSerializer.Deserialize(File.ReadAllText(goldenFile), Gate0Json.Default.DictionaryStringString)!;
}

int mismatches = 0;
foreach (Gate0Case c in Gate0Case.All)
{
    string reference = c.Run(IsaPath.Scalar);
    string? expected = null;
    if (golden is not null && !golden.TryGetValue(c.Name, out expected))
    {
        Console.WriteLine($"{c.Name,-20} NOT IN GOLDEN FILE");
        mismatches++;
    }
    foreach (IsaPath path in paths)
    {
        string hash = c.Run(path);
        bool same = hash == reference && (expected is null || hash == expected);
        if (!same) mismatches++;
        Console.WriteLine($"{c.Name,-20} {path,-10} {(same ? "same" : "DIFFERENT")} {hash[..16]}");
    }
}
if (golden is not null)
{
    Console.WriteLine($"Checked against {Path.GetFileName(goldenFile)}.");
}

if (options.Has("--sweep"))
{
    Console.WriteLine();
    foreach (IsaPath path in paths)
    {
        List<string> failures = [.. Gate0Sweep.Failures(path), .. AttentionSweep.Failures(path)];
        foreach (string f in failures) Console.WriteLine($"DIFFERENT: {f}");
        mismatches += failures.Count;
        Console.WriteLine($"Sweep {path,-10} {(failures.Count == 0 ? "same" : $"{failures.Count} failures")} (lengths 0-300, max K, {Gate0Sweep.Shapes.Count} shapes x threads {string.Join("/", Gate0Sweep.ThreadCounts)}, and attention sums)");
    }
}

// Throughput: one 64 x 4096 by 4096 x 64 multiply per path, repeated, on one thread and on every core.
const int m = 64, n = 64, k = 4096, reps = 20;
var rng = new SplitMix64(42);
var a = new sbyte[m * k];
var bT = new sbyte[n * k];
rng.Fill(a);
rng.Fill(bT);
var cOut = new int[m * n];
Console.WriteLine();
int cores = Environment.ProcessorCount;
foreach (IsaPath path in paths)
{
    foreach (int threads in cores > 1 && path != IsaPath.Scalar ? new[] { 1, cores } : [1])
    {
        Int8MatMul.Multiply(path, a, bT, cOut, m, n, k, threads);
        var sw = Stopwatch.StartNew();
        for (int r = 0; r < reps; r++) Int8MatMul.Multiply(path, a, bT, cOut, m, n, k, threads);
        sw.Stop();
        double gops = 2.0 * m * n * k * reps / sw.Elapsed.TotalSeconds / 1e9;
        string label = threads == 1 ? "single thread" : $"up to {threads} threads";
        Console.WriteLine($"{path,-10} {gops,8:F2} GOP/s ({label}, informational)");
    }
}

Console.WriteLine(mismatches == 0 ? "\nPASS: every path matches the scalar reference." : $"\nFAIL: {mismatches} mismatches.");
return mismatches == 0 ? 0 : 1;

// Source-generated JSON, so the WebAssembly build, which is trimmed, keeps what it needs.
[JsonSourceGenerationOptions(WriteIndented = true)]
[JsonSerializable(typeof(Dictionary<string, string>))]
internal sealed partial class Gate0Json : JsonSerializerContext;
