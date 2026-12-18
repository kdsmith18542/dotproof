using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using DotProof.Kernels;
using DotProof.Kernels.Conformance;

// Gate 0 runner. Prints, for every case and every ISA path this machine supports, the SHA-256 of
// the int32 output and the throughput. With --golden it prints only the scalar reference hashes as JSON,
// which is how tests/DotProof.Kernels.Tests/gate0-golden.json is produced.
if (args.Contains("--golden"))
{
    var golden = Gate0Case.All.ToDictionary(c => c.Name, c => c.Run(IsaPath.Scalar));
    Console.WriteLine(JsonSerializer.Serialize(golden, new JsonSerializerOptions { WriteIndented = true }));
    return 0;
}

Console.WriteLine($"{RuntimeInformation.OSDescription} | {RuntimeInformation.ProcessArchitecture} | .NET {Environment.Version}");
IReadOnlyList<IsaPath> paths = Int8MatMul.SupportedPaths();
Console.WriteLine($"Paths: {string.Join(", ", paths)}");

int mismatches = 0;
foreach (Gate0Case c in Gate0Case.All)
{
    string reference = c.Run(IsaPath.Scalar);
    foreach (IsaPath path in paths)
    {
        string hash = c.Run(path);
        bool same = hash == reference;
        if (!same) mismatches++;
        Console.WriteLine($"{c.Name,-20} {path,-8} {(same ? "same" : "DIFFERENT")} {hash[..16]}");
    }
}

// Throughput: one 64 x 4096 by 4096 x 64 multiply per path, repeated.
const int m = 64, n = 64, k = 4096, reps = 20;
var rng = new SplitMix64(42);
var a = new sbyte[m * k];
var bT = new sbyte[n * k];
rng.Fill(a);
rng.Fill(bT);
var cOut = new int[m * n];
Console.WriteLine();
foreach (IsaPath path in paths)
{
    Int8MatMul.Multiply(path, a, bT, cOut, m, n, k);
    var sw = Stopwatch.StartNew();
    for (int r = 0; r < reps; r++) Int8MatMul.Multiply(path, a, bT, cOut, m, n, k);
    sw.Stop();
    double gops = 2.0 * m * n * k * reps / sw.Elapsed.TotalSeconds / 1e9;
    Console.WriteLine($"{path,-8} {gops,8:F2} GOP/s (single thread, informational)");
}

Console.WriteLine(mismatches == 0 ? "\nPASS: every path matches the scalar reference." : $"\nFAIL: {mismatches} mismatches.");
return mismatches == 0 ? 0 : 1;
