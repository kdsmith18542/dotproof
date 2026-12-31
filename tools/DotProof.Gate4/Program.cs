using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Serialization;
using DotProof.Kernels;
using DotProof.Model;
using DotProof.Model.Conformance;
using DotProof.Receipts;
using DotProof.Receipts.Conformance;
using DotProof.Tools;

// Gate 4 runner: a budget planner, a tile store and signed manifests.
//
// With no command it runs the Gate 4 checks on the built-in synthetic model and on stories260K: each is split into
// content-addressed tiles and must run from them with the same bits as from memory, with every number of layers
// kept in memory and several prompt batch sizes, on every CPU path this machine supports; each run's memory,
// multiply-adds and store reads must be exactly what the planner predicted; the planner must fit every budget from
// its minimum up; a signed manifest must verify and every kind of tampering with it or the store must be caught;
// and receipts must record and verify from tiles under a memory budget.
//
//   --model-dir DIR      where stories260K.bin and tok512.bin are (default: models); both are checked by SHA-256
//   --synthetic-only     skip the real model
//   --golden             print the golden JSON (tests/DotProof.Kernels.Tests/gate4-golden.json) and stop
//   --check FILE         fail if a manifest hash or tile count differs from FILE
//   --require A,B        fail if any of these paths is not supported here
//   --manifests-out DIR  write this run's signed manifests, receipts recorded from tiles and public key to DIR
//
// Given a command instead (tiles, plan, record, verify, ...), it runs it exactly as the dotproof tool does; see src/DotProof.Tool.
if (args.Length > 0 && !args[0].StartsWith("--", StringComparison.Ordinal)) return Commands.Run(args, Console.Out, Console.Error);

CommandLine options;
try
{
    options = CommandLine.Parse("", args, new CommandSpec(
        ["--model-dir", "--check", "--require", "--manifests-out"],
        ["--synthetic-only", "--golden"]));
    return Conformance();
}
catch (Exception e) when (e is ArgumentException or InvalidDataException or IOException or FormatException or JsonException or OverflowException)
{
    Console.Error.WriteLine($"error: {e.Message}");
    return 2;
}

int Conformance()
{
    if (options.Has("--golden"))
    {
        Console.WriteLine(JsonSerializer.Serialize(Golden(Stories260K(Gate2.Load(options.Value("--model-dir") ?? "models"))), Gate4Json.Default.Gate4Golden));
        return 0;
    }

    Console.WriteLine($"{RuntimeInformation.OSDescription} | {RuntimeInformation.ProcessArchitecture} | .NET {Environment.Version}");
    IsaPath[] supported = [.. Int8MatMul.SupportedPaths()];
    Console.WriteLine($"Paths: {string.Join(", ", supported)}");
    int failures = 0;
    if (options.Value("--require") is string req)
    {
        foreach (string p in req.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (!Enum.TryParse(p, out IsaPath path)) { Console.WriteLine($"Unknown path {p}"); failures++; }
            else if (!supported.Contains(path)) { Console.WriteLine($"REQUIRED PATH MISSING: {path}"); failures++; }
        }
    }

    var key = ReceiptSigningKey.Generate();
    Console.WriteLine($"Signing key for this run: {key.PublicKey.KeyIdHex}");
    string? outDir = options.Value("--manifests-out");
    if (outDir is not null)
    {
        Directory.CreateDirectory(outDir);
        File.WriteAllText(Path.Combine(outDir, "public-key.json"), ReceiptFile.WritePublicKey(key.PublicKey));
    }

    void Report(IEnumerable<Gate4Result> results)
    {
        foreach (Gate4Result r in results)
        {
            if (!r.Passed) failures++;
            Console.WriteLine($"  {(r.Passed ? "ok  " : "FAIL")} {r.Name}: {r.Detail}");
        }
    }

    Gate4Golden? golden = null;
    if (options.Value("--check") is string checkFile)
    {
        golden = JsonSerializer.Deserialize(File.ReadAllText(checkFile), Gate4Json.Default.Gate4Golden)!;
        if (golden.Format != ManifestFormat.Format) { Console.WriteLine($"Golden file is for {golden.Format}, this build writes {ManifestFormat.Format}"); failures++; }
    }

    // Everything for one model; tampering and the planner sweep run on the scalar path's tiles only once each.
    void Run(Gate4Subject s, string? manifestSha256, int? tiles, string? logitsSha256, (int TemperatureQ16, ulong Seed, string? Head)[] receipts)
    {
        Console.WriteLine();
        Console.WriteLine($"== {s.Label}: tiles of {s.TileBytes} bytes");
        (ModelManifest m, MemoryTileStore store) = Gate4Check.Build(s);
        Report(Gate4Check.Tiles(s, m, store, manifestSha256, tiles));
        Console.WriteLine($"== {s.Label}: runs from tiles against their plans");
        Report(Gate4Check.Plans(s, m, store, logitsSha256));
        Console.WriteLine($"== {s.Label}: replays from tiles against their plans");
        Report(Gate4Check.Replays(s, m, store));
        Console.WriteLine($"== {s.Label}: budget planner");
        Report(Gate4Check.Planner(s, m));
        Console.WriteLine($"== {s.Label}: signed manifest");
        Report(Gate4Check.Manifests(s, m, store, key, outDir is null ? null
            : sm => File.WriteAllText(Path.Combine(outDir, Slug(s.Label) + ".manifest.json"), ManifestFile.Write(sm))));
        Console.WriteLine($"== {s.Label}: receipts from tiles");
        foreach ((int t, ulong seed, string? head) in receipts) Report(Gate4Check.ReceiptsFromTiles(s, m, store, key, t, seed, head));

        if (outDir is null) return;
        // A receipt recorded from tiles under the smallest budget, for the cross-verify job to check on other machines.
        (int temperature, ulong sampleSeed, _) = receipts[^1];
        var run = new RunShape(s.Prompt.Length, s.Steps, temperature > 0);
        BudgetPlan plan = BudgetPlanner.Plan(m, run, new Budget(BudgetPlanner.Memory(m.Config, m.TileBytes, run, 0, 1).Total));
        ReceiptModel tiled = ReceiptModel.FromManifest(key.Seal(m), store, plan.ResidentLayers);
        ReceiptChain chain = Recorder.Record(tiled, s.Prompt, s.Steps, temperature, sampleSeed, stopAtBos: false, supported[^1], prefillChunk: plan.PrefillChunk);
        File.WriteAllText(Path.Combine(outDir, Slug(s.Label) + ".receipt.json"), ReceiptFile.Write(key.Seal(chain)));
    }

    Run(Gate4Check.Synthetic, Gate4Check.SyntheticManifestSha256, Gate4Check.SyntheticTiles, SyntheticCheck.GreedyLogitsSha256,
        [(0, 0, Gate3Check.SyntheticGreedyHead), (SyntheticCheck.SampledTemperatureQ16, SyntheticCheck.SampledSeed, Gate3Check.SyntheticSampledHead)]);
    Run(Gate4Check.SyntheticSettings, Gate4Check.SettingsManifestSha256, Gate4Check.SettingsTiles, SyntheticSettingsCheck.GreedyLogitsSha256,
        [(0, 0, null), (SyntheticCheck.SampledTemperatureQ16, SyntheticCheck.SampledSeed, Gate3Check.SettingsSampledHead)]);

    Run(Gate4Check.SyntheticSplit, Gate4Check.SplitManifestSha256, Gate4Check.SettingsTiles, SyntheticSplitCheck.GreedyLogitsSha256,
        [(0, 0, Gate3Check.SplitGreedyHead), (SyntheticCheck.SampledTemperatureQ16, SyntheticCheck.SampledSeed, Gate3Check.SplitSampledHead)]);

    if (!options.Has("--synthetic-only"))
    {
        Gate4Subject stories = Stories260K(Gate2.Load(options.Value("--model-dir") ?? "models"));
        Gate4GoldenCase? expected = null;
        if (golden is not null && !golden.Cases.TryGetValue(stories.Label, out expected)) { Console.WriteLine($"{stories.Label}: not in the golden file"); failures++; }
        Run(stories, expected?.ManifestSha256, expected?.Tiles, null, [(0, 0, null), (FixedPoint.One, 42, null)]);
        if (golden is not null && failures > 0)
        {
            Console.WriteLine("\nGolden JSON for this build:");
            Console.WriteLine(JsonSerializer.Serialize(Golden(stories), Gate4Json.Default.Gate4Golden));
        }
    }

    if (outDir is not null) Console.WriteLine($"\nManifests, receipts and public key written to {outDir}");
    return Finish(failures);
}

static int Finish(int failures)
{
    Console.WriteLine(failures == 0 ? "\nPASS" : $"\nFAIL: {failures} problem(s).");
    return failures == 0 ? 0 : 1;
}

// stories260K for the Gate 4 checks: a short story prompt and 48 tokens, in tiles of 4 KiB.
static Gate4Subject Stories260K(Gate2.Loaded l) => new("stories260K", l.Model, Convert.FromHexString(Gate2.ModelSha256), Convert.FromHexString(Gate2.TokenizerSha256),
    Gate4Check.Stories260KTileBytes, l.Tokenizer.Encode("Once upon a time"), 48);

static Gate4Golden Golden(Gate4Subject stories)
{
    ModelManifest m = Gate4Check.Build(stories).Manifest;
    return new(ManifestFormat.Format, new()
    {
        [Gate4Check.Synthetic.Label] = new(Gate4Check.SyntheticTileBytes, Gate4Check.SyntheticTiles, Gate4Check.SyntheticManifestSha256),
        [stories.Label] = new(m.TileBytes, m.Tensors.Sum(t => t.Tiles.Count), ManifestFormat.HashHex(m)),
    });
}

static string Slug(string name) =>
    string.Join('-', name.ToLowerInvariant().Split(name.Where(ch => !char.IsAsciiLetterOrDigit(ch)).Distinct().ToArray(), StringSplitOptions.RemoveEmptyEntries));

/// <summary>The golden file: for each model, the manifest every machine must build from it.</summary>
internal sealed record Gate4Golden(
    [property: JsonPropertyName("format")] string Format,
    [property: JsonPropertyName("cases")] Dictionary<string, Gate4GoldenCase> Cases);

internal sealed record Gate4GoldenCase(
    [property: JsonPropertyName("tile_bytes")] int TileBytes,
    [property: JsonPropertyName("tiles")] int Tiles,
    [property: JsonPropertyName("manifest_sha256")] string ManifestSha256);

// Source-generated, so the trimmed WebAssembly build can read and write the golden file.
[JsonSourceGenerationOptions(WriteIndented = true)]
[JsonSerializable(typeof(Gate4Golden))]
internal sealed partial class Gate4Json : JsonSerializerContext;
