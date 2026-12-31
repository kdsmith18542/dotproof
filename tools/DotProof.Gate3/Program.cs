using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Serialization;
using DotProof.Kernels;
using DotProof.Model;
using DotProof.Model.Conformance;
using DotProof.Receipts;
using DotProof.Receipts.Conformance;
using DotProof.Tools;

// Gate 3 runner: receipts and a verifier.
//
// With no command it runs the Gate 3 checks: receipts for the three built-in synthetic models and for every Gate 2 case of
// stories260K are recorded on every CPU path this machine supports and must be identical; each is sealed, written
// to JSON and read back, and verified by full replay and step by step; and a set of tampered receipts must all be
// rejected, including false receipts that the trusted key itself signed.
//
//   --model-dir DIR      where stories260K.bin and tok512.bin are (default: models); both are checked by SHA-256
//   --synthetic-only     skip the real model
//   --golden             print the golden JSON (tests/DotProof.Kernels.Tests/gate3-golden.json) and stop
//   --check FILE         fail if any case's head hash differs from FILE
//   --require A,B        fail if any of these paths is not supported here
//   --receipts-out DIR   write this run's receipts and its public key to DIR, to verify on another machine
//
// Given a command instead (keygen, record, verify, ...), it runs it exactly as the dotproof tool does; see src/DotProof.Tool.
if (args.Length > 0 && !args[0].StartsWith("--", StringComparison.Ordinal)) return Commands.Run(args, Console.Out, Console.Error);

CommandLine options;
try
{
    options = CommandLine.Parse("", args, new CommandSpec(
        ["--model-dir", "--check", "--require", "--receipts-out"],
        ["--synthetic-only", "--golden"]));
    return Conformance();
}
catch (Exception e) when (e is ArgumentException or InvalidDataException or IOException or FormatException or JsonException)
{
    Console.Error.WriteLine($"error: {e.Message}");
    return 2;
}

int Conformance()
{
    if (options.Has("--golden"))
    {
        Gate2.Loaded l = Gate2.Load(options.Value("--model-dir") ?? "models");
        var m = new ReceiptModel(l.Model, Convert.FromHexString(Gate2.ModelSha256), Convert.FromHexString(Gate2.TokenizerSha256));
        Console.WriteLine(JsonSerializer.Serialize(Golden(c => (p, t) =>
            Recorder.Record(m, l.Tokenizer.Encode(c.Prompt), c.MaxNewTokens, c.TemperatureQ16, c.Seed, c.StopAtBos, p, t)), Gate3Json.Default.Gate3Golden));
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

    // One key for the whole run, made fresh here. A real signer keeps its key; see keygen.
    var key = ReceiptSigningKey.Generate();
    Console.WriteLine($"Signing key for this run: {key.PublicKey.KeyIdHex}");
    string? outDir = options.Value("--receipts-out");
    if (outDir is not null)
    {
        Directory.CreateDirectory(outDir);
        File.WriteAllText(Path.Combine(outDir, "public-key.json"), ReceiptFile.WritePublicKey(key.PublicKey));
    }
    Action<SealedReceipt>? Keep(string name) => outDir is null ? null
        : r => File.WriteAllText(Path.Combine(outDir, Slug(name) + ".receipt.json"), ReceiptFile.Write(r));

    void Report(IEnumerable<Gate3Result> results)
    {
        foreach (Gate3Result r in results)
        {
            if (!r.Passed) failures++;
            Console.WriteLine($"  {(r.Passed ? "ok  " : "FAIL")} {r.Name}: {r.Detail}");
        }
    }

    Console.WriteLine();
    Console.WriteLine("== synthetic model (built in, pinned head hashes)");
    Report(Gate3Check.Honest("synthetic greedy", Gate3Check.SyntheticGreedy, Gate3Check.Synthetic, Gate3Check.SyntheticGreedyHead, key, Keep("synthetic greedy")));
    Report(Gate3Check.Honest("synthetic sampled", Gate3Check.SyntheticSampled, Gate3Check.Synthetic, Gate3Check.SyntheticSampledHead, key, Keep("synthetic sampled")));
    Report(Gate3Check.Tampered("synthetic sampled", Gate3Check.SyntheticSampled(supported[^1]), Gate3Check.Synthetic, key));

    Console.WriteLine();
    Console.WriteLine("== synthetic model with its own settings and stop tokens (built in, pinned head hashes)");
    Report(Gate3Check.Honest("settings greedy", Gate3Check.SettingsGreedy, Gate3Check.SyntheticSettings, Gate3Check.SettingsGreedyHead, key, Keep("settings greedy")));
    Report(Gate3Check.Honest("settings sampled", Gate3Check.SettingsSampled, Gate3Check.SyntheticSettings, Gate3Check.SettingsSampledHead, key, Keep("settings sampled")));
    Report(Gate3Check.Tampered("settings sampled", Gate3Check.SettingsSampled(supported[^1]), Gate3Check.SyntheticSettings, key));

    Console.WriteLine();
    Console.WriteLine("== the same synthetic model with 16-bit activations (built in, pinned head hashes)");
    Report(Gate3Check.Honest("split greedy", Gate3Check.SplitGreedy, Gate3Check.SyntheticSplit, Gate3Check.SplitGreedyHead, key, Keep("split greedy")));
    Report(Gate3Check.Honest("split sampled", Gate3Check.SplitSampled, Gate3Check.SyntheticSplit, Gate3Check.SplitSampledHead, key, Keep("split sampled")));
    Report(Gate3Check.Tampered("split sampled", Gate3Check.SplitSampled(supported[^1]), Gate3Check.SyntheticSplit, key));

    if (options.Has("--synthetic-only"))
        return Finish(failures);

    string dir = options.Value("--model-dir") ?? "models";
    Gate2.Loaded loaded = Gate2.Load(dir);
    var model = new ReceiptModel(loaded.Model, Convert.FromHexString(Gate2.ModelSha256), Convert.FromHexString(Gate2.TokenizerSha256));
    Func<IsaPath, int, ReceiptChain> Recording(Gate2Case c) => (p, t) =>
        Recorder.Record(model, loaded.Tokenizer.Encode(c.Prompt), c.MaxNewTokens, c.TemperatureQ16, c.Seed, c.StopAtBos, p, t);

    Gate3Golden? golden = null;
    if (options.Value("--check") is string checkFile)
    {
        golden = JsonSerializer.Deserialize(File.ReadAllText(checkFile), Gate3Json.Default.Gate3Golden)!;
        if (golden.Format != ReceiptFormat.Format) { Console.WriteLine($"Golden file is for {golden.Format}, this build writes {ReceiptFormat.Format}"); failures++; }
        foreach (string name in golden.Cases.Keys.Except(Gate2.Cases.Select(c => c.Name)))
        {
            Console.WriteLine($"{name}: MISSING from this build");
            failures++;
        }
    }

    foreach (Gate2Case c in Gate2.Cases)
    {
        Console.WriteLine();
        Console.WriteLine($"== stories260K: {c.Name}");
        string? expected = null;
        if (golden is not null)
        {
            if (golden.Cases.TryGetValue(c.Name, out Gate3GoldenCase? g)) expected = g.HeadSha256;
            else { Console.WriteLine("  FAIL not in the golden file"); failures++; }
        }
        Report(Gate3Check.Honest(c.Name, Recording(c), model, expected, key, Keep(c.Name)));
    }
    Gate2Case tamperCase = Gate2.Cases[1];
    Console.WriteLine();
    Console.WriteLine($"== stories260K tampering: {tamperCase.Name}");
    Report(Gate3Check.Tampered(tamperCase.Name, Recording(tamperCase)(supported[^1], 1), model, key));

    if (golden is not null && failures > 0)
    {
        // So a deliberate change can be reviewed and the golden file updated from the log.
        Console.WriteLine("\nGolden JSON for this build (Scalar path):");
        Console.WriteLine(JsonSerializer.Serialize(Golden(Recording), Gate3Json.Default.Gate3Golden));
    }
    if (outDir is not null) Console.WriteLine($"\nReceipts and public key written to {outDir}");
    return Finish(failures);
}

static int Finish(int failures)
{
    Console.WriteLine(failures == 0 ? "\nPASS" : $"\nFAIL: {failures} problem(s).");
    return failures == 0 ? 0 : 1;
}

static Gate3Golden Golden(Func<Gate2Case, Func<IsaPath, int, ReceiptChain>> recording) =>
    new(ReceiptFormat.Format, Gate2.ModelSha256, Gate2.TokenizerSha256, Gate2.Cases.ToDictionary(c => c.Name, c =>
    {
        ReceiptChain r = recording(c)(IsaPath.Scalar, 1);
        return new Gate3GoldenCase(Convert.ToHexStringLower(r.HeadHash()), r.Steps.Count, ReceiptFile.ReasonName(r.End.Reason));
    }));

static string Slug(string name) =>
    string.Join('-', name.ToLowerInvariant().Split(name.Where(ch => !char.IsAsciiLetterOrDigit(ch)).Distinct().ToArray(), StringSplitOptions.RemoveEmptyEntries));

/// <summary>The golden file: for each Gate 2 case, the head hash every machine's receipt must have.</summary>
internal sealed record Gate3Golden(
    [property: JsonPropertyName("format")] string Format,
    [property: JsonPropertyName("model_sha256")] string ModelSha256,
    [property: JsonPropertyName("tokenizer_sha256")] string TokenizerSha256,
    [property: JsonPropertyName("cases")] Dictionary<string, Gate3GoldenCase> Cases);

internal sealed record Gate3GoldenCase(
    [property: JsonPropertyName("head_sha256")] string HeadSha256,
    [property: JsonPropertyName("steps")] int Steps,
    [property: JsonPropertyName("stop")] string Stop);

// Source-generated, so the trimmed WebAssembly build can read and write the golden file.
[JsonSourceGenerationOptions(WriteIndented = true)]
[JsonSerializable(typeof(Gate3Golden))]
internal sealed partial class Gate3Json : JsonSerializerContext;
