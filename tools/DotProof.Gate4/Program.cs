using System.Runtime.InteropServices;
using System.Security.Cryptography;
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
// Commands:
//   tiles --out DIR [--tile-bytes N] [--key FILE --manifest FILE] [--password-env VAR] [--activations 8|16] MODEL
//          split MODEL into tiles in DIR; with --key, also write a manifest signed by that key; the manifest fixes how
//          many bits runs round each activation to (8 unless told otherwise), and the tiles are the same either way
//   plan --manifest FILE (--prompt-tokens N | --tokens "1 2 3") [--steps N] --memory BYTES [--max-macs N] [--sampling] [--threads N]
//   verify-manifest --trust FILE [--tiles DIR] [--tile-cache BYTES] [--rotations F1,F2,...] [--revocations F1,F2,...] [--verbose] MANIFEST...
//   record --key FILE --manifest FILE --tiles DIR --out FILE (--prompt TEXT --tokenizer FILE | --tokens "1 2 3")
//          [--trust FILE] [--memory BYTES] [--steps N] [--temperature-q16 N] [--seed N] [--no-stop-at-bos | --stop-tokens 0,2] [--path P] [--threads N]
//          [--password-env VAR] [--tile-cache BYTES] [--rotations F1,F2,...] [--revocations F1,F2,...]
//          --password-env VAR gives the password of an encrypted signing key from environment variable VAR
//          (keygen is the Gate 3 runner's); without it a plain signing-key file is read as before
//   verify --trust FILE --manifest FILE --tiles DIR [--memory BYTES] [--replay full|spot|steps|none] [--at 0,5,-1] [--tile-cache BYTES]
//          [--rotations F1,F2,...] [--revocations F1,F2,...]
//          [--spot-macs N] [--spot-seed N] [--path P] [--threads N] [--verbose] RECEIPT...
//
// MODEL is --model-dir DIR (stories260K, checked by SHA-256), --model F --tokenizer T (any legacy llama2.c model),
// or --synthetic. BYTES takes a k, m or g suffix (1024s). keygen is the Gate 3 runner's; the keys are the same.
// record and verify run the model from the tiles in DIR, never from a model file, under the memory budget given
// (default: no limit), and check the manifest against the trusted key first (record trusts its own key unless
// --trust says otherwise). --replay spot recomputes steps the verifier picks at random within --spot-macs
// multiply-adds (default: a quarter of the whole run's). --tile-cache BYTES puts a byte-bounded in-memory LRU
// cache in front of the tile directory, shared by every receipt this invocation checks. --rotations and
// --revocations resolve the --trust root (record's own key when --trust is absent) through the Gate 3 runner's
// rotation and revocation files, for the manifest check and, in verify, for the receipt check too.
// Each command accepts only its own options; any other is an error, never skipped (see CommandLine).
string command = args.Length > 0 && !args[0].StartsWith("--", StringComparison.Ordinal) ? args[0] : "";
var options = new CommandLine();
try
{
    (CommandSpec spec, Func<int> run) = command switch
    {
        "" => (new CommandSpec(
            ["--model-dir", "--check", "--require", "--manifests-out"],
            ["--synthetic-only", "--golden"]), (Func<int>)Conformance),
        "tiles" => (new CommandSpec(
            ["--out", "--tile-bytes", "--key", "--manifest", "--password-env", "--model-dir", "--model", "--tokenizer", "--activations"],
            ["--synthetic"]), TilesCommand),
        "plan" => (new CommandSpec(
            ["--manifest", "--prompt-tokens", "--tokens", "--steps", "--memory", "--max-macs", "--threads"],
            ["--sampling"]), PlanCommand),
        "verify-manifest" => (new CommandSpec(
            ["--trust", "--tiles", "--tile-cache", "--rotations", "--revocations"],
            ["--verbose"], Files: true), VerifyManifestCommand),
        "record" => (new CommandSpec(
            ["--key", "--manifest", "--tiles", "--out", "--prompt", "--tokenizer", "--tokens", "--trust", "--memory", "--steps", "--temperature-q16", "--seed", "--stop-tokens", "--path", "--threads", "--password-env", "--tile-cache", "--rotations", "--revocations"],
            ["--no-stop-at-bos"]), RecordCommand),
        "verify" => (new CommandSpec(
            ["--trust", "--manifest", "--tiles", "--memory", "--replay", "--at", "--tile-cache", "--rotations", "--revocations", "--spot-macs", "--spot-seed", "--path", "--threads"],
            ["--verbose"], Files: true), VerifyCommand),
        _ => throw new ArgumentException($"Unknown command {command}. Commands: tiles, plan, verify-manifest, record, verify."),
    };
    options = CommandLine.Parse(command, command.Length == 0 ? args : args[1..], spec);
    return run();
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

int TilesCommand()
{
    string dir = options.Value("--out") ?? throw new ArgumentException("tiles needs --out DIR.");
    int tileBytes = options.Value("--tile-bytes") is string tb ? int.Parse(tb) : TileLayout.DefaultTileBytes;
    (QuantizedModel model, byte[] modelSha, byte[] tokSha, _) = LoadModel() ?? throw new ArgumentException("tiles needs --model-dir, --model and --tokenizer, or --synthetic.");
    var store = new DirectoryTileStore(dir);
    model = model.WithActivationBits(options.ActivationBits(8));
    ModelManifest m = ModelManifest.Build(model, modelSha, tokSha, store, tileBytes);
    Console.WriteLine($"{m.Tensors.Sum(t => t.Tiles.Count)} tiles of up to {m.TileBytes} bytes in {dir}; manifest {ManifestFormat.HashHex(m)}");
    if (options.Value("--key") is string keyFile)
    {
        var key = ReceiptFile.ReadSigningKey(File.ReadAllText(keyFile), PasswordFromEnvironment());
        string output = options.Value("--manifest") ?? throw new ArgumentException("--key needs --manifest FILE.");
        File.WriteAllText(output, ManifestFile.Write(key.Seal(m)));
        Console.WriteLine($"Wrote {output}, sealed by {key.PublicKey.KeyIdHex}");
    }
    return 0;
}

int PlanCommand()
{
    ModelManifest m = ManifestFile.Read(File.ReadAllText(options.Value("--manifest") ?? throw new ArgumentException("plan needs --manifest FILE."))).Manifest;
    int prompt = options.Value("--tokens") is string t ? t.Split(' ', StringSplitOptions.RemoveEmptyEntries).Length
        : int.Parse(options.Value("--prompt-tokens") ?? throw new ArgumentException("plan needs --prompt-tokens N or --tokens \"1 2 3\"."));
    var run = new RunShape(prompt, int.Parse(options.Value("--steps") ?? "256"), options.Has("--sampling"), ThreadsOption());
    BudgetPlan plan = BudgetPlanner.Plan(m, run, new Budget(Bytes(options.Value("--memory") ?? throw new ArgumentException("plan needs --memory BYTES.")),
        options.Value("--max-macs") is string macs ? long.Parse(macs) : null));
    Console.WriteLine("(planned from the manifest's config alone; its seal is not checked)");
    PrintPlan(m, run, plan);
    return plan.Fits ? 0 : 1;
}

int VerifyManifestCommand()
{
    var trusted = ReceiptFile.ReadPublicKey(File.ReadAllText(options.Value("--trust") ?? throw new ArgumentException("verify-manifest needs --trust FILE (the signer's public key).")));
    IReadOnlyList<ReceiptPublicKey> trustedKeys = ResolveTrust(trusted);
    ITileStore? store = options.Value("--tiles") is not null ? OpenStore() : null;
    string[] files = [.. options.Files];
    if (files.Length == 0) throw new ArgumentException("verify-manifest needs at least one manifest file.");
    Console.WriteLine($"Trusting key {trusted.KeyIdHex}; {(store is null ? "not reading tiles" : "reading every tile")}");
    int failed = 0;
    foreach (string file in files)
    {
        VerifyResult result;
        try { result = ManifestVerifier.Verify(ManifestFile.Read(File.ReadAllText(file)), new ManifestVerifyOptions(trustedKeys, store)); }
        catch (Exception e) when (e is InvalidDataException or JsonException or ArgumentException)
        {
            result = new VerifyResult([new VerifyCheck("read", false, e.Message)]);
        }
        if (!result.Passed) failed++;
        PrintResult(file, result);
    }
    Console.WriteLine(failed == 0 ? $"\nAll {files.Length} manifest(s) verified." : $"\n{failed} of {files.Length} manifest(s) FAILED.");
    PrintCache(store);
    return failed == 0 ? 0 : 1;
}

int RecordCommand()
{
    var key = ReceiptFile.ReadSigningKey(File.ReadAllText(options.Value("--key") ?? throw new ArgumentException("record needs --key FILE.")), PasswordFromEnvironment());
    string output = options.Value("--out") ?? throw new ArgumentException("record needs --out FILE.");
    ReceiptPublicKey trusted = options.Value("--trust") is string trust ? ReceiptFile.ReadPublicKey(File.ReadAllText(trust)) : key.PublicKey;
    (SealedManifest manifest, ITileStore store) = TrustedManifest(ResolveTrust(trusted));
    ModelManifest m = manifest.Manifest;
    Tokenizer? tokenizer = null;
    int[] prompt;
    if (options.Value("--tokens") is string t) prompt = [.. t.Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse)];
    else
    {
        byte[] tok = File.ReadAllBytes(options.Value("--tokenizer") ?? throw new ArgumentException("record needs --tokens \"1 2 3\", or --prompt TEXT and --tokenizer FILE."));
        if (!SHA256.HashData(tok).AsSpan().SequenceEqual(m.TokenizerSha256)) throw new InvalidDataException("The tokenizer file is not the one the manifest names.");
        tokenizer = Tokenizer.Parse(tok, m.Config.VocabSize);
        prompt = tokenizer.Encode(options.Value("--prompt") ?? throw new ArgumentException("--tokenizer needs --prompt TEXT."));
    }
    int steps = int.Parse(options.Value("--steps") ?? "256"), temperature = int.Parse(options.Value("--temperature-q16") ?? "0");
    var run = new RunShape(prompt.Length, steps, temperature > 0, ThreadsOption());
    BudgetPlan plan = BudgetPlanner.Plan(m, run, new Budget(options.Value("--memory") is string mem ? Bytes(mem) : long.MaxValue));
    PrintPlan(m, run, plan);
    if (!plan.Fits) return 1;
    var model = ReceiptModel.FromManifest(manifest, store, plan.ResidentLayers);
    ReceiptChain chain = Recorder.Record(model, prompt, steps, temperature, ulong.Parse(options.Value("--seed") ?? "0"),
        StopTokensOption(m), PathOption(), ThreadsOption(), plan.PrefillChunk);
    File.WriteAllText(output, ReceiptFile.Write(key.Seal(chain)));
    var weights = (TiledWeights)model.Model;
    Console.WriteLine($"{chain.Steps.Count} steps, stopped at {ReceiptFile.ReasonName(chain.End.Reason)}, head {Convert.ToHexStringLower(chain.HeadHash())}");
    Console.WriteLine($"Read {weights.TilesRead} tiles ({weights.BytesRead} bytes, with one pass to hash the integer model); streamed layers loaded {weights.LayerLoads} times");
    if (tokenizer is not null) Console.WriteLine(tokenizer.Decode(prompt[^1], chain.Steps.Select(s => s.Token).Where(x => x != Tokenizer.Bos && !chain.Header.StopTokens.Contains(x))));
    Console.WriteLine($"Wrote {output}, sealed by {key.PublicKey.KeyIdHex}");
    PrintCache(store);
    return 0;
}

int VerifyCommand()
{
    var trusted = ReceiptFile.ReadPublicKey(File.ReadAllText(options.Value("--trust") ?? throw new ArgumentException("verify needs --trust FILE (the signer's public key).")));
    string replay = options.Value("--replay") ?? "full";
    if (replay is not ("full" or "spot" or "steps" or "none")) throw new ArgumentException($"--replay is full, spot, steps or none, not {replay}.");
    int[]? at = options.Value("--at") is string s ? [.. s.Split(',').Select(int.Parse)] : null;
    if (replay == "steps" && at is null) throw new ArgumentException("--replay steps needs --at 0,5,-1.");
    if (replay != "steps" && at is not null) throw new ArgumentException("--at needs --replay steps.");
    if (replay != "spot" && (options.Value("--spot-macs") ?? options.Value("--spot-seed")) is not null) throw new ArgumentException("--spot-macs and --spot-seed need --replay spot.");
    IReadOnlyList<ReceiptPublicKey> trustedKeys = ResolveTrust(trusted);
    (SealedManifest manifest, ITileStore store) = TrustedManifest(trustedKeys);
    ModelManifest m = manifest.Manifest;
    long memory = options.Value("--memory") is string mem ? Bytes(mem) : long.MaxValue;
    ulong spotSeed = options.Value("--spot-seed") is string ss ? ulong.Parse(ss) : BitConverter.ToUInt64(RandomNumberGenerator.GetBytes(8));

    string[] files = [.. options.Files];
    if (files.Length == 0) throw new ArgumentException("verify needs at least one receipt file.");
    Console.WriteLine($"Trusting key {trusted.KeyIdHex}; model from tiles; replay {replay} on {PathOption()}");
    int failed = 0;
    foreach (string file in files)
    {
        VerifyResult result;
        try
        {
            SealedReceipt receipt = ReceiptFile.Read(File.ReadAllText(file));
            ReceiptHeader h = receipt.Chain.Header;
            if (!h.ModelSha256.AsSpan().SequenceEqual(m.ModelSha256))
                throw new InvalidDataException("The receipt is for another model than the manifest names.");
            int count = receipt.Chain.Steps.Count;
            var run = new RunShape(h.PromptTokens.Length, Math.Max(1, count), h.TemperatureQ16 > 0, ThreadsOption(), Replay: replay == "full");
            BudgetPlan plan = BudgetPlanner.Plan(m, run, new Budget(memory));
            Console.WriteLine($"{file}: {plan.ResidentLayers} of {m.Config.Layers} layers resident, {(run.Replay ? "" : "prompt ")}batches of {plan.PrefillChunk}, {plan.Memory.Total} bytes");
            if (!plan.Fits) throw new ArgumentException($"Can't replay within the budget: {plan.Reason}.");
            ReceiptModel model = ReceiptModel.FromManifest(manifest, store, plan.ResidentLayers);
            (ReplayMode mode, int[]? steps) = replay switch
            {
                "full" => (ReplayMode.Full, null),
                "none" => (ReplayMode.None, null),
                "steps" => (ReplayMode.Steps, at!.Select(i => i < 0 ? count + i : i).ToArray()),
                _ => (ReplayMode.Steps, SpotSteps(m, h, count, spotSeed)),
            };
            result = Verifier.Verify(receipt, new VerifyOptions(trustedKeys, model, mode, steps, PathOption(), ThreadsOption(), plan.PrefillChunk));
        }
        catch (Exception e) when (e is InvalidDataException or JsonException or ArgumentException or TileException)
        {
            result = new VerifyResult([new VerifyCheck(e is TileException ? "tiles" : "read", false, e.Message)]);
        }
        if (!result.Passed) failed++;
        PrintResult(file, result);
    }
    Console.WriteLine(failed == 0 ? $"\nAll {files.Length} receipt(s) verified." : $"\n{failed} of {files.Length} receipt(s) FAILED.");
    PrintCache(store);
    return failed == 0 ? 0 : 1;
}

int[] SpotSteps(ModelManifest m, ReceiptHeader h, int count, ulong seed)
{
    long budget = options.Value("--spot-macs") is string macs ? long.Parse(macs) : BudgetPlanner.Macs(m.Config, h.PromptTokens.Length, count).Total / 4;
    (int[] steps, long used) = SpotCheck.Pick(m.Config, h.PromptTokens.Length, count, budget, seed);
    Console.WriteLine($"  spot check: steps {string.Join(",", steps)} ({used} of {budget} multiply-adds)");
    if (steps.Length == 0) throw new ArgumentException($"No step fits in {budget} multiply-adds; recomputing step 0 takes {BudgetPlanner.StepMacs(m.Config, h.PromptTokens.Length, 0)}.");
    return steps;
}

// Resolves the pinned root through --rotations/--revocations, exactly as the Gate 3 runner's verify does.
IReadOnlyList<ReceiptPublicKey> ResolveTrust(ReceiptPublicKey root)
{
    var rotations = options.List("--rotations").Select(f => ReceiptFile.ReadRotation(File.ReadAllText(f))).ToList();
    var revocations = options.List("--revocations").Select(f => ReceiptFile.ReadRevocation(File.ReadAllText(f))).ToList();
    if (rotations.Count == 0 && revocations.Count == 0) return [root];
    var trusted = KeyRotationVerifier.Resolve(rotations, [root], revocations);
    Console.WriteLine($"Trust chain from {root.KeyIdHex[..16]}: {rotations.Count} rotation(s), {revocations.Count} revocation(s) -> {trusted.Count} trusted key(s).");
    return trusted;
}

// Reads --manifest and checks it against the trusted keys; the tiles in --tiles are checked as they are read.
(SealedManifest, ITileStore) TrustedManifest(IReadOnlyList<ReceiptPublicKey> trusted)
{
    SealedManifest manifest = ManifestFile.Read(File.ReadAllText(options.Value("--manifest") ?? throw new ArgumentException($"{command} needs --manifest FILE.")));
    VerifyResult v = ManifestVerifier.Verify(manifest, new ManifestVerifyOptions(trusted));
    if (!v.Passed) throw new InvalidDataException($"The manifest is not trusted: {v.FirstFailure!.Name}: {v.FirstFailure.Detail}.");
    return (manifest, OpenStore());
}

// The tile directory, with the --tile-cache LRU in front of it when given.
ITileStore OpenStore()
{
    string dir = options.Value("--tiles") ?? throw new ArgumentException($"{command} needs --tiles DIR.");
    return options.Value("--tile-cache") is string s ? new CachingTileStore(new DirectoryTileStore(dir), Bytes(s)) : new DirectoryTileStore(dir);
}

void PrintCache(ITileStore? store)
{
    if (store is CachingTileStore c)
        Console.WriteLine($"Tile cache: {c.Hits} hits, {c.UnderlyingTilesRead} tiles ({c.UnderlyingBytesRead} bytes) read from the store, {c.CachedBytes} of {c.CapacityBytes} bytes cached");
}

void PrintPlan(ModelManifest m, RunShape run, BudgetPlan p)
{
    MemoryUse u = p.Memory;
    Console.WriteLine(p.Fits ? $"Fits: {p.ResidentLayers} of {m.Config.Layers} layers in memory, prompt in batches of {p.PrefillChunk}" : $"Does not fit: {p.Reason}");
    Console.WriteLine($"  memory  {u.Total} bytes (minimum {p.MinimumBytes}): weights {u.Weights} (layers {u.ResidentLayers}, layer buffer {u.LayerBuffer}, tile buffer {u.TileBuffer}), "
        + $"key/value cache {u.KeyValueCache}, activations {u.Activations}, scratch {u.Scratch}, logits {u.Logits}, sampler {u.Sampler}");
    Console.WriteLine($"  compute {p.TotalMacs} multiply-adds ({p.MatMulMacs} in matrices, {p.AttentionMacs} in attention) over {p.ForwardCalls} forward calls"
        + (p.MaxNewTokensWithinMacs < BudgetPlanner.Steps(m.Config, run) ? $"; {p.MaxNewTokensWithinMacs} tokens fit the limit" : ""));
    Console.WriteLine($"  reads   {p.RunBytesRead} bytes in {p.RunTilesRead} tiles for the run, {p.CheckBytesRead} bytes in {p.CheckTilesRead} tiles to check the integer model's hash");
}

void PrintResult(string file, VerifyResult result)
{
    Console.WriteLine(result.Passed ? $"PASS {file}" : $"FAIL {file}: {result.FirstFailure!.Name}: {result.FirstFailure.Detail}");
    if (options.Has("--verbose") || !result.Passed)
        foreach (VerifyCheck c in result.Checks) Console.WriteLine($"  {(c.Passed ? "ok  " : "FAIL")} {c.Name}: {c.Detail}");
}

(QuantizedModel Model, byte[] ModelSha256, byte[] TokenizerSha256, Tokenizer Tokenizer)? LoadModel()
{
    if (options.Has("--synthetic"))
        return (SyntheticCheck.Model, Gate3Check.Synthetic.ModelSha256, Gate3Check.Synthetic.TokenizerSha256, SyntheticCheck.Tokenizer);
    if (options.Value("--model-dir") is string dir)
    {
        Gate2.Loaded l = Gate2.Load(dir);
        return (l.Model, Convert.FromHexString(Gate2.ModelSha256), Convert.FromHexString(Gate2.TokenizerSha256), l.Tokenizer);
    }
    if (options.Value("--model") is string file)
    {
        string tokFile = options.Value("--tokenizer") ?? throw new ArgumentException("--model needs --tokenizer.");
        byte[] bytes = File.ReadAllBytes(file), tok = File.ReadAllBytes(tokFile);
        var ck = Llama2Checkpoint.Parse(bytes);
        return (QuantizedModel.FromCheckpoint(ck), SHA256.HashData(bytes), SHA256.HashData(tok), Tokenizer.Parse(tok, ck.Config.VocabSize));
    }
    return null;
}

static long Bytes(string s)
{
    s = s.Trim().ToLowerInvariant();
    long scale = s.EndsWith('k') ? 1L << 10 : s.EndsWith('m') ? 1L << 20 : s.EndsWith('g') ? 1L << 30 : 1;
    long n = long.Parse(scale == 1 ? s : s[..^1]);
    if (n < 0) throw new ArgumentException($"A memory budget can't be negative: {s}.");
    return checked(n * scale);
}

// The tokens record stops at: --stop-tokens, none with --no-stop-at-bos, or the manifest's.
IReadOnlyList<int> StopTokensOption(ModelManifest m)
{
    if (options.Value("--stop-tokens") is not string s) return options.Has("--no-stop-at-bos") ? [] : m.StopTokens;
    if (options.Has("--no-stop-at-bos")) throw new ArgumentException("--stop-tokens already replaces the manifest's stop tokens; don't add --no-stop-at-bos.");
    return [.. s.Split(',').Select(int.Parse)];
}

int ThreadsOption() => int.Parse(options.Value("--threads") ?? "1");

IsaPath PathOption()
{
    string? p = options.Value("--path");
    if (p is null) return Int8MatMul.SupportedPaths().Last();
    if (!Enum.TryParse(p, out IsaPath path) || !Int8MatMul.IsSupported(path)) throw new ArgumentException($"Path {p} is not supported here.");
    return path;
}

// The password for an encrypted signing key, from the environment variable --password-env names.
string? PasswordFromEnvironment()
{
    if (options.Value("--password-env") is not string name) return null;
    return Environment.GetEnvironmentVariable(name) is { Length: > 0 } password ? password
        : throw new ArgumentException($"--password-env {name} names an environment variable that is not set or is empty.");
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
