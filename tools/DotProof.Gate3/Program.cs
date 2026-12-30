using System.Globalization;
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
// Commands:
//   keygen --out DIR [--password-env VAR]
//          write a new signing-key.json and public-key.json to DIR; with --password-env VAR the signing key is
//          encrypted under the password in environment variable VAR (never taken as an argument, which shell
//          history and process lists would keep)
//   record --key FILE --out FILE MODEL (--prompt TEXT | --tokens "1 2 3") [--steps N] [--temperature-q16 N]
//          [--seed N] [--no-stop-at-bos | --stop-tokens 0,2] [--path P] [--threads N] [--password-env VAR]
//          [--activations 8|16]
//          (the run stops at BOS, or at a Hugging Face model's own stop tokens, unless told otherwise; --stop-tokens
//          lists the token ids to stop at instead; --activations is how many bits each activation is rounded to, by default
//          16 for a Hugging Face model and 8 for any other)
//   verify --trust FILE MODEL [--replay full|steps|none] [--at 0,5,-1] [--path P] [--threads N] [--verbose]
//          [--rotations F1,F2,...] [--revocations F1,F2,...] [--links F1,F2,...]
//          [--timestamps F1,F2,... --blocks FILE [--min-difficulty N]] RECEIPT...
//          (--replay steps recomputes only the steps listed in --at; -1 is the last step; --rotations resolves
//          trust from the --trust root through sealed key rotations written by the rotate command,
//          --revocations removes keys a revocation by that root lists, and --links checks the receipts, in the
//          order given, are chained by those sealed link files; --timestamps checks that every receipt has one of those
//          OpenTimestamps proofs, ending in a Bitcoin block whose header is in the --blocks file (lines of a height and the
//          header in hex, from a source you trust), and says by when it existed; the activation bits are the receipt's own, and --verbose
//          shows them)
//   revoke --key FILE --revoke KEYID[,KEYID...] --out FILE [--password-env VAR]
//          write a revocation, sealed by FILE's key, of the listed key ids (it takes effect for a verifier
//          that pins that key as a root and passes the file with --revocations)
//   link --key FILE --previous RECEIPT --next RECEIPT --out FILE [--password-env VAR]
//          write a sealed link from the previous receipt's head to the next receipt's head
//   rotate --old-key FILE --new-key FILE --out FILE [--password-env VAR]
//          write a rotation from the old key to the new key, sealed by both (the password, if either key file
//          is encrypted, is the one in VAR, for both)
//
//   stamp [--calendars URL,URL,...] FILE...
//          ask public OpenTimestamps calendars to timestamp each file, and write FILE.ots next to it (this sends a hash of
//          the file's hash over the network, and needs nothing else)
//   upgrade [--calendars URL,URL,...] FILE.ots...
//          finish each timestamp once it is in a Bitcoin block, some hours after stamp; the exit code is 1 until all are
//
// MODEL is --model-dir DIR (stories260K, checked by SHA-256), --model F --tokenizer T (any legacy llama2.c model),
// --model F --config C --tokenizer T (a Hugging Face Llama: its .safetensors file, config.json and tokenizer.json),
// or --synthetic (the built-in synthetic model). verify also knows all the synthetic models, and with --replay none
// it needs no model. verify trusts only the key in --trust (and keys a valid rotation chain leads to from it),
// never the key inside a receipt.
// Each command accepts only its own options; any other is an error, never skipped (see CommandLine).
string command = args.Length > 0 && !args[0].StartsWith("--", StringComparison.Ordinal) ? args[0] : "";
var options = new CommandLine();
try
{
    (CommandSpec spec, Func<int> run) = command switch
    {
        "" => (new CommandSpec(
            ["--model-dir", "--check", "--require", "--receipts-out"],
            ["--synthetic-only", "--golden"]), (Func<int>)Conformance),
        "keygen" => (new CommandSpec(
            ["--out", "--password-env"],
            []), KeyGen),
        "record" => (new CommandSpec(
            ["--key", "--out", "--model-dir", "--model", "--config", "--tokenizer", "--prompt", "--tokens", "--steps", "--temperature-q16", "--seed", "--stop-tokens", "--path", "--threads", "--password-env", "--activations"],
            ["--synthetic", "--no-stop-at-bos"]), RecordCommand),
        "verify" => (new CommandSpec(
            ["--trust", "--model-dir", "--model", "--config", "--tokenizer", "--replay", "--at", "--path", "--threads", "--rotations", "--revocations", "--links", "--timestamps", "--blocks", "--min-difficulty"],
            ["--synthetic", "--verbose"], Files: true), VerifyCommand),
        "rotate" => (new CommandSpec(
            ["--old-key", "--new-key", "--out", "--password-env"],
            []), RotateCommand),
        "revoke" => (new CommandSpec(
            ["--key", "--revoke", "--out", "--password-env"],
            []), RevokeCommand),
        "link" => (new CommandSpec(
            ["--key", "--previous", "--next", "--out", "--password-env"],
            []), LinkCommand),
        "stamp" => (new CommandSpec(
            ["--calendars"],
            [], Files: true), StampCommand),
        "upgrade" => (new CommandSpec(
            ["--calendars"],
            [], Files: true), UpgradeCommand),
        _ => throw new ArgumentException($"Unknown command {command}. Commands: keygen, record, verify, rotate, revoke, link, stamp, upgrade."),
    };
    options = CommandLine.Parse(command, command.Length == 0 ? args : args[1..], spec);
    return run();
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

int KeyGen()
{
    string dir = options.Value("--out") ?? throw new ArgumentException("keygen needs --out DIR.");
    Directory.CreateDirectory(dir);
    string secret = Path.Combine(dir, "signing-key.json"), pub = Path.Combine(dir, "public-key.json");
    if (File.Exists(secret) || File.Exists(pub)) throw new IOException($"{dir} already has a key; not overwriting it.");
    string? password = PasswordFromEnvironment();
    var key = ReceiptSigningKey.Generate();
    var secretFile = new FileStreamOptions { Mode = FileMode.CreateNew, Access = FileAccess.Write };
    if (!OperatingSystem.IsWindows() && !OperatingSystem.IsBrowser()) secretFile.UnixCreateMode = UnixFileMode.UserRead | UnixFileMode.UserWrite;
    using (var w = new StreamWriter(secret, secretFile)) w.Write(password is null ? ReceiptFile.WriteSigningKey(key) : ReceiptFile.WriteSigningKey(key, password));
    File.WriteAllText(pub, ReceiptFile.WritePublicKey(key.PublicKey));
    Console.WriteLine($"Key id {key.PublicKey.KeyIdHex}");
    Console.WriteLine(password is null
        ? $"Wrote {secret} (keep it secret; it is not encrypted) and {pub} (give it to verifiers)."
        : $"Wrote {secret} (encrypted under the password from the environment; keep both secret) and {pub} (give it to verifiers).");
    return 0;
}

int RecordCommand()
{
    var key = ReceiptFile.ReadSigningKey(File.ReadAllText(options.Value("--key") ?? throw new ArgumentException("record needs --key FILE.")), PasswordFromEnvironment());
    string output = options.Value("--out") ?? throw new ArgumentException("record needs --out FILE.");
    LoadedModel loaded = LoadModel() ?? throw new ArgumentException("record needs --model-dir, --model and --tokenizer, or --synthetic.");
    int[] prompt = options.Value("--tokens") is string t
        ? [.. t.Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse)]
        : loaded.Encode(options.Value("--prompt") ?? throw new ArgumentException("record needs --prompt TEXT or --tokens \"1 2 3\"."));
    ReceiptModel model = loaded.Model.WithActivationBits(options.ActivationBits(loaded.Model.Model.Config.Settings.ActivationBits));
    ReceiptChain chain = Recorder.Record(model, prompt, int.Parse(options.Value("--steps") ?? "256"), int.Parse(options.Value("--temperature-q16") ?? "0"),
        ulong.Parse(options.Value("--seed") ?? "0"), StopTokensOption(loaded.StopTokens), PathOption(), int.Parse(options.Value("--threads") ?? "1"));
    File.WriteAllText(output, ReceiptFile.Write(key.Seal(chain)));
    Console.WriteLine($"{chain.Header.Arithmetic}, {chain.Header.Settings.ActivationBits}-bit activations");
    Console.WriteLine($"{chain.Steps.Count} steps, stopped at {ReceiptFile.ReasonName(chain.End.Reason)}, head {Convert.ToHexStringLower(chain.HeadHash())}");
    Console.WriteLine(loaded.Decode(prompt[^1], chain.Steps.Select(s => s.Token).Where(x => !chain.Header.StopTokens.Contains(x))));
    Console.WriteLine($"Wrote {output}, sealed by {key.PublicKey.KeyIdHex}");
    return 0;
}

int RotateCommand()
{
    string? password = PasswordFromEnvironment();
    var oldKey = ReceiptFile.ReadSigningKey(File.ReadAllText(options.Value("--old-key") ?? throw new ArgumentException("rotate needs --old-key FILE.")), password);
    var newKey = ReceiptFile.ReadSigningKey(File.ReadAllText(options.Value("--new-key") ?? throw new ArgumentException("rotate needs --new-key FILE.")), password);
    string output = options.Value("--out") ?? throw new ArgumentException("rotate needs --out FILE.");
    SealedRotation rotation = oldKey.SealRotation(newKey);
    File.WriteAllText(output, ReceiptFile.WriteRotation(rotation));
    Console.WriteLine($"Wrote {output}: {oldKey.PublicKey.KeyIdHex[..16]} -> {newKey.PublicKey.KeyIdHex[..16]} (sealed by both keys)");
    return 0;
}

int RevokeCommand()
{
    var key = ReceiptFile.ReadSigningKey(File.ReadAllText(options.Value("--key") ?? throw new ArgumentException("revoke needs --key FILE (the issuer's signing key).")), PasswordFromEnvironment());
    string[] hexIds = (options.Value("--revoke") ?? throw new ArgumentException("revoke needs --revoke KEYID[,KEYID...]."))
        .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
    if (hexIds.Length == 0) throw new ArgumentException("--revoke names no key ids.");
    byte[][] ids = [.. hexIds.Order().Select(ParseKeyId)];
    string output = options.Value("--out") ?? throw new ArgumentException("revoke needs --out FILE.");
    SealedRevocation revocation = key.Seal(new KeyRevocation(key.PublicKey, ids));
    File.WriteAllText(output, ReceiptFile.WriteRevocation(revocation));
    Console.WriteLine($"Wrote {output}: {key.PublicKey.KeyIdHex[..16]} revokes {ids.Length} key(s) ({string.Join(", ", ids.Select(id => Convert.ToHexStringLower(id)[..12]))})");
    return 0;
}

byte[] ParseKeyId(string s) =>
    s.Length == 64 && s.All(char.IsAsciiHexDigit) ? Convert.FromHexString(s)
        : throw new ArgumentException($"--revoke value {s} is not a key id (64 hex digits).");

int LinkCommand()
{
    var key = ReceiptFile.ReadSigningKey(File.ReadAllText(options.Value("--key") ?? throw new ArgumentException("link needs --key FILE.")), PasswordFromEnvironment());
    SealedReceipt previous = ReceiptFile.Read(File.ReadAllText(options.Value("--previous") ?? throw new ArgumentException("link needs --previous RECEIPT.")));
    SealedReceipt next = ReceiptFile.Read(File.ReadAllText(options.Value("--next") ?? throw new ArgumentException("link needs --next RECEIPT.")));
    string output = options.Value("--out") ?? throw new ArgumentException("link needs --out FILE.");
    SealedReceiptLink link = key.Seal(new ReceiptLink(previous.Chain.HeadHash(), next.Chain.HeadHash()));
    File.WriteAllText(output, ReceiptFile.WriteReceiptLink(link));
    Console.WriteLine($"Wrote {output}: {Convert.ToHexStringLower(previous.Chain.HeadHash())[..16]} -> {Convert.ToHexStringLower(next.Chain.HeadHash())[..16]} sealed by {key.PublicKey.KeyIdHex[..16]}");
    return 0;
}

int StampCommand()
{
    if (OperatingSystem.IsBrowser()) throw new ArgumentException("stamp needs the network; run it outside WebAssembly.");
    if (options.Files.Count == 0) throw new ArgumentException("stamp needs at least one file.");
    foreach (string file in options.Files)
        if (File.Exists(file + ".ots")) throw new IOException($"{file}.ots already exists; not overwriting it.");
    using var calendars = new Calendars(options.List("--calendars"));
    foreach (string file in options.Files)
    {
        byte[] hash = SHA256.HashData(File.ReadAllBytes(file));
        Console.WriteLine($"{file}: SHA-256 {Convert.ToHexStringLower(hash)}");
        OtsProof proof = calendars.Stamp(hash, Console.WriteLine);
        using (var f = new FileStream(file + ".ots", FileMode.CreateNew)) f.Write(proof.ToArray());
        Console.WriteLine($"Wrote {file}.ots. It proves nothing yet: run upgrade on it in a few hours, and keep {file} exactly as it is.");
    }
    return 0;
}

int UpgradeCommand()
{
    if (OperatingSystem.IsBrowser()) throw new ArgumentException("upgrade needs the network; run it outside WebAssembly.");
    if (options.Files.Count == 0) throw new ArgumentException("upgrade needs at least one .ots file.");
    using var calendars = new Calendars(options.List("--calendars"));
    int waiting = 0;
    foreach (string file in options.Files)
    {
        OtsProof proof = OtsProof.Parse(File.ReadAllBytes(file));
        Console.WriteLine(file);
        bool wasFinished = proof.Root.Attestations().Any(a => a.Attestation.BitcoinHeight is not null);
        if (!wasFinished && !calendars.Upgrade(proof, Console.WriteLine)) { waiting++; continue; }
        if (!wasFinished)
        {
            // Read the new proof back before it replaces the old one, and replace it in one step.
            byte[] bytes = proof.ToArray();
            OtsProof.Parse(bytes);
            string part = file + ".part";
            File.WriteAllBytes(part, bytes);
            File.Move(part, file, overwrite: true);
        }
        IEnumerable<uint> heights = proof.Root.Attestations().Where(a => a.Attestation.BitcoinHeight is not null).Select(a => a.Attestation.BitcoinHeight!.Value).Distinct().Order();
        Console.WriteLine($"  Finished: Bitcoin block {string.Join(" or ", heights)}. To check it, verify needs that block's header (--blocks).");
    }
    return waiting == 0 ? 0 : 1;
}

int VerifyCommand()
{
    var trusted = ReceiptFile.ReadPublicKey(File.ReadAllText(options.Value("--trust") ?? throw new ArgumentException("verify needs --trust FILE (the signer's public key).")));
    ReplayMode mode = (options.Value("--replay") ?? "full") switch
    {
        "full" => ReplayMode.Full,
        "steps" => ReplayMode.Steps,
        "none" => ReplayMode.None,
        string other => throw new ArgumentException($"--replay is full, steps or none, not {other}."),
    };
    int[]? steps = options.Value("--at") is string s ? [.. s.Split(',').Select(int.Parse)] : null;
    if (mode == ReplayMode.Steps && steps is null) throw new ArgumentException("--replay steps needs --at 0,5,-1.");
    if (mode != ReplayMode.Steps && steps is not null) throw new ArgumentException("--at needs --replay steps.");
    var models = new List<ReceiptModel>(Gate3Check.BuiltIn);
    if (LoadModel() is LoadedModel loaded) models.Insert(0, loaded.Model);

    IReadOnlyList<ReceiptPublicKey> trustedKeys = [trusted];
    var rotations = options.List("--rotations").Select(f => ReceiptFile.ReadRotation(File.ReadAllText(f))).ToList();
    var revocations = options.List("--revocations").Select(f => ReceiptFile.ReadRevocation(File.ReadAllText(f))).ToList();
    if (rotations.Count > 0 || revocations.Count > 0)
    {
        trustedKeys = KeyRotationVerifier.Resolve(rotations, trustedKeys, revocations);
        Console.WriteLine($"Trust chain from {trusted.KeyIdHex[..16]}: {rotations.Count} rotation(s), {revocations.Count} revocation(s) -> {trustedKeys.Count} trusted key(s).");
    }

    string[] files = [.. options.Files];
    if (files.Length == 0) throw new ArgumentException("verify needs at least one receipt file.");
    string[] stampFiles = options.List("--timestamps");
    if (stampFiles.Length > 0 != options.Value("--blocks") is not null) throw new ArgumentException("--timestamps and --blocks need each other.");
    if (stampFiles.Length == 0 && options.Value("--min-difficulty") is not null) throw new ArgumentException("--min-difficulty needs --timestamps.");
    ulong minDifficulty = options.Value("--min-difficulty") is string d ? ulong.Parse(d) : TimestampVerifier.DefaultMinDifficulty;
    var stamps = stampFiles.Select(f => (File: f, Proof: OtsProof.Parse(File.ReadAllBytes(f)))).ToList();
    var blocks = options.Value("--blocks") is string b ? BitcoinHeader.ReadList(File.ReadAllText(b)) : new Dictionary<uint, BitcoinHeader>();
    Console.WriteLine($"Trusting key {trusted.KeyIdHex}; replay {mode.ToString().ToLowerInvariant()} on {PathOption()}");
    int failed = 0;
    var readReceipts = new List<SealedReceipt>();
    var receiptBytes = new List<byte[]>();
    foreach (string file in files)
    {
        VerifyResult result;
        // The bytes a timestamp is checked against are the ones the receipt is read from.
        byte[] bytes = File.ReadAllBytes(file);
        receiptBytes.Add(bytes);
        try
        {
            using var text = new StreamReader(new MemoryStream(bytes));
            SealedReceipt receipt = ReceiptFile.Read(text.ReadToEnd());
            readReceipts.Add(receipt);
            ReceiptModel? model = models.FirstOrDefault(x => x.ModelSha256.AsSpan().SequenceEqual(receipt.Chain.Header.ModelSha256))
                // Replay in the arithmetic the receipt names. An unknown name is refused by the structure check.
                ?.WithActivationBits(ModelSettings.ActivationBitsOf(receipt.Chain.Header.Arithmetic));
            int[]? spot = steps is null ? null : [.. steps.Select(i => i < 0 ? receipt.Chain.Steps.Count + i : i)];
            result = Verifier.Verify(receipt, new VerifyOptions(trustedKeys, model, mode, spot, PathOption(), int.Parse(options.Value("--threads") ?? "1")));
        }
        catch (Exception e) when (e is InvalidDataException or JsonException or ArgumentException)
        {
            result = new VerifyResult([new VerifyCheck("read", false, e.Message)]);
        }
        if (!result.Passed) failed++;
        Console.WriteLine(result.Passed ? $"PASS {file}" : $"FAIL {file}: {result.FirstFailure!.Name}: {result.FirstFailure.Detail}");
        if (options.Has("--verbose") || !result.Passed)
            foreach (VerifyCheck c in result.Checks) Console.WriteLine($"  {(c.Passed ? "ok  " : "FAIL")} {c.Name}: {c.Detail}");
    }
    bool chainFailed = false;
    if (options.List("--links") is { Length: > 0 } linkFiles)
    {
        var links = linkFiles.Select(f => ReceiptFile.ReadReceiptLink(File.ReadAllText(f))).ToList();
        VerifyResult chain = ReceiptLinkVerifier.Verify(readReceipts, links, trustedKeys);
        chainFailed = !chain.Passed;
        Console.WriteLine(chain.Passed ? "PASS receipt chain" : $"FAIL receipt chain: {chain.FirstFailure!.Name}: {chain.FirstFailure.Detail}");
        if (options.Has("--verbose") || chainFailed)
            foreach (VerifyCheck c in chain.Checks) Console.WriteLine($"  {(c.Passed ? "ok  " : "FAIL")} {c.Name}: {c.Detail}");
    }
    int undated = stamps.Count > 0 ? CheckTimestamps(files, receiptBytes, stamps, blocks, minDifficulty) : 0;
    bool ok = failed == 0 && !chainFailed && undated == 0;
    Console.WriteLine(ok ? $"\nAll {files.Length} receipt(s) verified."
        : $"\n{failed} of {files.Length} receipt(s) FAILED{(chainFailed ? ", and the receipt chain FAILED" : "")}{(undated > 0 ? $", and {undated} timestamp check(s) FAILED" : "")}.");
    return ok ? 0 : 1;
}

// Checks that every receipt has a timestamp and every timestamp is for one of the receipts. Returns how many aren't so.
int CheckTimestamps(string[] files, List<byte[]> receipts, List<(string File, OtsProof Proof)> stamps, IReadOnlyDictionary<uint, BitcoinHeader> blocks, ulong minDifficulty)
{
    int bad = 0;
    var used = new HashSet<string>();
    for (int i = 0; i < files.Length; i++)
    {
        byte[] hash = SHA256.HashData(receipts[i]);
        var mine = stamps.Where(s => s.Proof.FileSha256.AsSpan().SequenceEqual(hash)).ToList();
        if (mine.Count == 0)
        {
            bad++;
            Console.WriteLine($"FAIL timestamp of {files[i]}: none of the timestamps is for this file, or it was changed or saved again since");
        }
        foreach (var (stampFile, proof) in mine)
        {
            used.Add(stampFile);
            TimestampResult t = TimestampVerifier.Verify(receipts[i], proof, blocks, minDifficulty);
            if (!t.Result.Passed) bad++;
            Console.WriteLine(t.Result.Passed
                ? $"PASS timestamp of {files[i]}: it existed by {t.ExistedBy!.Value.UtcDateTime.ToString("yyyy-MM-dd HH:mm", CultureInfo.InvariantCulture)} UTC, give or take two hours (Bitcoin block {t.Height})"
                : $"FAIL timestamp of {files[i]}: {t.Result.FirstFailure!.Name}: {t.Result.FirstFailure.Detail}");
            if (options.Has("--verbose"))
                foreach (VerifyCheck c in t.Result.Checks) Console.WriteLine($"  {(c.Passed ? "ok  " : "FAIL")} {c.Name}: {c.Detail}");
        }
    }
    foreach (var (stampFile, _) in stamps.Where(s => !used.Contains(s.File)))
    {
        bad++;
        Console.WriteLine($"FAIL {stampFile}: it is for none of these receipts");
    }
    return bad;
}

LoadedModel? LoadModel()
{
    if (options.Has("--synthetic")) return LoadedModel.Llama2C(Gate3Check.Synthetic, SyntheticCheck.Tokenizer);
    if (options.Value("--model-dir") is string dir)
    {
        Gate2.Loaded l = Gate2.Load(dir);
        return LoadedModel.Llama2C(new ReceiptModel(l.Model, Convert.FromHexString(Gate2.ModelSha256), Convert.FromHexString(Gate2.TokenizerSha256)), l.Tokenizer);
    }
    if (options.Value("--model") is string file)
    {
        string tokFile = options.Value("--tokenizer") ?? throw new ArgumentException("--model needs --tokenizer.");
        byte[] tokBytes = File.ReadAllBytes(tokFile);
        if (options.Value("--config") is string configFile)
        {
            HuggingFaceLlama llama = HuggingFaceLlama.ParseConfig(File.ReadAllBytes(configFile));
            using SafetensorsFile weights = SafetensorsFile.Open(file);
            var tokenizer = ByteLevelTokenizer.Parse(tokBytes, llama.Config.VocabSize);
            return new LoadedModel(ReceiptModel.FromHuggingFace(weights, llama.Config, tokBytes), tokenizer.Encode, (_, tokens) => tokenizer.Decode(tokens), llama.StopTokens);
        }
        var m = ReceiptModel.FromFiles(File.ReadAllBytes(file), tokBytes);
        return LoadedModel.Llama2C(m, Tokenizer.Parse(tokBytes, m.Model.Config.VocabSize));
    }
    if (options.Value("--config") is not null) throw new ArgumentException("--config needs --model.");
    return null;
}

// The tokens record stops at: --stop-tokens, none with --no-stop-at-bos, or the model's own.
IReadOnlyList<int> StopTokensOption(IReadOnlyList<int> modelStops)
{
    if (options.Value("--stop-tokens") is not string s) return options.Has("--no-stop-at-bos") ? [] : modelStops;
    if (options.Has("--no-stop-at-bos")) throw new ArgumentException("--stop-tokens already replaces BOS; don't add --no-stop-at-bos.");
    return [.. s.Split(',').Select(int.Parse)];
}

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

/// <summary>A model to record or verify with, and its tokenizer.</summary>
/// <param name="Decode">Text of some tokens, given the token before them.</param>
/// <param name="StopTokens">The tokens the model itself stops at.</param>
internal sealed record LoadedModel(ReceiptModel Model, Func<string, int[]> Encode, Func<int, IEnumerable<int>, string> Decode, IReadOnlyList<int> StopTokens)
{
    public static LoadedModel Llama2C(ReceiptModel model, Tokenizer tokenizer) =>
        new(model, tokenizer.Encode, (previous, tokens) => tokenizer.Decode(previous, tokens.Where(t => t != Tokenizer.Bos)), DotProof.Model.StopTokens.Llama2C);
}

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
