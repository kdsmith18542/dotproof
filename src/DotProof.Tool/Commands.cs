using System.Reflection;
using System.Text.Json;
using DotProof.Kernels;
using DotProof.Receipts;

namespace DotProof.Tools;

/// <summary>
/// The dotproof command line. The tool runs it, and so do the Gate 3 and Gate 4 runners when they are given a command, so
/// what CI checks with the runners is what the tool does.
/// </summary>
/// <remarks>
/// Exit codes: 0 for success; 1 when a check fails, a run doesn't fit its budget or a timestamp isn't finished; 2 when the
/// command can't be carried out as given. An option that would have no effect is an error, never skipped, because a verifier
/// could take it for a check that was made.
/// </remarks>
internal sealed partial class Commands
{
    private readonly CommandLine _options;
    private readonly TextWriter _out;

    private Commands(CommandLine options, TextWriter output) => (_options, _out) = (options, output);

    /// <summary>Runs one command and returns the exit code.</summary>
    public static int Run(string[] args, TextWriter output, TextWriter errors)
    {
        Command? command = null;
        try
        {
            switch (args)
            {
                case []:
                    // A script whose command came out empty must not look like a success.
                    WriteOverview(errors);
                    return 2;
                case ["--help" or "-h"]:
                    WriteOverview(output);
                    return 0;
                case ["--version"]:
                    output.WriteLine(Version());
                    return 0;
            }
            command = All.FirstOrDefault(c => c.Name == args[0])
                ?? throw new ArgumentException($"Unknown command {args[0]}. Commands: {string.Join(", ", All.Select(c => c.Name))}.");
            if (args is [_, "--help" or "-h"])
            {
                command.WriteHelp(output);
                return 0;
            }
            // Help in the middle of a real command would end it with exit code 0 and nothing done.
            if (args[^1] is "--help" or "-h" && !CommandLine.IsFreeText(args[^2])) throw new ArgumentException($"{args[^1]} takes no other arguments.");
            var commands = new Commands(CommandLine.Parse(command.Name, args[1..], command.Spec), output);
            try { return command.Run(commands); }
            finally { if (!OperatingSystem.IsBrowser()) commands._web?.Dispose(); }
        }
        catch (CheckFailedException e)
        {
            output.WriteLine($"FAIL {e.Message}");
            return 1;
        }
        catch (ArgumentException e)
        {
            // The library adds the name of its own parameter, which means nothing here.
            errors.WriteLine($"error: {(e.ParamName is null ? e.Message : e.Message.Replace($" (Parameter '{e.ParamName}')", ""))}");
            errors.WriteLine($"Run dotproof {(command is null ? "" : command.Name + " ")}--help for usage.");
            return 2;
        }
        catch (Exception e) when (e is InvalidDataException or IOException or UnauthorizedAccessException or FormatException or OverflowException or JsonException)
        {
            errors.WriteLine($"error: {e.Message}");
            return 2;
        }
    }

    private static void WriteOverview(TextWriter w)
    {
        w.WriteLine("Run a small language model and get a signed receipt that anyone can check by running it again.");
        w.WriteLine();
        w.WriteLine("Usage: dotproof COMMAND [OPTIONS]");
        w.WriteLine();
        w.WriteLine("Commands:");
        foreach (Command c in All) Command.WriteRow(w, c.Name, c.Summary);
        w.WriteLine();
        w.WriteLine("Options:");
        Command.WriteRow(w, "--help", "show this help, or a command's: dotproof COMMAND --help");
        Command.WriteRow(w, "--version", "show the version");
        w.WriteLine();
        w.WriteLine("A first receipt, with a small built-in test model that needs no download:");
        w.WriteLine("  dotproof keygen --out keys");
        w.WriteLine("  dotproof record --key keys/signing-key.json --synthetic --prompt \"Once upon a time\" --steps 16 --out first.receipt.json");
        w.WriteLine("  dotproof verify --trust keys/public-key.json --synthetic first.receipt.json");
        w.WriteLine();
        w.WriteLine("Exit codes: 0 success; 1 a check failed, a run doesn't fit or a timestamp isn't finished; 2 the command couldn't run.");
        w.WriteLine("Documentation: https://github.com/kdsmith18542/dotproof");
    }

    // The version, the commit it was built from and the .NET it runs on.
    private static string Version()
    {
        string[] parts = (typeof(Commands).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? "unknown").Split('+');
        return $"dotproof {parts[0]} ({(parts.Length > 1 ? $"commit {parts[1]}, " : "")}.NET {Environment.Version})";
    }

    // Reading options

    private string Need(string option, string? what = null) =>
        _options.Value(option) ?? throw new ArgumentException($"{option} is required{(what is null ? "" : $": {what}")}.");

    private bool Given(string option) => _options.Value(option) is not null || _options.Has(option);

    // Fails if any of these options is given without what makes it count.
    private void OnlyWith(string needed, bool present, params string[] options)
    {
        if (!present && options.FirstOrDefault(Given) is string extra) throw new ArgumentException($"{extra} needs {needed}.");
    }

    private void NotTogether(string a, string b)
    {
        if (Given(a) && Given(b)) throw new ArgumentException($"{a} and {b} can't be used together.");
    }

    private long Number(string option, long otherwise, long least, long most = int.MaxValue)
    {
        if (_options.Value(option) is not string text) return otherwise;
        if (!long.TryParse(text, out long n)) throw new ArgumentException($"{option} is a whole number, not {text}.");
        return n >= least && n <= most ? n : throw new ArgumentException($"{option} is from {least} to {most}, not {text}.");
    }

    private ulong Unsigned(string option, ulong otherwise) => _options.Value(option) is not string text ? otherwise
        : ulong.TryParse(text, out ulong n) ? n : throw new ArgumentException($"{option} is a whole number of at least 0, not {text}.");

    private int[] Integers(string option, char separator) =>
        [.. Need(option).Split(separator, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(s => int.TryParse(s, out int n) ? n : throw new ArgumentException($"{option} takes whole numbers, not {s}."))];

    // A number of bytes with an optional k, m or g suffix.
    private long Bytes(string option)
    {
        string text = Need(option).Trim();
        int shift = char.ToLowerInvariant(text[^1]) switch { 'k' => 10, 'm' => 20, 'g' => 30, _ => 0 };
        return long.TryParse(shift == 0 ? text : text[..^1], out long n) && n >= 0 && n <= long.MaxValue >> shift ? n << shift
            : throw new ArgumentException($"{option} is a number of bytes such as 200k, 64m or 2g, not {text}.");
    }

    private int Threads() => (int)Number("--threads", 1, 1);

    private IsaPath CpuPath()
    {
        if (_options.Value("--path") is not string name) return Int8MatMul.SupportedPaths().Last();
        return Int8MatMul.SupportedPaths().Select(p => (IsaPath?)p).FirstOrDefault(p => p.ToString() == name)
            ?? throw new ArgumentException($"Path {name} is not supported here. Supported: {string.Join(", ", Int8MatMul.SupportedPaths())}.");
    }

    // Reading files

    // Reading JSON takes many times the file's size in memory, so files that may come from anyone have a limit. Receipts and
    // manifests grow with the run and the model: a step takes about 400 bytes and a tile about 80.
    private const int MaxSmallFile = 16 << 20, MaxLargeFile = 128 << 20;

    // Reads a whole file, but stops at the limit. The length isn't enough to go by: a pipe has none.
    private static byte[] ReadBytes(string file, int most)
    {
        using FileStream f = File.OpenRead(file);
        var content = new MemoryStream();
        byte[] buffer = new byte[1 << 16];
        bool tooLarge = f.CanSeek && f.Length > most;
        for (int n; !tooLarge && (n = f.Read(buffer)) > 0; tooLarge = content.Length > most) content.Write(buffer, 0, n);
        return tooLarge ? throw new InvalidDataException($"{file} is too large: at most {most} bytes are read.") : content.ToArray();
    }

    private static string Text(byte[] content)
    {
        using var reader = new StreamReader(new MemoryStream(content));
        return reader.ReadToEnd();
    }

    // Reads a file, naming it if its contents are wrong.
    private static T ReadFile<T>(string file, Func<string, T> parse, int most = MaxSmallFile)
    {
        string text = Text(ReadBytes(file, most));
        try { return parse(text); }
        catch (Exception e) when (e is InvalidDataException or JsonException or FormatException or ArgumentException)
        {
            throw new InvalidDataException($"{file}: {e.Message}", e);
        }
    }

    private ReceiptPublicKey TrustedKey() => ReadFile(Need("--trust", "the public key you trust"), ReceiptFile.ReadPublicKey);

    private ReceiptSigningKey SigningKey(string option = "--key")
    {
        string? password = Password();
        return ReadFile(Need(option, "a signing key"), text => ReceiptFile.ReadSigningKey(text, password));
    }

    // The password for a signing key, from the environment variable --password-env names.
    private string? Password()
    {
        if (_options.Value("--password-env") is not string name) return null;
        return Environment.GetEnvironmentVariable(name) is { Length: > 0 } password ? password
            : throw new ArgumentException($"--password-env {name} names an environment variable that is not set or is empty.");
    }

    // The keys trusted from the root through --rotations and --revocations.
    private IReadOnlyList<ReceiptPublicKey> ResolveTrust(ReceiptPublicKey root)
    {
        var rotations = _options.List("--rotations").Select(f => ReadFile(f, ReceiptFile.ReadRotation)).ToList();
        var revocations = new List<SealedRevocation>();
        foreach (string file in _options.List("--revocations"))
        {
            SealedRevocation r = ReadFile(file, ReceiptFile.ReadRevocation);
            // The library ignores a list that doesn't count. Here that would leave a key trusted that the caller means to drop.
            string? problem = !r.Revocation.Issuer.SameKey(root) ? $"it is from key {r.Revocation.Issuer.KeyIdHex[..16]}, and only the trusted root {root.KeyIdHex[..16]} can revoke keys"
                : r.SealValid() ? null : "its seal is INVALID";
            if (problem is not null) throw new CheckFailedException($"{file}: this revocation list doesn't count, so nothing was checked: {problem}");
            revocations.Add(r);
        }
        if (rotations.Count == 0 && revocations.Count == 0) return [root];
        IReadOnlyList<ReceiptPublicKey> trusted = KeyRotationVerifier.Resolve(rotations, [root], revocations);
        _out.WriteLine($"Trust from {root.KeyIdHex[..16]} through {rotations.Count} rotation(s) and {revocations.Count} revocation(s): {trusted.Count} trusted key(s).");
        WarnOfSuccessors(root, trusted, rotations, revocations);
        return trusted;
    }

    // Names the keys that are trusted only because a key that is now revoked handed trust to them. A thief can do that too.
    // A root that revoked itself has retired in favour of its successor, so that is no reason to warn.
    private void WarnOfSuccessors(ReceiptPublicKey root, IReadOnlyList<ReceiptPublicKey> trusted, List<SealedRotation> rotations, List<SealedRevocation> revocations)
    {
        if (revocations.Count == 0) return;
        var revoked = revocations.SelectMany(r => r.Revocation.RevokedKeyIds).Select(Convert.ToHexStringLower).ToHashSet();
        foreach (ReceiptPublicKey key in trusted.Where(k => !k.SameKey(root)))
        {
            var from = rotations.Where(r => r.Rotation.NewKey.SameKey(key) && r.OldSealValid() && r.NewSealValid()).Select(r => r.Rotation.OldKey).ToList();
            if (from.Any(k => k.SameKey(root) || trusted.Any(t => t.SameKey(k)))) continue;
            if (from.FirstOrDefault(k => revoked.Contains(k.KeyIdHex)) is { } old)
                _out.WriteLine($"Warning: key {key.KeyIdHex} is still trusted, but only through key {old.KeyIdHex[..16]}, which is revoked. If you don't know it, have the root revoke it too.");
        }
    }

    // Reporting checks

    private void Report(string what, VerifyResult result, string passed = "")
    {
        _out.WriteLine(result.Passed ? $"PASS {what}{passed}" : $"FAIL {what}: {result.FirstFailure!.Name}: {result.FirstFailure.Detail}");
        if (_options.Has("--verbose") || !result.Passed)
            foreach (VerifyCheck c in result.Checks) _out.WriteLine($"  {(c.Passed ? "ok  " : "FAIL")} {c.Name}: {c.Detail}");
    }

    private static VerifyResult Failed(string check, string detail) => new([new VerifyCheck(check, false, detail)]);

    /// <summary>A check failed that everything after it depends on. The exit code is 1.</summary>
    private sealed class CheckFailedException(string message) : Exception(message);
}
