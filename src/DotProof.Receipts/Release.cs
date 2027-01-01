using System.Security.Cryptography;
using System.Text.RegularExpressions;

namespace DotProof.Receipts;

/// <summary>A file inside a package.</summary>
public sealed record ReleaseEntry(string Path, long Size, byte[] Sha256);

/// <summary>A package of a release.</summary>
/// <param name="Size">The package's size in bytes, as it was built.</param>
/// <param name="Sha256">The package's SHA-256, as it was built: before nuget.org added its signature.</param>
/// <param name="Files">Every file in it, in ordinal order of their paths.</param>
public sealed record ReleasePackage(string Id, long Size, byte[] Sha256, IReadOnlyList<ReleaseEntry> Files);

/// <summary>A release: its version, the commit its packages name, and the packages in ordinal order of their ids.</summary>
public sealed record ReleaseStatement(string Version, string Commit, IReadOnlyList<ReleasePackage> Packages)
{
    /// <summary>
    /// The release these packages make up. Throws <see cref="ArgumentException"/> if they don't all have the same version and
    /// commit, if one is there twice, or if one already carries a NuGet signature, because then it isn't as it was built.
    /// </summary>
    public static ReleaseStatement Of(IReadOnlyList<NuGetPackage> packages)
    {
        ArgumentNullException.ThrowIfNull(packages);
        if (packages.Count == 0) throw new ArgumentException("A release has at least one package.", nameof(packages));
        NuGetPackage first = packages[0];
        foreach (NuGetPackage p in packages)
        {
            if (p.Signed) throw new ArgumentException($"{p.Package.Id} already has a NuGet signature. Seal the package as it was built.", nameof(packages));
            if (p.Version != first.Version) throw new ArgumentException($"{p.Package.Id} is version {p.Version}, but {first.Package.Id} is {first.Version}.", nameof(packages));
            if (p.Commit != first.Commit) throw new ArgumentException($"{p.Package.Id} is from commit {p.Commit}, but {first.Package.Id} is from {first.Commit}.", nameof(packages));
        }
        var release = new ReleaseStatement(first.Version, first.Commit, [.. packages.Select(p => p.Package).OrderBy(p => p.Id, StringComparer.Ordinal)]);
        return ReleaseFormat.Problem(release) is string problem ? throw new ArgumentException(problem, nameof(packages)) : release;
    }
}

/// <summary>A release with its seal (both signatures, in the release domain).</summary>
public sealed record SealedRelease(ReleaseStatement Release, ReceiptSeal Seal);

/// <summary>
/// The release format. Releases are sealed like receipts, with both ML-DSA-65 and Ed25519 and the same kind of key, but over
/// their own tag and ML-DSA-65 context (<c>dotproof-release/1</c>), so no seal can be passed off as another kind.
/// </summary>
public static partial class ReleaseFormat
{
    public const string Format = "dotproof-release/1";
    public const int MaxPackages = 256;
    public const int MaxFiles = 10_000;

    internal const string BodyTag = "dotproof/release/1/body";
    internal const string SealTag = "dotproof/release/1/seal";
    internal static readonly byte[] MlDsaContext = "dotproof-release/1"u8.ToArray();

    /// <summary>The release's hash, which its seal signs. Throws <see cref="ArgumentException"/> if the release breaks a rule of the format.</summary>
    public static byte[] Hash(ReleaseStatement release)
    {
        ArgumentNullException.ThrowIfNull(release);
        if (Problem(release) is string problem) throw new ArgumentException(problem, nameof(release));
        Canonical c = new Canonical(BodyTag).Text(release.Version).Text(release.Commit).U32((uint)release.Packages.Count);
        foreach (ReleasePackage p in release.Packages)
        {
            c.Text(p.Id).U64((ulong)p.Size).Digest(p.Sha256).U32((uint)p.Files.Count);
            foreach (ReleaseEntry f in p.Files) c.Text(f.Path).U64((ulong)f.Size).Digest(f.Sha256);
        }
        return c.Sha256();
    }

    public static string HashHex(ReleaseStatement release) => Convert.ToHexStringLower(Hash(release));

    public static bool IsVersion(string s) => VersionPattern().IsMatch(s);
    public static bool IsCommit(string s) => CommitPattern().IsMatch(s);

    internal static bool IsId(string s) => IdPattern().IsMatch(s);

    /// <summary>What rule of the format a release breaks, or null. It never repeats text that isn't known to be printable.</summary>
    internal static string? Problem(ReleaseStatement r)
    {
        if (!IsVersion(r.Version)) return "The release's version is not a version number.";
        if (!IsCommit(r.Commit)) return "The release's commit is not 40 or 64 lowercase hex digits.";
        if (r.Packages.Count is 0 or > MaxPackages) return $"A release has 1 to {MaxPackages} packages.";
        var ids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (ReleasePackage p in r.Packages)
        {
            if (!IsId(p.Id)) return "A package's id is not 1 to 100 letters, digits, dots, hyphens and underscores.";
            if (!ids.Add(p.Id)) return $"Package {p.Id} is there twice.";
            if (p.Size < 0 || p.Sha256.Length != 32) return $"Package {p.Id} has no valid size and hash.";
            if (Problem(p.Files) is string problem) return $"Package {p.Id}: {problem}";
        }
        return InOrder(r.Packages.Select(p => p.Id)) ? null : "The packages are not in order.";
    }

    /// <summary>What is wrong with a package's list of files, or null.</summary>
    internal static string? Problem(IReadOnlyList<ReleaseEntry> files)
    {
        if (files.Count is 0 or > MaxFiles) return $"a package has 1 to {MaxFiles} files.";
        // Windows and macOS don't tell the case of letters apart, so two such paths would be one file there.
        var paths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (ReleaseEntry f in files)
        {
            if (!IsPath(f.Path)) return "a file's path is not a plain relative path of up to 1024 printable ASCII characters.";
            if (f.Path.Equals(NuGetPackage.SignatureFile, StringComparison.OrdinalIgnoreCase)) return "NuGet's signature file can't be part of a release.";
            if (!paths.Add(f.Path)) return $"{f.Path} is there twice.";
            if (f.Size < 0 || f.Sha256.Length != 32) return $"{f.Path} has no valid size and hash.";
        }
        return InOrder(files.Select(f => f.Path)) ? null : "the files are not in order.";
    }

    private static bool IsPath(string s) =>
        s.Length is > 0 and <= 1024 && s.All(c => c is >= ' ' and <= '~' and not '\\' and not ':') && s.Split('/').All(part => part is not ("" or "." or ".."));

    private static bool InOrder(IEnumerable<string> names)
    {
        string? last = null;
        foreach (string name in names)
        {
            if (last is not null && string.CompareOrdinal(last, name) >= 0) return false;
            last = name;
        }
        return true;
    }

    // \z, because $ would also allow a line feed at the end.
    [GeneratedRegex(@"\A(?=.{1,128}\z)[0-9]+(\.[0-9]+){1,3}(-[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?(\+[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?\z")]
    private static partial Regex VersionPattern();

    [GeneratedRegex(@"\A([0-9a-f]{40}|[0-9a-f]{64})\z")]
    private static partial Regex CommitPattern();

    [GeneratedRegex(@"\A[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}\z")]
    private static partial Regex IdPattern();
}

/// <summary>
/// Checks a sealed release and packages against it. A package passes only if it is the sealed one byte for byte, apart from
/// the signature file that nuget.org adds.
/// </summary>
/// <remarks>
/// The seal shows that the key's holder vouched for these packages. It doesn't show that they were built from the commit they
/// name, and NuGet's own signature isn't checked here.
/// </remarks>
public static class ReleaseVerifier
{
    /// <summary>Checks the seal alone: a trusted key and both signatures.</summary>
    public static VerifyResult Verify(SealedRelease release, IReadOnlyList<ReceiptPublicKey> trusted)
    {
        ArgumentNullException.ThrowIfNull(release);
        ArgumentNullException.ThrowIfNull(trusted);
        return new VerifyResult(CheckSeal(release, trusted));
    }

    /// <summary>Checks the seal and, if it is valid, that <paramref name="package"/> (a .nupkg file's bytes) is one of the release's packages.</summary>
    public static VerifyResult VerifyPackage(SealedRelease release, byte[] package, IReadOnlyList<ReceiptPublicKey> trusted)
    {
        ArgumentNullException.ThrowIfNull(release);
        ArgumentNullException.ThrowIfNull(package);
        ArgumentNullException.ThrowIfNull(trusted);
        List<VerifyCheck> checks = CheckSeal(release, trusted);
        if (checks.All(c => c.Passed)) CheckPackage(release.Release, package, checks);
        return new VerifyResult(checks);
    }

    private static List<VerifyCheck> CheckSeal(SealedRelease release, IReadOnlyList<ReceiptPublicKey> trusted)
    {
        var checks = new List<VerifyCheck>();
        byte[] hash;
        try { hash = ReleaseFormat.Hash(release.Release); }
        catch (ArgumentException e) { return [new VerifyCheck("release", false, e.Message)]; }
        ReceiptSeal seal = release.Seal;
        string key = seal.PublicKey.KeyIdHex[..16];
        bool known = trusted.Any(k => k.SameKey(seal.PublicKey));
        checks.Add(new("trusted key", known, known ? $"key {key}" : $"key {key} is not one of the {trusted.Count} trusted key(s)"));
        bool mlDsa = Try(() => seal.MlDsa65Valid(SealDomain.Release, hash));
        checks.Add(new("ML-DSA-65 signature", mlDsa, mlDsa ? "valid" : "INVALID for this release and key"));
        bool ed = Try(() => seal.Ed25519Valid(SealDomain.Release, hash));
        checks.Add(new("Ed25519 signature", ed, ed ? "valid" : "INVALID for this release and key"));
        return checks;
    }

    private static void CheckPackage(ReleaseStatement release, byte[] file, List<VerifyCheck> checks)
    {
        void Add(string name, bool ok, string detail) => checks.Add(new VerifyCheck(name, ok, detail));
        NuGetPackage given;
        try { given = NuGetPackage.Read(file); }
        catch (InvalidDataException e) { Add("read", false, e.Message); return; }

        ReleasePackage actual = given.Package;
        if (release.Packages.FirstOrDefault(p => p.Id == actual.Id) is not { } expected) { Add("package", false, $"the release has no package {actual.Id}"); return; }
        bool version = given.Version == release.Version;
        Add("package", version, version ? $"{actual.Id} {given.Version}" : $"this is {actual.Id} {given.Version}; the release is {release.Version}");
        if (!version) return;
        string? difference = Difference(expected.Files, actual.Files);
        Add("files", difference is null, difference ?? $"all {expected.Files.Count} files are the sealed ones");
        bool same = actual.Size == expected.Size && CryptographicOperations.FixedTimeEquals(actual.Sha256, expected.Sha256);
        Add("package hash", same, !same ? "the package isn't the sealed one byte for byte"
            : given.Signed ? "the sealed package, with a NuGet signature added" : "the sealed package, byte for byte");
    }

    private static string? Difference(IReadOnlyList<ReleaseEntry> expected, IReadOnlyList<ReleaseEntry> actual)
    {
        var before = expected.ToDictionary(f => f.Path);
        var after = actual.ToDictionary(f => f.Path);
        string[] found =
        [
            .. expected.Where(f => after.TryGetValue(f.Path, out ReleaseEntry? g) && (f.Size != g.Size || !CryptographicOperations.FixedTimeEquals(f.Sha256, g.Sha256))).Select(f => $"{f.Path} was changed"),
            .. actual.Where(f => !before.ContainsKey(f.Path)).Select(f => $"{f.Path} was added"),
            .. expected.Where(f => !after.ContainsKey(f.Path)).Select(f => $"{f.Path} is missing"),
        ];
        const int shown = 5;
        return found.Length == 0 ? null : string.Join("; ", found.Take(shown)) + (found.Length > shown ? $"; and {found.Length - shown} more" : "");
    }

    // A malformed key or signature makes the libraries throw; that is a failed check, not a crash.
    private static bool Try(Func<bool> check)
    {
        try { return check(); }
        catch (Exception e) when (e is ArgumentException or InvalidOperationException or FormatException
            or Org.BouncyCastle.Crypto.CryptoException or IndexOutOfRangeException) { return false; }
    }
}
