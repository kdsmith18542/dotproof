using DotProof.Receipts;

namespace DotProof.Tools;

internal sealed partial class Commands
{
    private int SealRelease()
    {
        if (_options.Files.Count == 0) throw new ArgumentException("seal-release needs at least one .nupkg file.");
        string output = Output("--out", "the release seal to write");
        var packages = new List<NuGetPackage>();
        foreach (string file in _options.Files)
        {
            byte[] content = ReadBytes(file, MaxLargeFile);
            try { packages.Add(NuGetPackage.Read(content)); }
            catch (InvalidDataException e) { throw new InvalidDataException($"{file}: {e.Message}", e); }
        }
        var release = ReleaseStatement.Of(packages);
        ReceiptSigningKey key = SigningKey();
        WriteOutput(output, ReleaseFile.Write(key.Seal(release)));
        _out.WriteLine($"Wrote {output}, sealed by key {key.PublicKey.KeyIdHex}");
        _out.WriteLine($"  version {release.Version}");
        _out.WriteLine($"  commit  {release.Commit}");
        foreach (ReleasePackage p in release.Packages) _out.WriteLine($"  {p.Id}: {p.Files.Count} files, sha256 {Convert.ToHexStringLower(p.Sha256)}");
        return 0;
    }

    private int VerifyRelease()
    {
        if (_options.Files.Count == 0) throw new ArgumentException("verify-release needs at least one .nupkg file.");
        string file = Need("--seal", "the release seal");
        string? version = _options.Value("--version"), commit = _options.Value("--commit");
        if (version is not null && !ReleaseFormat.IsVersion(version)) throw new ArgumentException($"--version is a version number, not {version}.");
        if (commit is not null && !ReleaseFormat.IsCommit(commit)) throw new ArgumentException($"--commit is a commit's full hash in lowercase hex, not {commit}.");
        ReceiptPublicKey root = TrustedKey();
        byte[] content = ReadBytes(file, MaxSmallFile);
        IReadOnlyList<ReceiptPublicKey> trusted = ResolveTrust(root);

        SealedRelease? release = null;
        VerifyResult result;
        try
        {
            release = ReleaseFile.Read(Text(content));
            result = ReleaseVerifier.Verify(release, trusted);
            if (result.Passed && version is not null && version != release.Release.Version) result = Failed("version", $"the release is {release.Release.Version}, not {version}");
            if (result.Passed && commit is not null && commit != release.Release.Commit) result = Failed("commit", $"the release is from commit {release.Release.Commit}, not {commit}");
        }
        catch (Exception e) when (IsBadContent(e)) { result = Failed("read", e.Message); }
        Report(file, result);
        if (!result.Passed) return 1;

        ReleaseStatement r = release!.Release;
        _out.WriteLine($"  version {r.Version}");
        _out.WriteLine($"  commit  {r.Commit}");
        _out.WriteLine($"  key     {release.Seal.PublicKey.KeyIdHex}");
        int failed = 0;
        bool signed = false;
        var given = new HashSet<string>();
        foreach (string package in _options.Files)
        {
            byte[] bytes = ReadBytes(package, MaxLargeFile);
            VerifyResult check = ReleaseVerifier.VerifyPackage(release, bytes, trusted);
            if (!check.Passed) { failed++; Report(package, check); continue; }
            NuGetPackage p = NuGetPackage.Read(bytes);
            given.Add(p.Package.Id);
            signed |= p.Signed;
            Report(package, check, $": {p.Package.Id} {p.Version}, {check.Checks[^1].Detail}");
        }
        if (failed > 0) _out.WriteLine($"{failed} of {_options.Files.Count} package(s) FAILED.");
        string[] missing = [.. r.Packages.Select(p => p.Id).Where(id => !given.Contains(id))];
        if (_options.Has("--all") && missing.Length > 0)
        {
            _out.WriteLine($"FAIL --all: no valid package was given for {string.Join(", ", missing)}");
            return 1;
        }
        if (failed > 0) return 1;
        _out.WriteLine(missing.Length == 0 ? $"All {r.Packages.Count} package(s) of the release were checked." : $"The release also has {string.Join(", ", missing)}, which you didn't give.");
        if (signed) _out.WriteLine("NuGet's own signature was not checked: dotnet nuget verify does that.");
        return 0;
    }
}
