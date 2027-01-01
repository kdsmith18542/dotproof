using System.Buffers.Binary;
using System.IO.Compression;
using System.Security.Cryptography;
using System.Text;
using DotProof.Receipts;
using DotProof.Tools;

namespace DotProof.Kernels.Tests;

/// <summary>Release seals: what a valid one covers, and every way a package, a seal or a key can be wrong.</summary>
public sealed class ReleaseTests : IDisposable
{
    private const string Version = "1.2.0-preview.3", Commit = "0123456789abcdef0123456789abcdef01234567", OtherCommit = "ffffffffffffffffffffffffffffffffffffffff";
    private static readonly ReceiptSigningKey Key = ReceiptSigningKey.Generate(), Other = ReceiptSigningKey.Generate();

    private readonly string _root = Directory.CreateTempSubdirectory("dotproof-release-").FullName;

    public void Dispose() => Directory.Delete(_root, recursive: true);

    private static string Nuspec(string id, string version = Version, string commit = Commit) =>
        $"""<?xml version="1.0"?><package xmlns="http://schemas.microsoft.com/packaging/2013/05/nuspec.xsd"><metadata><id>{id}</id><version>{version}</version><repository type="git" commit="{commit}" /></metadata></package>""";

    private static (string Path, string Text)[] FilesOf(string id) => [($"{id}.nuspec", Nuspec(id)), ("README.md", "Read me."), ($"lib/net10.0/{id}.dll", new string('x', 5000) + id)];

    private static byte[] Zip(params (string Path, string Text)[] files)
    {
        var ms = new MemoryStream();
        using (var zip = new ZipArchive(ms, ZipArchiveMode.Create, leaveOpen: true))
        {
            foreach ((string path, string text) in files)
            {
                ZipArchiveEntry entry = zip.CreateEntry(path);
                entry.LastWriteTime = new DateTimeOffset(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);
                using Stream s = entry.Open();
                s.Write(Encoding.UTF8.GetBytes(text));
            }
        }
        return ms.ToArray();
    }

    private static byte[] Package(string id) => Zip(FilesOf(id));

    // What nuget.org does to a package: one more stored file after the others, and its entry at the end of the directory.
    private static byte[] Sign(byte[] package, string name = NuGetPackage.SignatureFile, byte[]? comment = null, byte[]? extra = null, byte[]? localExtra = null)
    {
        byte[] content = Encoding.ASCII.GetBytes("a PKCS #7 signature"), path = Encoding.ASCII.GetBytes(name), end = package[^22..];
        int start = (int)BinaryPrimitives.ReadUInt32LittleEndian(end.AsSpan(16)), size = (int)BinaryPrimitives.ReadUInt32LittleEndian(end.AsSpan(12));
        ushort count = BinaryPrimitives.ReadUInt16LittleEndian(end.AsSpan(8));
        byte[] common = new byte[26]; // from the version needed to the length of the extra field
        common[0] = 20;
        BinaryPrimitives.WriteUInt32LittleEndian(common.AsSpan(10), Crc32(content));
        BinaryPrimitives.WriteInt32LittleEndian(common.AsSpan(14), content.Length);
        BinaryPrimitives.WriteInt32LittleEndian(common.AsSpan(18), content.Length);
        BinaryPrimitives.WriteUInt16LittleEndian(common.AsSpan(22), (ushort)path.Length);
        (comment, extra, localExtra) = (comment ?? [], extra ?? [], localExtra ?? []);
        byte[] localCommon = [.. common];
        BinaryPrimitives.WriteUInt16LittleEndian(localCommon.AsSpan(24), (ushort)localExtra.Length);
        BinaryPrimitives.WriteUInt16LittleEndian(common.AsSpan(24), (ushort)extra.Length);
        byte[] local = [0x50, 0x4b, 3, 4, .. localCommon, .. path, .. localExtra, .. content];
        byte[] place = new byte[14];
        BinaryPrimitives.WriteUInt16LittleEndian(place, (ushort)comment.Length);
        BinaryPrimitives.WriteInt32LittleEndian(place.AsSpan(10), start);
        byte[] entry = [0x50, 0x4b, 1, 2, 20, 0, .. common, .. place, .. path, .. extra, .. comment];
        BinaryPrimitives.WriteUInt16LittleEndian(end.AsSpan(8), (ushort)(count + 1));
        BinaryPrimitives.WriteUInt16LittleEndian(end.AsSpan(10), (ushort)(count + 1));
        BinaryPrimitives.WriteInt32LittleEndian(end.AsSpan(12), size + entry.Length);
        BinaryPrimitives.WriteInt32LittleEndian(end.AsSpan(16), start + local.Length);
        return [.. package[..start], .. local, .. package[start..(start + size)], .. entry, .. end];
    }

    // .NET 11 checks it when it reads a file from an archive.
    private static uint Crc32(byte[] content)
    {
        uint crc = ~0u;
        foreach (byte b in content)
        {
            crc ^= b;
            for (int i = 0; i < 8; i++) crc = (crc >> 1) ^ (0xedb88320 & (0u - (crc & 1)));
        }
        return ~crc;
    }

    private static SealedRelease Seal(params string[] ids) => Key.Seal(ReleaseStatement.Of([.. ids.Select(id => NuGetPackage.Read(Package(id)))]));

    private static VerifyResult Check(SealedRelease release, byte[] package) => ReleaseVerifier.VerifyPackage(release, package, [Key.PublicKey]);

    private static void Fails(string check, string detail, VerifyResult result)
    {
        Assert.False(result.Passed);
        Assert.Equal(check, result.FirstFailure!.Name);
        Assert.Contains(detail, result.FirstFailure.Detail);
    }

    [Fact]
    public void A_sealed_package_passes_before_and_after_nuget_signs_it()
    {
        SealedRelease release = ReleaseFile.Read(ReleaseFile.Write(Seal("B", "A")));
        Assert.Equal(["A", "B"], release.Release.Packages.Select(p => p.Id));
        Assert.Equal((Version, Commit), (release.Release.Version, release.Release.Commit));
        Assert.True(ReleaseVerifier.Verify(release, [Key.PublicKey]).Passed);

        byte[] built = Package("A"), signed = Sign(built);
        using (var zip = new ZipArchive(new MemoryStream(signed))) Assert.Equal(NuGetPackage.SignatureFile, zip.Entries[^1].FullName);
        Assert.Equal("the sealed package, byte for byte", Check(release, built).Checks[^1].Detail);
        Assert.Equal("the sealed package, with a NuGet signature added", Check(release, signed).Checks[^1].Detail);
        Assert.Equal(SHA256.HashData(built), NuGetPackage.Read(signed).Package.Sha256);
        Assert.True(NuGetPackage.Read(signed).Signed);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void A_package_with_other_files_fails_and_says_which(bool signed)
    {
        SealedRelease release = Seal("A");
        (string Path, string Text)[] files = FilesOf("A");
        byte[] Made(params (string, string)[] f) => signed ? Sign(Zip(f)) : Zip(f);
        Fails("files", "README.md was changed", Check(release, Made(files[0], ("README.md", "Read mE."), files[2])));
        Fails("files", "tools/install.ps1 was added", Check(release, Made([.. files, ("tools/install.ps1", "")])));
        Fails("files", "lib/net10.0/A.dll is missing", Check(release, Made(files[0], files[1])));
        Fails("files", "lib/net10.0/a.dll was added; lib/net10.0/A.dll is missing", Check(release, Made(files[0], files[1], ("lib/net10.0/a.dll", files[2].Text))));
        Fails("files", "; and 2 more", Check(release, Made([.. files, .. Enumerable.Range(0, 7).Select(i => ($"extra{i}", ""))])));
        Fails("read", "is there twice", Check(release, Made([.. files, files[1]])));
        Fails("read", "is there twice", Check(release, Made([.. files, ("readme.MD", "Read me.")])));
    }

    [Fact]
    public void A_package_with_the_same_files_in_another_archive_fails()
    {
        SealedRelease release = Seal("A");
        (string Path, string Text)[] files = FilesOf("A");
        Fails("package hash", "byte for byte", Check(release, Zip(files[1], files[0], files[2])));
        byte[] touched = Package("A");
        touched[10] ^= 1; // the first file's time
        Fails("package hash", "byte for byte", Check(release, touched));
    }

    [Fact]
    public void A_package_of_another_release_or_id_fails()
    {
        SealedRelease release = Seal("A");
        Fails("package", "the release has no package B", Check(release, Package("B")));
        Fails("package", "this is A 1.2.0; the release is " + Version, Check(release, Zip([("A.nuspec", Nuspec("A", "1.2.0")), .. FilesOf("A")[1..]])));
        Fails("files", "A.nuspec was changed", Check(release, Zip([("A.nuspec", Nuspec("A", commit: OtherCommit)), .. FilesOf("A")[1..]])));
    }

    [Fact]
    public void A_signature_file_counts_only_where_nuget_puts_it()
    {
        SealedRelease release = Seal("A");
        byte[] built = Package("A"), signed = Sign(built);
        Fails("read", "isn't where or how NuGet puts it", Check(release, Zip([(NuGetPackage.SignatureFile, "x"), .. FilesOf("A")])));
        Fails("read", "isn't where or how NuGet puts it", Check(release, Sign(signed)));
        Fails("read", "can't be part of a release", Check(release, Sign(built, ".SIGNATURE.p7s")));
        Fails("files", "other.p7s was added", Check(release, Sign(built, "other.p7s")));
        // Bytes that no entry covers, between the last file and the signature.
        int start = (int)BinaryPrimitives.ReadUInt32LittleEndian(built.AsSpan(built.Length - 6));
        byte[] padded = [.. built[..start], 1, 2, 3, .. built[start..]];
        BinaryPrimitives.WriteInt32LittleEndian(padded.AsSpan(padded.Length - 6), start + 3);
        Fails("package hash", "byte for byte", Check(release, Sign(padded)));
    }

    // Python's zipfile looks for a ZIP64 locator right before the end record, and then reads the directory it leads to. With room
    // for one in the signature's entry, a package could pass here and be another one there.
    [Fact]
    public void A_signature_entry_has_no_room_for_a_second_directory()
    {
        SealedRelease release = Seal("A");
        byte[] built = Package("A"), zip64 = new byte[76];
        "PK\u0006\u0006"u8.CopyTo(zip64);
        "PK\u0006\u0007"u8.CopyTo(zip64.AsSpan(56));
        const string refused = "isn't where or how NuGet puts it";
        Fails("read", refused, Check(release, Sign(built, comment: zip64)));
        Fails("read", refused, Check(release, Sign(built, comment: [0])));
        Fails("read", refused, Check(release, Sign(built, extra: zip64)));
        Fails("read", refused, Check(release, Sign(built, localExtra: zip64)));
        Fails("read", refused, Check(release, Sign(built, extra: zip64, localExtra: zip64)));

        // The file's own header must say what its entry says.
        byte[] signed = Sign(built);
        int header = (int)BinaryPrimitives.ReadUInt32LittleEndian(built.AsSpan(built.Length - 6));
        for (int i = header; i < header + 30 + NuGetPackage.SignatureFile.Length; i++)
        {
            byte[] bad = [.. signed];
            bad[i] ^= 0x21;
            Assert.False(Check(release, bad).Passed, $"byte {i - header} of the header");
        }
    }

    [Theory]
    [InlineData("1.0.0+build5", true)]
    [InlineData("1.0.0-rc.1+0123456789abcdef0123456789abcdef01234567", true)]
    [InlineData("1.0.0+", false)]
    [InlineData("1.0.0+a+b", false)]
    [InlineData("1.0.0+a..b", false)]
    public void A_version_can_have_build_metadata(string version, bool valid)
    {
        byte[] package = Zip(("A.nuspec", Nuspec("A", version)));
        if (!valid) { Assert.Contains("version is not valid", Assert.Throws<InvalidDataException>(() => NuGetPackage.Read(package)).Message); return; }
        SealedRelease release = ReleaseFile.Read(ReleaseFile.Write(Key.Seal(ReleaseStatement.Of([NuGetPackage.Read(package)]))));
        Assert.Equal(version, release.Release.Version);
        Assert.True(Check(release, Sign(package)).Passed);
    }

    [Fact]
    public void A_damaged_package_is_refused_or_fails_and_never_throws()
    {
        SealedRelease release = Seal("A");
        byte[] signed = Sign(Package("A"));
        int start = (int)BinaryPrimitives.ReadUInt32LittleEndian(signed.AsSpan(signed.Length - 6));
        // The signature's contents and its own header fields aren't covered; everything else is.
        int signature = start - "a PKCS #7 signature".Length - NuGetPackage.SignatureFile.Length - 30;
        int entry = signed.Length - 22 - NuGetPackage.SignatureFile.Length - 46;
        for (int i = 0; i < signed.Length; i++)
        {
            if ((i >= signature && i < start) || (i >= entry && i < signed.Length - 22)) continue;
            byte[] bad = [.. signed];
            bad[i] ^= 0x21;
            Assert.False(Check(release, bad).Passed, $"byte {i}");
        }
        for (int i = signature; i < signed.Length; i++)
        {
            byte[] bad = [.. signed];
            bad[i] ^= 0xff;
            Check(release, bad);
        }
        for (int i = 0; i < signed.Length; i += 7) Assert.False(Check(release, signed[..i]).Passed);
        Assert.False(Check(release, [.. signed, 0]).Passed);
        Assert.False(Check(release, [0, .. signed]).Passed);
    }

    [Theory]
    [InlineData("two manifests", "has 2 .nuspec files", "B.nuspec", "<package/>")]
    [InlineData("a path that leaves the folder", "not a plain relative path", "../x", "")]
    [InlineData("a backslash", "not a plain relative path", "a\\b", "")]
    [InlineData("a folder", "not a plain relative path", "a/", "")]
    [InlineData("a control character", "not a plain relative path", "a\u001b[2J", "")]
    [InlineData("a letter that isn't ASCII", "not a plain relative path", "\u00e9", "")]
    public void A_package_that_no_release_can_hold_is_refused(string what, string message, string path, string text)
    {
        InvalidDataException e = Assert.Throws<InvalidDataException>(() => NuGetPackage.Read(Zip([.. FilesOf("A"), (path, text)])));
        Assert.True(e.Message.Contains(message) && e.Message.All(c => c is >= ' ' and <= '~'), $"{what}: {e.Message}");
    }

    [Theory]
    [InlineData("doesn't name the commit", "<package><metadata><id>A</id><version>1.0.0</version><repository /></metadata></package>")]
    [InlineData("must have one repository", "<package><metadata><id>A</id><version>1.0.0</version></metadata></package>")]
    [InlineData("must have one id", "<package><metadata><id>A</id><id>B</id><version>1.0.0</version></metadata></package>")]
    [InlineData("must have one metadata", "<package/>")]
    [InlineData("version is not valid", "<package><metadata><id>A</id><version>1.0.0 \u00e9</version><repository commit=\"" + Commit + "\" /></metadata></package>")]
    [InlineData("id is not valid", "<package><metadata><id>A B</id><version>1.0.0</version><repository commit=\"" + Commit + "\" /></metadata></package>")]
    [InlineData("Not a NuGet package", "<!DOCTYPE p [<!ENTITY a \"A\">]><package><metadata><id>&a;</id></metadata></package>")]
    [InlineData("Not a NuGet package", "")]
    public void A_nuspec_that_does_not_say_what_the_package_is_is_refused(string message, string nuspec) =>
        Assert.Contains(message, Assert.Throws<InvalidDataException>(() => NuGetPackage.Read(Zip(("A.nuspec", nuspec)))).Message);

    [Fact]
    public void A_release_is_made_only_of_unsigned_packages_of_one_version_and_commit()
    {
        void Refused(string message, params byte[][] packages) =>
            Assert.Contains(message, Assert.Throws<ArgumentException>(() => ReleaseStatement.Of([.. packages.Select(NuGetPackage.Read)])).Message);
        Refused("at least one package");
        Refused("already has a NuGet signature", Package("A"), Sign(Package("B")));
        Refused("B is version 2.0.0, but A is " + Version, Package("A"), Zip(("B.nuspec", Nuspec("B", "2.0.0"))));
        Refused("B is from commit " + OtherCommit, Package("A"), Zip(("B.nuspec", Nuspec("B", commit: OtherCommit))));
        Refused("Package A is there twice", Package("A"), Package("A"));
        Refused("Package a is there twice", Package("A"), Package("a"));
    }

    [Fact]
    public void A_changed_release_or_another_key_fails()
    {
        SealedRelease good = Seal("A", "B");
        ReleaseStatement r = good.Release;
        ReleasePackage a = r.Packages[0];
        IReadOnlyList<ReleasePackage> With(ReleasePackage p) => [p, r.Packages[1]];
        foreach (ReleaseStatement changed in new[]
        {
            r with { Version = "1.2.1" }, r with { Commit = OtherCommit }, r with { Packages = [a] },
            r with { Packages = With(a with { Id = "AA" }) }, r with { Packages = With(a with { Size = a.Size + 1 }) },
            r with { Packages = With(a with { Sha256 = new byte[32] }) }, r with { Packages = With(a with { Files = [.. a.Files.Skip(1)] }) },
            r with { Packages = With(a with { Files = [a.Files[0] with { Size = 1 }, .. a.Files.Skip(1)] }) },
            r with { Packages = With(a with { Files = [a.Files[0] with { Sha256 = new byte[32] }, .. a.Files.Skip(1)] }) },
            r with { Packages = With(a with { Files = [a.Files[0] with { Path = "A.nuspeb" }, .. a.Files.Skip(1)] }) },
        })
        {
            // The file's own hash is right again, so only the signatures can tell.
            SealedRelease forged = ReleaseFile.Read(ReleaseFile.Write(good with { Release = changed }));
            VerifyResult result = ReleaseVerifier.Verify(forged, [Key.PublicKey]);
            Assert.Equal(["ML-DSA-65 signature", "Ed25519 signature"], result.Checks.Where(c => !c.Passed).Select(c => c.Name));
            Assert.Equal(result.Checks, Check(forged, Package("A")).Checks);
        }
        Fails("release", "not in order", ReleaseVerifier.Verify(good with { Release = r with { Packages = [r.Packages[1], a] } }, [Key.PublicKey]));
        Fails("trusted key", "not one of the 1 trusted", ReleaseVerifier.Verify(good, [Other.PublicKey]));
        Fails("trusted key", "not one of the 1 trusted", ReleaseVerifier.Verify(Other.Seal(r), [Key.PublicKey]));
        Fails("trusted key", "not one of the 0 trusted", ReleaseVerifier.Verify(good, []));

        // Each signature counts by itself.
        ReceiptSeal another = Other.Seal(r).Seal;
        Fails("ML-DSA-65 signature", "INVALID", ReleaseVerifier.Verify(good with { Seal = good.Seal with { MlDsa65Signature = another.MlDsa65Signature } }, [Key.PublicKey]));
        Fails("Ed25519 signature", "INVALID", ReleaseVerifier.Verify(good with { Seal = good.Seal with { Ed25519Signature = another.Ed25519Signature } }, [Key.PublicKey]));
    }

    [Fact]
    public void A_seal_of_another_kind_is_not_a_release_seal()
    {
        SealedRelease good = Seal("A");
        byte[] hash = ReleaseFormat.Hash(good.Release);
        foreach (SealDomain domain in new[] { SealDomain.Receipt, SealDomain.Manifest, SealDomain.Rotation, SealDomain.Revocation, SealDomain.Link, SealDomain.ContractRun })
            Fails("ML-DSA-65 signature", "INVALID", ReleaseVerifier.Verify(good with { Seal = Key.Sign(domain, hash) }, [Key.PublicKey]));
        Assert.False(good.Seal.MlDsa65Valid(hash));
        Assert.False(good.Seal.Ed25519Valid(hash));
    }

    // If this changes, seals made before it no longer verify.
    [Fact]
    public void The_hash_of_a_release_is_fixed()
    {
        byte[] h(byte b) => [.. Enumerable.Repeat(b, 32)];
        var release = new ReleaseStatement(Version, Commit, [new("A", 300, h(1), [new("A.nuspec", 100, h(2)), new("lib/A.dll", 5_000_000_000, h(3))]), new("B", 7, h(4), [new("B.nuspec", 1, h(5))])]);
        Assert.Equal("e729a1c29718e3d48b8f85aeffce0c76c63328c2f137224d4955f0a383a8ca3e", ReleaseFormat.HashHex(release));
    }

    private (int Code, string Text) Run(string line)
    {
        var output = new StringWriter();
        int code = Commands.Run([.. line.Split(' ').Select(a => a.Replace("@", _root + Path.DirectorySeparatorChar))], output, output);
        return (code, output.ToString());
    }

    private string Expect(int code, string message, string line)
    {
        (int actual, string text) = Run(line);
        Assert.True(actual == code && text.Contains(message), $"{line}: exit code {actual}, expected {code} and \"{message}\"\n{text}");
        return text;
    }

    private void Save(string name, byte[] content) => File.WriteAllBytes(Path.Combine(_root, name), content);

    [Fact]
    public void The_commands_seal_a_release_and_check_its_packages()
    {
        foreach (string id in new[] { "A", "B" }) { Save(id + ".nupkg", Package(id)); Save(id + ".signed.nupkg", Sign(Package(id))); }
        Save("bad.nupkg", Zip([.. FilesOf("A"), ("extra", "")]));
        Save("text.nupkg", "text"u8.ToArray());
        foreach (string k in new[] { "keys", "next", "other" }) Expect(0, "Key id", $"keygen --out @{k}");

        const string seal = "seal-release --key @keys/signing-key.json --out @r.json";
        string wrote = Expect(0, "sealed by key", $"{seal} @B.nupkg @A.nupkg");
        Assert.Contains($"commit  {Commit}", wrote);
        Assert.Contains($"A: 3 files, sha256 {Convert.ToHexStringLower(SHA256.HashData(Package("A")))}", wrote);
        Expect(2, "already exists; add --force", $"{seal} @A.nupkg");
        Expect(0, "sealed by key", $"{seal} --force @A.nupkg @B.nupkg");
        Expect(2, "at least one .nupkg", "seal-release --key @keys/signing-key.json --out @x.json");
        Expect(2, "already has a NuGet signature", "seal-release --key @keys/signing-key.json --out @x.json @A.signed.nupkg");
        Expect(2, "text.nupkg: Not a NuGet package", "seal-release --key @keys/signing-key.json --out @x.json @text.nupkg");
        Assert.False(File.Exists(Path.Combine(_root, "x.json")));

        const string verify = "verify-release --trust @keys/public-key.json --seal @r.json";
        Expect(0, "All 2 package(s) of the release were checked.", $"{verify} --all --version {Version} --commit {Commit} @A.signed.nupkg @B.nupkg");
        Assert.Contains("NuGet's own signature was not checked", Expect(0, "The release also has B, which you didn't give.", $"{verify} @A.signed.nupkg"));
        Expect(1, "FAIL --all: no valid package was given for B", $"{verify} --all @A.nupkg @A.signed.nupkg");
        Expect(1, "extra was added", $"{verify} @bad.nupkg @B.nupkg");
        Assert.Contains("1 of 2 package(s) FAILED", Expect(1, "PASS " + Path.Combine(_root, "B.nupkg"), $"{verify} @text.nupkg @B.nupkg"));
        Expect(1, $"the release is {Version}, not 1.2.0", $"{verify} --version 1.2.0 @A.nupkg");
        Expect(1, $"not {OtherCommit}", $"{verify} --commit {OtherCommit} @A.nupkg");
        Expect(2, "--commit is a commit's full hash", $"{verify} --commit 0123456 @A.nupkg");
        Expect(2, "--version is a version number", $"{verify} --version latest @A.nupkg");
        Expect(2, "at least one .nupkg", verify);
        Expect(2, "nothere", $"{verify} @nothere.nupkg");
        Expect(2, "--seal is required", "verify-release --trust @keys/public-key.json @A.nupkg");
        Expect(1, "trusted key", "verify-release --trust @other/public-key.json --seal @r.json @A.nupkg");
        Expect(1, "read: ", "verify-release --trust @keys/public-key.json --seal @keys/public-key.json @A.nupkg");
    }

    [Fact]
    public void Rotated_and_revoked_keys_count_as_they_do_for_receipts()
    {
        Save("A.nupkg", Package("A"));
        string old = "@keys/signing-key.json", next = "@next/signing-key.json";
        foreach (string k in new[] { "keys", "next", "other" }) Run($"keygen --out @{k}");
        string id = ReceiptFile.ReadPublicKey(File.ReadAllText(Path.Combine(_root, "next", "public-key.json"))).KeyIdHex;
        Expect(0, "sealed by both keys", $"rotate --old-key {old} --new-key {next} --out @rotation.json");
        Expect(0, "revokes 1 key(s)", $"revoke --key {old} --revoke {id} --out @revocation.json");
        Expect(0, "revokes 1 key(s)", $"revoke --key @other/signing-key.json --revoke {id} --out @stranger.json");
        Expect(0, "sealed by key", $"seal-release --key {next} --out @r.json @A.nupkg");
        const string verify = "verify-release --trust @keys/public-key.json --seal @r.json";
        Expect(1, "trusted key", $"{verify} @A.nupkg");
        Expect(0, "All 1 package(s)", $"{verify} --rotations @rotation.json @A.nupkg");
        Expect(1, "trusted key", $"{verify} --rotations @rotation.json --revocations @revocation.json @A.nupkg");
        Expect(1, "doesn't count", $"{verify} --rotations @rotation.json --revocations @stranger.json @A.nupkg");
    }
}
