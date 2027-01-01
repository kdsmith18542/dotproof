using System.Buffers.Binary;
using System.IO.Compression;
using System.Security.Cryptography;
using System.Text;
using System.Xml;
using System.Xml.Linq;

namespace DotProof.Receipts;

/// <summary>What a .nupkg file holds: its version, the commit it names, and the hashes a release lists.</summary>
/// <param name="Package">The package without NuGet's signature, so it is the same before and after nuget.org signs it.</param>
/// <param name="Signed">Whether the file has a NuGet signature. It isn't checked.</param>
public sealed record NuGetPackage(string Version, string Commit, ReleasePackage Package, bool Signed)
{
    /// <summary>The file nuget.org adds to every package.</summary>
    public const string SignatureFile = ".signature.p7s";

    // A small archive can expand a thousandfold, so this is a limit of its own.
    private const long MaxExpanded = 1L << 30;
    private const int MaxNuspec = 1 << 20;

    private const int LocalHeader = 30, CentralHeader = 46, EndRecord = 22;
    private const int CommonHeader = 26; // what both headers have: from the version needed to the length of the extra field

    /// <summary>Reads a .nupkg file's bytes. Throws <see cref="InvalidDataException"/> if it isn't a package that a release can hold.</summary>
    public static NuGetPackage Read(byte[] file)
    {
        ArgumentNullException.ThrowIfNull(file);
        try
        {
            byte[]? unsigned = WithoutSignature(file);
            byte[] built = unsigned ?? file;
            using var archive = new ZipArchive(new MemoryStream(built, writable: false), ZipArchiveMode.Read);
            if (archive.Entries.Count > ReleaseFormat.MaxFiles) throw new InvalidDataException($"The package has more than {ReleaseFormat.MaxFiles} files.");
            long left = MaxExpanded;
            var files = new List<ReleaseEntry>();
            foreach (ZipArchiveEntry entry in archive.Entries)
            {
                (long size, byte[] hash) = HashOf(entry, left);
                left -= size;
                files.Add(new ReleaseEntry(entry.FullName, size, hash));
            }
            files.Sort((a, b) => string.CompareOrdinal(a.Path, b.Path));
            if (ReleaseFormat.Problem(files) is string problem) throw new InvalidDataException($"The package can't be used: {problem}");
            (string id, string version, string commit) = ReadNuspec(archive);
            return new(version, commit, new ReleasePackage(id, built.Length, SHA256.HashData(built), files), unsigned is not null);
        }
        // What the system's readers throw for a damaged archive or manifest.
        catch (Exception e) when (e is XmlException or NotSupportedException or ArgumentException or InvalidOperationException or EndOfStreamException)
        {
            throw new InvalidDataException($"Not a NuGet package: {e.Message}", e);
        }
    }

    private static (long Size, byte[] Sha256) HashOf(ZipArchiveEntry entry, long most)
    {
        using Stream s = entry.Open();
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = new byte[1 << 16];
        long size = 0;
        for (int n; (n = s.Read(buffer)) > 0;)
        {
            if ((size += n) > most) throw new InvalidDataException($"The package's files are larger than {MaxExpanded} bytes together.");
            hash.AppendData(buffer, 0, n);
        }
        return (size, hash.GetHashAndReset());
    }

    private static (string Id, string Version, string Commit) ReadNuspec(ZipArchive archive)
    {
        ZipArchiveEntry[] found = [.. archive.Entries.Where(e => !e.FullName.Contains('/') && e.FullName.EndsWith(".nuspec", StringComparison.OrdinalIgnoreCase))];
        if (found is not [ZipArchiveEntry entry]) throw new InvalidDataException($"The package has {found.Length} .nuspec files; it must have one.");
        var settings = new XmlReaderSettings { DtdProcessing = DtdProcessing.Prohibit, XmlResolver = null, MaxCharactersInDocument = MaxNuspec };
        using Stream s = entry.Open();
        using var reader = XmlReader.Create(s, settings);
        XElement metadata = Only(XDocument.Load(reader).Root!, "metadata");
        string id = Only(metadata, "id").Value, version = Only(metadata, "version").Value;
        string commit = Only(metadata, "repository").Attribute("commit")?.Value ?? "";
        if (!ReleaseFormat.IsId(id)) throw new InvalidDataException("The package's id is not valid.");
        if (!ReleaseFormat.IsVersion(version)) throw new InvalidDataException("The package's version is not valid.");
        if (!ReleaseFormat.IsCommit(commit)) throw new InvalidDataException("The package doesn't name the commit it was built from.");
        return (id, version, commit);
    }

    private static XElement Only(XElement parent, string name) => parent.Elements().Where(e => e.Name.LocalName == name).ToArray() is [XElement one] ? one
        : throw new InvalidDataException($"The package's .nuspec must have one {name}.");

    /// <summary>
    /// The package as it was before it was signed, or null if it has no signature. Signing puts one stored file at the end of
    /// the archive and its entry at the end of the directory, and changes nothing else, so taking both out gives the bytes that
    /// were signed. A signature anywhere else, one with a comment or extra field, or an archive in another form, is refused.
    /// </summary>
    private static byte[]? WithoutSignature(byte[] file)
    {
        ReadOnlySpan<byte> b = file;
        int end = b.Length - EndRecord;
        if (end < 0 || U32(b, end) != 0x06054b50) throw new InvalidDataException("Not a NuGet package: it isn't a ZIP archive that ends with its directory.");
        int count = U16(b, end + 10);
        long size = U32(b, end + 12), start = U32(b, end + 16);
        if (U32(b, end + 4) != 0 || U16(b, end + 8) != count || U16(b, end + 20) != 0 || start + size != end)
            throw new InvalidDataException("Not a NuGet package: the archive's directory is damaged or in another form than NuGet writes.");

        int at = (int)start;
        for (int i = 0; i < count; i++)
        {
            if (at + CentralHeader > end || U32(b, at) != 0x02014b50) throw Damaged();
            int nameLength = U16(b, at + 28), next = at + CentralHeader + nameLength + U16(b, at + 30) + U16(b, at + 32);
            if (next > end) throw Damaged();
            if (!IsSignature(b.Slice(at + CentralHeader, nameLength))) { at = next; continue; }

            long stored = U32(b, at + 20), local = U32(b, at + 42);
            // A comment or an extra field could hold a ZIP64 end record, which makes some readers use another directory.
            if (i != count - 1 || next != end || next != at + CentralHeader + nameLength || U16(b, at + 8) != 0 || U16(b, at + 10) != 0 || U32(b, at + 24) != stored
                || local + LocalHeader > start || U32(b, (int)local) != 0x04034b50
                || U16(b, (int)local + 26) != nameLength || local + LocalHeader + nameLength > start || !IsSignature(b.Slice((int)local + LocalHeader, nameLength))
                || local + LocalHeader + nameLength + stored != start
                || !b.Slice((int)local + 4, CommonHeader).SequenceEqual(b.Slice(at + 6, CommonHeader)))
                throw new InvalidDataException($"The package's {SignatureFile} isn't where or how NuGet puts it.");

            // The files, then the directory, then the end record, which has the directory's new size and place.
            int directory = at - (int)start;
            byte[] built = [.. b[..(int)local], .. b.Slice((int)start, directory), .. b[end..]];
            Span<byte> tail = built.AsSpan(built.Length - EndRecord);
            BinaryPrimitives.WriteUInt16LittleEndian(tail[8..], (ushort)(count - 1));
            BinaryPrimitives.WriteUInt16LittleEndian(tail[10..], (ushort)(count - 1));
            BinaryPrimitives.WriteUInt32LittleEndian(tail[12..], (uint)directory);
            BinaryPrimitives.WriteUInt32LittleEndian(tail[16..], (uint)local);
            return built;
        }
        return at == end ? null : throw Damaged();
    }

    private static InvalidDataException Damaged() => new("Not a NuGet package: the archive's directory is damaged.");
    private static bool IsSignature(ReadOnlySpan<byte> name) => Ascii.Equals(name, SignatureFile);
    private static uint U32(ReadOnlySpan<byte> b, int at) => BinaryPrimitives.ReadUInt32LittleEndian(b[at..]);
    private static ushort U16(ReadOnlySpan<byte> b, int at) => BinaryPrimitives.ReadUInt16LittleEndian(b[at..]);
}
