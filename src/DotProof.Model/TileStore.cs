using System.Security.Cryptography;

namespace DotProof.Model;

/// <summary>
/// Where tiles live, by id (the SHA-256 of the payload). A store is untrusted: <see cref="TileReader"/> checks every
/// tile it reads against its id and expected length, so a store can lose or damage tiles but can't change the model.
/// </summary>
public interface ITileStore
{
    /// <summary>
    /// Copies tile <paramref name="id"/> into <paramref name="destination"/> (as much as fits) and returns the stored
    /// tile's full length, or −1 if the store doesn't have it.
    /// </summary>
    long Read(ReadOnlySpan<byte> id, Span<byte> destination);

    /// <summary>Stores a tile. A store may skip a tile it already has.</summary>
    void Write(ReadOnlySpan<byte> id, ReadOnlySpan<byte> payload);
}

/// <summary>Tiles as files in one directory, each named by its id in lowercase hex.</summary>
public sealed class DirectoryTileStore : ITileStore
{
    public string Root { get; }

    public DirectoryTileStore(string root)
    {
        ArgumentException.ThrowIfNullOrEmpty(root);
        Root = root;
    }

    public string PathOf(ReadOnlySpan<byte> id) => Path.Combine(Root, Convert.ToHexStringLower(id));

    public long Read(ReadOnlySpan<byte> id, Span<byte> destination)
    {
        string path = PathOf(id);
        if (!File.Exists(path)) return -1;
        using var f = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1, FileOptions.SequentialScan);
        long length = f.Length;
        f.ReadExactly(destination[..(int)Math.Min(length, destination.Length)]);
        return length;
    }

    public void Write(ReadOnlySpan<byte> id, ReadOnlySpan<byte> payload)
    {
        Directory.CreateDirectory(Root);
        string path = PathOf(id);
        // Keep a tile already there only if it is intact; otherwise replace it.
        if (File.Exists(path) && SHA256.HashData(File.ReadAllBytes(path)).AsSpan().SequenceEqual(id)) return;
        string temp = path + ".tmp-" + Guid.NewGuid().ToString("N");
        File.WriteAllBytes(temp, payload.ToArray());
        File.Move(temp, path, overwrite: true);
    }
}

/// <summary>Tiles in memory, for tests and machines without a file system.</summary>
public sealed class MemoryTileStore : ITileStore
{
    private readonly Dictionary<string, byte[]> _tiles = [];

    public int Count => _tiles.Count;
    public long TotalBytes => _tiles.Values.Sum(t => (long)t.Length);
    public IEnumerable<byte[]> Ids => _tiles.Keys.Select(Convert.FromHexString);

    public long Read(ReadOnlySpan<byte> id, Span<byte> destination)
    {
        if (!_tiles.TryGetValue(Convert.ToHexStringLower(id), out byte[]? tile)) return -1;
        tile.AsSpan(0, Math.Min(tile.Length, destination.Length)).CopyTo(destination);
        return tile.Length;
    }

    public void Write(ReadOnlySpan<byte> id, ReadOnlySpan<byte> payload) => _tiles[Convert.ToHexStringLower(id)] = payload.ToArray();

    /// <summary>A copy, to damage in tests without touching the original.</summary>
    public MemoryTileStore Clone()
    {
        var copy = new MemoryTileStore();
        foreach ((string id, byte[] tile) in _tiles) copy._tiles[id] = [.. tile];
        return copy;
    }

    /// <summary>Replaces a tile's bytes without changing its id (for tests: a store that went bad).</summary>
    public void Replace(ReadOnlySpan<byte> id, byte[] payload) => _tiles[Convert.ToHexStringLower(id)] = payload;

    public bool Remove(ReadOnlySpan<byte> id) => _tiles.Remove(Convert.ToHexStringLower(id));
}

/// <summary>Why a tile couldn't be used.</summary>
public enum TileProblem
{
    Missing,
    WrongLength,
    WrongHash,
}

/// <summary>A tile was missing or didn't match its id: the store can't give this model.</summary>
public sealed class TileException(TileProblem problem, string message) : IOException(message)
{
    public TileProblem Problem { get; } = problem;
}

/// <summary>
/// Reads tiles from an untrusted store into one reused buffer, checking each tile's length and SHA-256, and counts
/// what it read.
/// </summary>
public sealed class TileReader
{
    private readonly ITileStore _store;
    private readonly byte[] _buffer;

    public TileReader(ITileStore store, int largestTile)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(largestTile);
        (_store, _buffer) = (store, new byte[largestTile]);
    }

    /// <summary>Bytes of the read buffer.</summary>
    public int BufferBytes => _buffer.Length;

    public long TilesRead { get; private set; }
    public long BytesRead { get; private set; }

    /// <summary>Reads one tile; the span is valid until the next read. Throws <see cref="TileException"/> if it isn't right.</summary>
    public ReadOnlySpan<byte> Read(byte[] id, int bytes, string what)
    {
        if (bytes > _buffer.Length) throw new ArgumentOutOfRangeException(nameof(bytes), "Larger than the read buffer.");
        Span<byte> dest = _buffer.AsSpan(0, bytes);
        long stored = _store.Read(id, dest);
        if (stored < 0) throw new TileException(TileProblem.Missing, $"{what}: tile {Short(id)} is not in the store");
        TilesRead++;
        BytesRead += Math.Min(stored, bytes);
        if (stored != bytes) throw new TileException(TileProblem.WrongLength, $"{what}: tile {Short(id)} is {stored} bytes; it must be {bytes}");
        Span<byte> actual = stackalloc byte[32];
        SHA256.HashData(dest, actual);
        if (!CryptographicOperations.FixedTimeEquals(actual, id))
            throw new TileException(TileProblem.WrongHash, $"{what}: tile {Short(id)} doesn't match its SHA-256");
        return dest;
    }

    private static string Short(byte[] id) => Convert.ToHexStringLower(id)[..16];
}
