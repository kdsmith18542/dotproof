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
        try
        {
            File.WriteAllBytes(temp, payload.ToArray());
            File.Move(temp, path, overwrite: true);
        }
        catch
        {
            File.Delete(temp); // a full disk, for example, would otherwise keep part of the tile
            throw;
        }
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

/// <summary>
/// An in-memory cache in front of another store, holding at most a chosen number of bytes and evicting the least
/// recently used tile first. A streamed layer's tiles, the pass that hashes the integer model, and a later run in
/// the same process are then served from memory instead of re-reading the underlying store. The cache is only an
/// optimization: <see cref="TileReader"/> still checks every tile against its id, cache hits included, and still
/// counts every tile it is handed, so a plan's predicted reads are the same with or without a cache. A tile larger
/// than the cache, or larger than the caller's destination buffer (so only part of it arrived), is never cached, and
/// neither is one that doesn't match its id, so the next read asks the store again.
/// </summary>
public sealed class CachingTileStore : ITileStore
{
    private readonly ITileStore _inner;
    private readonly Dictionary<string, (byte[] Payload, LinkedListNode<string> Node)> _tiles = [];
    private readonly LinkedList<string> _order = []; // most recently used first
    private readonly object _gate = new();
    private long _bytes;
    private long _hits;
    private long _underlyingTiles;
    private long _underlyingBytes;

    public CachingTileStore(ITileStore inner, long capacityBytes)
    {
        ArgumentNullException.ThrowIfNull(inner);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacityBytes);
        (_inner, CapacityBytes) = (inner, capacityBytes);
    }

    public long CapacityBytes { get; }
    public long CachedBytes { get { lock (_gate) return _bytes; } }
    public int CachedTiles { get { lock (_gate) return _tiles.Count; } }
    public long Hits { get { lock (_gate) return _hits; } }

    /// <summary>Tiles actually fetched from the underlying store.</summary>
    public long UnderlyingTilesRead { get { lock (_gate) return _underlyingTiles; } }
    public long UnderlyingBytesRead { get { lock (_gate) return _underlyingBytes; } }

    public bool IsCached(ReadOnlySpan<byte> id)
    {
        lock (_gate) return _tiles.ContainsKey(Convert.ToHexStringLower(id));
    }

    public long Read(ReadOnlySpan<byte> id, Span<byte> destination)
    {
        string key = Convert.ToHexStringLower(id);
        lock (_gate)
        {
            if (_tiles.TryGetValue(key, out (byte[] Payload, LinkedListNode<string> Node) entry))
            {
                _order.Remove(entry.Node);
                _order.AddFirst(entry.Node);
                _hits++;
                entry.Payload.AsSpan(0, Math.Min(entry.Payload.Length, destination.Length)).CopyTo(destination);
                return entry.Payload.Length;
            }
        }
        long length = _inner.Read(id, destination);
        if (length < 0) return -1;
        bool keep = length <= destination.Length && length <= CapacityBytes && Matches(id, destination[..(int)length]);
        lock (_gate)
        {
            _underlyingTiles++;
            _underlyingBytes += length;
            if (keep) Put(key, destination[..(int)length].ToArray());
        }
        return length;
    }

    public void Write(ReadOnlySpan<byte> id, ReadOnlySpan<byte> payload)
    {
        _inner.Write(id, payload);
        string key = Convert.ToHexStringLower(id);
        bool keep = payload.Length <= CapacityBytes && Matches(id, payload);
        lock (_gate)
        {
            if (!keep) Remove(key);
            else Put(key, payload.ToArray());
        }
    }

    private static bool Matches(ReadOnlySpan<byte> id, ReadOnlySpan<byte> payload)
    {
        Span<byte> actual = stackalloc byte[32];
        SHA256.HashData(payload, actual);
        return actual.SequenceEqual(id);
    }

    // The caller holds the gate and the payload fits the cache on its own.
    private void Put(string key, byte[] payload)
    {
        Remove(key);
        while (_bytes + payload.Length > CapacityBytes && _order.Last is LinkedListNode<string> last)
        {
            _bytes -= _tiles[last.Value].Payload.Length;
            _tiles.Remove(last.Value);
            _order.RemoveLast();
        }
        LinkedListNode<string> node = _order.AddFirst(key);
        _tiles[key] = (payload, node);
        _bytes += payload.Length;
    }

    private void Remove(string key)
    {
        if (_tiles.TryGetValue(key, out (byte[] Payload, LinkedListNode<string> Node) entry))
        {
            _bytes -= entry.Payload.Length;
            _tiles.Remove(key);
            _order.Remove(entry.Node);
        }
    }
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
