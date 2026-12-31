using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace DotProof.Model;

/// <summary>Weights in the safetensors format, in one file (<see cref="SafetensorsFile"/>) or several (<see cref="ShardedSafetensors"/>).</summary>
public interface ISafetensors : IDisposable
{
    /// <summary>Every tensor by name.</summary>
    IReadOnlyDictionary<string, SafetensorsTensor> Tensors { get; }

    /// <summary>Length of the weight files together.</summary>
    long Length { get; }

    /// <summary>
    /// Reads <paramref name="bits"/>.Length values of a BF16 or F32 tensor of <see cref="Tensors"/>, from element
    /// <paramref name="start"/> in row-major order, as float32 bits.
    /// </summary>
    void ReadFloatBits(SafetensorsTensor tensor, long start, Span<uint> bits);

    /// <summary>What a receipt or manifest records as the checkpoint's SHA-256.</summary>
    byte[] Sha256();

    /// <summary>Opens a .safetensors file or, if the name ends in <see cref="ShardedSafetensors.IndexSuffix"/>, an index and the files it names.</summary>
    static ISafetensors Open(string path)
    {
        ArgumentNullException.ThrowIfNull(path);
        return path.EndsWith(ShardedSafetensors.IndexSuffix, StringComparison.OrdinalIgnoreCase) ? ShardedSafetensors.Open(path) : SafetensorsFile.Open(path);
    }
}

/// <summary>
/// Weights that Hugging Face split over several safetensors files (shards), found through model.safetensors.index.json.
/// </summary>
/// <remarks>
/// <para>
/// The index's weight_map names the shard that holds each tensor. The index is not trusted: it is at most
/// <see cref="MaxIndexBytes"/> of strict JSON; a shard's name must be a plain file name, so an index can't reach outside
/// its own folder; and every shard must hold exactly the tensors the index says it does. Each shard is checked as
/// <see cref="SafetensorsFile"/> describes. A broken file gives <see cref="InvalidDataException"/>. The index's metadata
/// is ignored, because it doesn't affect the weights and published files often have it wrong.
/// </para>
/// <para>All shards stay open until this is disposed. Not safe to use from several threads at once.</para>
/// </remarks>
public sealed class ShardedSafetensors : ISafetensors
{
    /// <summary>How the name of an index file ends.</summary>
    public const string IndexSuffix = ".index.json";

    /// <summary>The largest index accepted, enough for tens of thousands of tensors.</summary>
    public const int MaxIndexBytes = 4 << 20;

    /// <summary>The most shards accepted, because all of them are open at once.</summary>
    public const int MaxShards = 512;

    private readonly SortedDictionary<string, SafetensorsFile> _shards = new(StringComparer.Ordinal);
    private readonly Dictionary<string, SafetensorsTensor> _tensors = [];
    private readonly Dictionary<string, SafetensorsFile> _shardOf = []; // by tensor name

    /// <summary>Every tensor by name. A tensor's offset is its place in its own shard.</summary>
    public IReadOnlyDictionary<string, SafetensorsTensor> Tensors => _tensors;

    /// <summary>Length of all shards together, without the index.</summary>
    public long Length { get; }

    /// <summary>The shards' file names, in the order <see cref="Sha256"/> takes them.</summary>
    public IReadOnlyCollection<string> Shards => _shards.Keys;

    /// <summary>Opens an index file and the shards beside it.</summary>
    public static ShardedSafetensors Open(string indexPath)
    {
        ArgumentNullException.ThrowIfNull(indexPath);
        byte[] index;
        using (FileStream file = File.OpenRead(indexPath))
        {
            if (file.Length > MaxIndexBytes) throw TooLong(file.Length);
            index = new byte[file.Length];
            file.ReadExactly(index);
        }
        string folder = Path.GetDirectoryName(Path.GetFullPath(indexPath))!;
        return new ShardedSafetensors(index, name => new FileStream(Path.Combine(folder, name), FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 0));
    }

    /// <summary>Reads an index and opens every shard it names.</summary>
    /// <param name="open">
    /// Opens a shard as a seekable stream, given its name in the index: letters, digits, dots, hyphens and underscores,
    /// not starting with a dot and ending in .safetensors.
    /// </param>
    public ShardedSafetensors(ReadOnlyMemory<byte> index, Func<string, Stream> open)
    {
        ArgumentNullException.ThrowIfNull(open);
        try
        {
            long headerBytes = 0;
            foreach ((string name, HashSet<string> tensors) in ReadIndex(index))
            {
                SafetensorsFile shard;
                try
                {
                    shard = new SafetensorsFile(open(name));
                }
                catch (InvalidDataException e)
                {
                    throw new InvalidDataException($"{name}: {e.Message}", e);
                }
                _shards.Add(name, shard);
                Length += shard.Length;
                // Together the headers get no more room than one file's.
                headerBytes += shard.HeaderBytes;
                if (headerBytes > SafetensorsFile.MaxHeaderBytes) throw new InvalidDataException($"The shards' headers take more than {SafetensorsFile.MaxHeaderBytes} bytes together.");

                foreach (SafetensorsTensor t in shard.Tensors.Values)
                {
                    if (!tensors.Remove(t.Name)) throw new InvalidDataException($"{name} holds {t.Name}, but the index doesn't say so.");
                    _tensors.Add(t.Name, t); // new, because the index has each name once
                    _shardOf.Add(t.Name, shard);
                }
                if (tensors.Count > 0) throw new InvalidDataException($"The index says {name} holds {tensors.Order(StringComparer.Ordinal).First()}, but it doesn't.");
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <inheritdoc/>
    public void ReadFloatBits(SafetensorsTensor tensor, long start, Span<uint> bits)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        if (!_tensors.TryGetValue(tensor.Name, out SafetensorsTensor? own) || !ReferenceEquals(own, tensor))
            throw new ArgumentException("The tensor is not one of these files'.", nameof(tensor));
        _shardOf[tensor.Name].ReadFloatBits(tensor, start, bits);
    }

    /// <summary>
    /// SHA-256 of a list of the shards' own hashes: for each shard, by name in ASCII order, its SHA-256 in lower-case hex,
    /// two spaces, its name and a line feed. That is what <c>sha256sum</c> prints for them. The index isn't
    /// included, because it says nothing that the shards don't.
    /// </summary>
    public byte[] Sha256()
    {
        var list = new StringBuilder();
        foreach ((string name, SafetensorsFile shard) in _shards) list.Append(Convert.ToHexStringLower(shard.Sha256())).Append("  ").Append(name).Append('\n');
        return SHA256.HashData(Encoding.ASCII.GetBytes(list.ToString()));
    }

    public void Dispose()
    {
        foreach (SafetensorsFile shard in _shards.Values) shard.Dispose();
    }

    // The names of the tensors in each shard.
    private static Dictionary<string, HashSet<string>> ReadIndex(ReadOnlyMemory<byte> json)
    {
        if (json.Length > MaxIndexBytes) throw TooLong(json.Length);
        using JsonDocument doc = StrictJson.Parse(json, "index", maxDepth: 64);
        JsonElement map = StrictJson.Properties(doc.RootElement, "index").FirstOrDefault(p => p.Name == "weight_map").Value;
        if (map.ValueKind == JsonValueKind.Undefined) throw new InvalidDataException("The index has no weight_map.");
        var shards = new Dictionary<string, HashSet<string>>();
        foreach ((string tensor, JsonElement value) in StrictJson.Properties(map, "weight_map"))
        {
            string? shard = StrictJson.Text(value);
            if (shard is null || !IsFileName(shard)) throw new InvalidDataException("weight_map has a value that is not the plain name of a .safetensors file.");
            if (!shards.TryGetValue(shard, out HashSet<string>? tensors))
            {
                if (shards.Count == MaxShards) throw new InvalidDataException($"The index names more than {MaxShards} files.");
                shards.Add(shard, tensors = []);
            }
            tensors.Add(tensor);
        }
        return shards;
    }

    private static bool IsFileName(string name) =>
        name.Length <= 255 && !name.StartsWith('.') && name.EndsWith(".safetensors", StringComparison.Ordinal)
        && name.All(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '-' or '_');

    private static InvalidDataException TooLong(long length) => new($"The index has {length} bytes; at most {MaxIndexBytes} are allowed.");
}
