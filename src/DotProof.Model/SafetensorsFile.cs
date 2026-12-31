using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Unicode;

namespace DotProof.Model;

/// <summary>One tensor in a safetensors file.</summary>
/// <param name="DType">The element type as the file names it, such as "BF16".</param>
/// <param name="Offset">Where its first byte is in the file.</param>
/// <param name="Bytes">How many bytes it takes; always the shape's element count times the element size.</param>
public sealed record SafetensorsTensor(string Name, string DType, IReadOnlyList<long> Shape, long Offset, long Bytes);

/// <summary>
/// A safetensors file, read a piece at a time: opening it reads only the header, and tensors are read on request, so
/// the file can be larger than memory or than one .NET array.
/// </summary>
/// <remarks>
/// <para>
/// Layout: an unsigned 64-bit header length, a JSON header of that many bytes, then the tensors' bytes. The header maps
/// each tensor's name to its dtype, shape and [begin, end) offsets into the bytes after the header. All values are
/// little-endian.
/// </para>
/// <para>
/// The file is not trusted. Opening it checks everything the format promises: the header is at most
/// <see cref="MaxHeaderBytes"/> of strict JSON with no repeated name, every tensor's size matches its shape, and the
/// tensors cover the bytes after the header exactly once, with no gap, overlap or leftover. A broken file gives
/// <see cref="InvalidDataException"/>. Nothing is allocated for a size the file doesn't back with real bytes.
/// </para>
/// <para>Not safe to use from several threads at once, because reads share the stream's position.</para>
/// </remarks>
public sealed class SafetensorsFile : ISafetensors
{
    /// <summary>The largest header accepted, the same limit as the reference implementation.</summary>
    public const int MaxHeaderBytes = 100_000_000;

    private readonly Stream _stream;
    private readonly bool _leaveOpen;
    private readonly byte[] _buffer = new byte[1 << 16];

    /// <summary>Every tensor by name.</summary>
    public IReadOnlyDictionary<string, SafetensorsTensor> Tensors { get; }

    /// <summary>Length of the whole file.</summary>
    public long Length { get; }

    /// <summary>Length of the JSON header.</summary>
    internal int HeaderBytes { get; private set; }

    /// <summary>Opens a file and checks its header. The file can't be opened for writing on Windows until this is disposed.</summary>
    public static SafetensorsFile Open(string path) =>
        new(new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 0));

    /// <summary>Reads the header from the start of a seekable stream and checks it.</summary>
    /// <param name="leaveOpen">Whether the stream stays open when this is disposed, or when the header is refused.</param>
    public SafetensorsFile(Stream stream, bool leaveOpen = false)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanSeek) throw new ArgumentException("The stream must be seekable.", nameof(stream));
        (_stream, _leaveOpen) = (stream, leaveOpen);
        try
        {
            Length = stream.Length;
            Tensors = ReadHeader();
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>
    /// Reads <paramref name="bits"/>.Length values of a BF16 or F32 tensor, from element <paramref name="start"/> in
    /// row-major order, as float32 bits. A bfloat16 is the top half of a float32, so both are exact.
    /// </summary>
    public void ReadFloatBits(SafetensorsTensor tensor, long start, Span<uint> bits)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        int size = tensor.DType switch
        {
            "BF16" => 2,
            "F32" => 4,
            _ => throw new InvalidDataException($"{tensor.Name} is {tensor.DType}; only BF16 and F32 weights are supported."),
        };
        ArgumentOutOfRangeException.ThrowIfNegative(start);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(start, tensor.Bytes / size - bits.Length);
        _stream.Position = tensor.Offset + start * size;
        while (bits.Length > 0)
        {
            int n = Math.Min(bits.Length, _buffer.Length / size);
            Span<byte> raw = _buffer.AsSpan(0, n * size);
            Fill(raw);
            if (size == 2)
                for (int i = 0; i < n; i++) bits[i] = (uint)BinaryPrimitives.ReadUInt16LittleEndian(raw[(2 * i)..]) << 16;
            else
                for (int i = 0; i < n; i++) bits[i] = BinaryPrimitives.ReadUInt32LittleEndian(raw[(4 * i)..]);
            bits = bits[n..];
        }
    }

    /// <summary>SHA-256 of the whole file, header included, which is what a receipt or manifest records for a checkpoint.</summary>
    public byte[] Sha256()
    {
        _stream.Position = 0;
        return SHA256.HashData(_stream);
    }

    public void Dispose()
    {
        if (!_leaveOpen) _stream.Dispose();
    }

    private void Fill(Span<byte> target)
    {
        try
        {
            _stream.ReadExactly(target);
        }
        catch (EndOfStreamException e)
        {
            throw new InvalidDataException("The file got shorter while it was being read.", e);
        }
    }

    private Dictionary<string, SafetensorsTensor> ReadHeader()
    {
        if (Length < 8) throw new InvalidDataException("The file is too short for a safetensors header.");
        _stream.Position = 0;
        Span<byte> prefix = stackalloc byte[8];
        Fill(prefix);
        ulong headerBytes = BinaryPrimitives.ReadUInt64LittleEndian(prefix);
        if (headerBytes > MaxHeaderBytes) throw new InvalidDataException($"The header claims {headerBytes} bytes; at most {MaxHeaderBytes} are allowed. Is this a safetensors file?");
        if (headerBytes > (ulong)(Length - 8)) throw new InvalidDataException($"The header claims {headerBytes} bytes, but only {Length - 8} follow.");
        var json = new byte[HeaderBytes = (int)headerBytes];
        Fill(json);
        if (json.Length == 0 || json[0] != (byte)'{') throw new InvalidDataException("The header doesn't start with a JSON object.");

        long dataStart = 8 + json.Length, dataBytes = Length - dataStart;
        var tensors = new Dictionary<string, SafetensorsTensor>();
        using JsonDocument doc = StrictJson.Parse(json, "header", maxDepth: 3);
        foreach ((string name, JsonElement value) in StrictJson.Properties(doc.RootElement, "header"))
        {
            if (name == "__metadata__")
            {
                // Free text about the file. Nothing here uses it, but it has to be what the format allows.
                foreach ((string key, JsonElement text) in StrictJson.Properties(value, name))
                    if (text.ValueKind != JsonValueKind.String) throw new InvalidDataException($"__metadata__ value \"{key}\" is not a string.");
                continue;
            }
            tensors.Add(name, ReadTensor(name, value, dataStart, dataBytes));
        }

        // The tensors must tile the data exactly, so no byte of the file is unaccounted for or used twice.
        long end = dataStart;
        foreach (SafetensorsTensor t in tensors.Values.OrderBy(t => t.Offset).ThenBy(t => t.Bytes))
        {
            if (t.Offset != end) throw new InvalidDataException($"{t.Name} starts at data byte {t.Offset - dataStart}; the tensors before it end at {end - dataStart}.");
            end += t.Bytes;
        }
        if (end != Length) throw new InvalidDataException($"The tensors end at data byte {end - dataStart}, but the file has {dataBytes}.");
        return tensors;
    }

    private static SafetensorsTensor ReadTensor(string name, JsonElement value, long dataStart, long dataBytes)
    {
        string? dtype = null;
        long[]? shape = null, offsets = null;
        foreach ((string field, JsonElement v) in StrictJson.Properties(value, name))
        {
            switch (field)
            {
                case "dtype": dtype = StrictJson.Text(v) ?? throw new InvalidDataException($"{name}: dtype is not a string."); break;
                case "shape": shape = Sizes(v, name, field); break;
                case "data_offsets": offsets = Sizes(v, name, field); break;
                default: throw new InvalidDataException($"{name}: unknown field \"{field}\".");
            }
        }
        if (dtype is null || shape is null || offsets is null) throw new InvalidDataException($"{name} needs dtype, shape and data_offsets.");
        if (offsets.Length != 2 || offsets[0] > offsets[1] || offsets[1] > dataBytes)
            throw new InvalidDataException($"{name}: data_offsets must be a begin and an end within the file's {dataBytes} data bytes.");

        // Stops as soon as the product passes the file's size, so it can't overflow. A zero size makes the tensor empty.
        long bytes = ElementBytes(dtype) ?? throw new InvalidDataException($"{name} has the unsupported dtype \"{dtype}\".");
        if (shape.Contains(0)) bytes = 0;
        foreach (long d in shape)
        {
            if (bytes == 0) break;
            if (d > dataBytes / bytes) throw new InvalidDataException($"{name}: its shape needs more bytes than the file has.");
            bytes *= d;
        }
        if (bytes != offsets[1] - offsets[0]) throw new InvalidDataException($"{name}: its shape needs {bytes} bytes, but its data_offsets give {offsets[1] - offsets[0]}.");
        return new SafetensorsTensor(name, dtype, shape, dataStart + offsets[0], bytes);
    }

    private static long[] Sizes(JsonElement value, string name, string field)
    {
        if (value.ValueKind != JsonValueKind.Array) throw new InvalidDataException($"{name}: {field} is not a list.");
        var sizes = new long[value.GetArrayLength()];
        int i = 0;
        foreach (JsonElement e in value.EnumerateArray())
        {
            if (e.ValueKind != JsonValueKind.Number || !e.TryGetInt64(out long n) || n < 0)
                throw new InvalidDataException($"{name}: {field} holds something other than a whole number from 0 up.");
            sizes[i++] = n;
        }
        return sizes;
    }

    // Types of a byte or more. Other tensors in a file can have any of these; the weights must be BF16 or F32.
    private static long? ElementBytes(string dtype) => dtype switch
    {
        "BOOL" or "U8" or "I8" or "F8_E5M2" or "F8_E4M3" => 1,
        "U16" or "I16" or "F16" or "BF16" => 2,
        "U32" or "I32" or "F32" => 4,
        "U64" or "I64" or "F64" or "C64" => 8,
        _ => null,
    };
}

/// <summary>
/// JSON from an untrusted file: valid UTF-8, no comments or trailing commas, and no name twice in one object, because
/// readers disagree on which of the two counts. Every failure is an <see cref="InvalidDataException"/>.
/// </summary>
internal static class StrictJson
{
    public static JsonDocument Parse(ReadOnlyMemory<byte> utf8, string what, int maxDepth)
    {
        if (!Utf8.IsValid(utf8.Span)) throw new InvalidDataException($"The {what} is not valid UTF-8.");
        try
        {
            return JsonDocument.Parse(utf8, new JsonDocumentOptions { MaxDepth = maxDepth });
        }
        catch (JsonException e)
        {
            throw new InvalidDataException($"The {what} is not valid JSON: {e.Message}", e);
        }
    }

    /// <summary>A string's value, or null if this isn't a string or escapes half of a surrogate pair.</summary>
    public static string? Text(JsonElement value)
    {
        try
        {
            return value.ValueKind == JsonValueKind.String ? value.GetString() : null;
        }
        catch (InvalidOperationException)
        {
            return null;
        }
    }

    /// <summary>An object's members in order, after checking that it is an object and that no name repeats.</summary>
    public static List<(string Name, JsonElement Value)> Properties(JsonElement value, string what)
    {
        if (value.ValueKind != JsonValueKind.Object) throw new InvalidDataException($"{what} is not a JSON object.");
        var seen = new HashSet<string>();
        var list = new List<(string, JsonElement)>();
        foreach (JsonProperty p in value.EnumerateObject())
        {
            string name;
            try
            {
                name = p.Name;
            }
            catch (InvalidOperationException e) // half of a surrogate pair, written as an escape
            {
                throw new InvalidDataException($"{what} has a name that is not valid text.", e);
            }
            if (!seen.Add(name)) throw new InvalidDataException($"{what} has \"{name}\" twice.");
            list.Add((name, p.Value));
        }
        return list;
    }
}
