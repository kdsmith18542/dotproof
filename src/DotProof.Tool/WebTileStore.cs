using System.Net;
using System.Runtime.Versioning;
using System.Security.Cryptography;
using DotProof.Model;

namespace DotProof.Tools;

/// <summary>
/// Tiles on a web server, each at the address followed by a slash and the tile's id, which is how any server shows a directory of
/// tiles. Every tile that arrives intact is kept in a directory, and asked for only once: a run that streams its layers reads
/// them again on every pass. <see cref="Fetch"/> downloads several at a time before a run starts; <see cref="Read"/> gets any that are
/// still missing, one at a time.
/// </summary>
/// <remarks>
/// Neither the server nor the directory is trusted. <see cref="TileReader"/> checks what this store returns, and the store itself
/// keeps only tiles that match their id, and downloads one again if its copy on disk no longer does. A tile the server doesn't
/// have is missing, as in any store. A server that can't be reached or keeps failing is an <see cref="IOException"/> that isn't a
/// <see cref="TileException"/>, because it says nothing about the model.
/// </remarks>
[UnsupportedOSPlatform("browser")]
internal sealed class WebTileStore : ITileStore, IDisposable
{
    private const int Attempts = 4;
    /// <summary>The most tiles <see cref="Fetch"/> downloads at the same time, each on a connection of its own.</summary>
    internal const int MostAtOnce = 8;
    // The most memory for tiles on their way, so that large tiles don't take a lot of it: 8 of the default size take 2 MiB.
    private const long MostBuffered = 16 << 20;
    // A tile must arrive at this rate at least, on top of the time limit, so a server can't hold a run up forever with a byte now and then.
    private const double LeastBytesPerSecond = 16 * 1024;
    private static readonly TimeSpan LongestWait = TimeSpan.FromSeconds(30);

    private readonly string _address;
    private readonly DirectoryTileStore _disk;
    private readonly Action<string> _log;
    private readonly TimeSpan _timeout, _firstWait;
    private readonly HttpClient _http = new(new SocketsHttpHandler { UseCookies = false, MaxAutomaticRedirections = 5 })
    {
        Timeout = Timeout.InfiniteTimeSpan, // it wouldn't cover the body; Download has its own limits
    };
    private byte[] _buffer = [];
    private long _tilesDownloaded, _bytesDownloaded; // counted by several downloads at once

    /// <param name="address">Where the tiles are: an address that <see cref="IsAddress"/> accepts.</param>
    /// <param name="directory">Where to keep the tiles; created with the first one.</param>
    /// <param name="log">Is told about failures that are tried again.</param>
    /// <param name="timeout">How long to wait for an answer, and for more of a tile (default: 30 seconds).</param>
    /// <param name="firstWait">How long to wait before the second attempt (default: a second); each later wait is twice as long.</param>
    public WebTileStore(string address, string directory, Action<string> log, TimeSpan? timeout = null, TimeSpan? firstWait = null)
    {
        if (!IsAddress(address)) throw new ArgumentException($"{address} is not an https address.");
        _address = address.TrimEnd('/');
        _disk = new DirectoryTileStore(directory);
        _log = log;
        _timeout = timeout ?? TimeSpan.FromSeconds(30);
        _firstWait = firstWait ?? TimeSpan.FromSeconds(1);
        _http.DefaultRequestHeaders.UserAgent.ParseAdd("DotProof");
    }

    public string Directory => _disk.Root;
    public long TilesDownloaded => Interlocked.Read(ref _tilesDownloaded);
    public long BytesDownloaded => Interlocked.Read(ref _bytesDownloaded);
    public long TilesFromDisk { get; private set; }

    /// <summary>
    /// Whether DotProof sends requests to this address: https, or plain http to this machine, for someone who runs a server of
    /// their own, without a query, fragment or password.
    /// </summary>
    public static bool IsAddress(string url) => Uri.TryCreate(url, UriKind.Absolute, out Uri? u)
        && (u.Scheme == Uri.UriSchemeHttps || (u.Scheme == Uri.UriSchemeHttp && u.IsLoopback))
        && u.Query.Length == 0 && u.Fragment.Length == 0 && u.UserInfo.Length == 0;

    /// <summary>The directory for downloaded tiles unless another is named: in the user's cache. Null if the user has no home directory.</summary>
    public static string? DefaultDirectory()
    {
        string cache;
        if (OperatingSystem.IsWindows()) cache = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        else if (Environment.GetEnvironmentVariable("XDG_CACHE_HOME") is { } xdg && Path.IsPathRooted(xdg)) cache = xdg;
        else
        {
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            cache = home.Length == 0 ? "" : OperatingSystem.IsMacOS() ? Path.Combine(home, "Library", "Caches") : Path.Combine(home, ".cache");
        }
        return cache.Length == 0 ? null : Path.Combine(cache, "dotproof", "tiles");
    }

    public long Read(ReadOnlySpan<byte> id, Span<byte> destination)
    {
        long length = _disk.Read(id, destination);
        if (Matches(id, destination, length))
        {
            TilesFromDisk++;
            return length;
        }
        if (_buffer.Length < destination.Length) _buffer = new byte[destination.Length];
        length = Download(Convert.ToHexStringLower(id), _buffer, destination.Length);
        if (length < 0) return -1;
        _buffer.AsSpan(0, (int)Math.Min(length, destination.Length)).CopyTo(destination);
        Keep(id, destination, length); // a tile that isn't right is left for the reader to refuse
        return length;
    }

    /// <summary>
    /// Downloads the tiles that aren't on disk yet, several at a time. The buffers for them stay within <paramref name="memory"/> and are
    /// free again when this returns, so a run that starts afterwards can have all of it.
    /// </summary>
    /// <remarks>
    /// It starts with one tile, and has one more on its way after each that arrives. After a failure it waits for the others and tries
    /// that tile again on its own. If there were others, it then downloads at most half as many at once: a server that limits connections, or a slow line,
    /// ends up with one at a time. It stops at a tile that is missing or wrong, which <see cref="Read"/> then finds again, so that the
    /// reader says what is wrong. A file on disk that isn't its tile is left to <see cref="Read"/> too.
    /// </remarks>
    /// <param name="tiles">The tiles, in any order; one that is listed twice is downloaded once.</param>
    /// <param name="memory">Bytes that the tiles on their way may take. One tile is always allowed.</param>
    public void Fetch(IEnumerable<(byte[] Id, int Bytes)> tiles, long memory)
    {
        var seen = new HashSet<string>();
        var left = new Stack<(byte[] Id, int Bytes)>(tiles.Where(t => seen.Add(Convert.ToHexStringLower(t.Id)) && !File.Exists(_disk.PathOf(t.Id))).Reverse());
        if (left.Count == 0) return;
        int largest = left.Max(t => t.Bytes);
        int most = (int)Math.Clamp(Math.Min(memory, MostBuffered) / largest, 1, MostAtOnce);
        int limit = 1;
        var free = new Stack<byte[]>();
        var running = new List<(Task<long> Task, (byte[] Id, int Bytes) Tile, byte[] Buffer)>();
        ((byte[] Id, int Bytes) Tile, Exception Why)? failed = null;
        bool stop = false;
        while (true)
        {
            while (!stop && failed is null && running.Count < limit && left.TryPop(out var next))
            {
                byte[] into = free.TryPop(out byte[]? used) ? used : new byte[largest];
                running.Add((DownloadOnce(Convert.ToHexStringLower(next.Id), into, next.Bytes), next, into));
            }
            if (running.Count == 0)
            {
                if (stop || failed is not var ((id, bytes), why)) return;
                if (limit > 1) most = limit / 2; // a tile that failed on its own says nothing about how many the server takes
                byte[] into = free.Peek();
                stop = !Keep(id, into.AsSpan(0, bytes), Download(Convert.ToHexStringLower(id), into, bytes, why));
                (limit, failed) = (Math.Min(2, most), null); // as after the first tile
                continue;
            }

            int i = Task.WaitAny([.. running.Select(r => r.Task)]);
            (Task<long> done, (byte[] Id, int Bytes) tile, byte[] buffer) = running[i];
            running.RemoveAt(i);
            free.Push(buffer);
            long length;
            try { length = done.GetAwaiter().GetResult(); }
            catch (TileException) { stop = true; continue; }
            catch (Exception e) when (IsFailure(e))
            {
                // Only the first is tried again on its own. The others most likely failed for the same reason.
                if (failed is null) failed = (tile, e);
                else left.Push(tile);
                continue;
            }
            if (!Keep(tile.Id, buffer.AsSpan(0, tile.Bytes), length)) stop = true;
            else if (failed is null) limit = Math.Min(limit + 1, most);
        }
    }

    // Keeps a tile that has arrived, or returns false if it isn't the right one.
    private bool Keep(ReadOnlySpan<byte> id, Span<byte> tile, long length)
    {
        if (!Matches(id, tile, length)) return false;
        try { _disk.Write(id, tile[..(int)length]); }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Windows doesn't replace a file that is being read, such as by another command that has just downloaded the same tile.
            if (!Matches(id, tile, _disk.Read(id, tile))) throw;
        }
        return true;
    }

    /// <summary>Tiles are made on this machine, so there is nothing to send.</summary>
    public void Write(ReadOnlySpan<byte> id, ReadOnlySpan<byte> payload) => throw new NotSupportedException("Tiles can't be written to a web server.");

    public void Dispose() => _http.Dispose();

    private static bool Matches(ReadOnlySpan<byte> id, ReadOnlySpan<byte> tile, long length)
    {
        if (length < 0 || length > tile.Length) return false;
        Span<byte> actual = stackalloc byte[32];
        SHA256.HashData(tile[..(int)length], actual);
        return actual.SequenceEqual(id);
    }

    // Gets a tile of at most this many bytes into the buffer and returns its length, or -1 if the server doesn't have it. Tries
    // again after a failure that may pass. The first attempt may already have been made, and have failed.
    private long Download(string name, byte[] buffer, int most, Exception? failed = null)
    {
        TimeSpan wait = _firstWait;
        for (int attempt = 1; ; attempt++, wait *= 2)
        {
            if (failed is null)
            {
                // The requests are asynchronous because a synchronous read of a body can't be given a time limit.
                try { return DownloadOnce(name, buffer, most).GetAwaiter().GetResult(); }
                catch (Exception e) when (IsFailure(e)) { failed = e; }
            }
            (string reason, bool mayPass, TimeSpan asked) = failed switch
            {
                RefusedException e => (e.Message, e.MayPass, e.RetryAfter),
                OperationCanceledException => ("no answer in time", true, TimeSpan.Zero),
                // The outer exceptions only point to the first one.
                HttpRequestException e => (e.GetBaseException().Message, e.HttpRequestError != HttpRequestError.SecureConnectionError, TimeSpan.Zero),
                _ => (failed.Message, true, TimeSpan.Zero),
            };
            failed = null;

            if (!mayPass || attempt == Attempts)
                throw new IOException($"Can't download tile {name[..16]} from {_address}: {reason.TrimEnd('.')}. The tiles downloaded so far are kept in {Directory}.");
            TimeSpan pause = asked > wait ? asked : wait;
            if (pause > LongestWait) pause = LongestWait;
            _log($"  tile {name[..16]}: {reason.TrimEnd('.')}; trying again in {pause.TotalSeconds:0.#} s");
            Thread.Sleep(pause);
        }
    }

    // Whether a download failed without saying anything about the tile.
    private static bool IsFailure(Exception e) => e is RefusedException or OperationCanceledException or HttpRequestException or (IOException and not TileException);

    private async Task<long> DownloadOnce(string name, byte[] buffer, int most)
    {
        using var limit = new CancellationTokenSource();
        long start = Environment.TickCount64;
        TimeSpan whole = _timeout + TimeSpan.FromSeconds(most / LeastBytesPerSecond);
        // Each wait ends at the time limit or when the whole tile should have been here, whichever is first.
        void Wait()
        {
            TimeSpan left = whole - TimeSpan.FromMilliseconds(Environment.TickCount64 - start);
            if (left <= TimeSpan.Zero) throw new OperationCanceledException();
            limit.CancelAfter(left < _timeout ? left : _timeout);
        }

        Wait();
        using var request = new HttpRequestMessage(HttpMethod.Get, $"{_address}/{name}");
        using HttpResponseMessage response = await _http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, limit.Token).ConfigureAwait(false);
        if (response.StatusCode is HttpStatusCode.NotFound or HttpStatusCode.Gone) return -1;
        if (response.StatusCode != HttpStatusCode.OK) throw new RefusedException(response);
        if (response.Content.Headers.ContentLength is long told && told > most) return told; // too long to be the tile, so not read

        using Stream body = await response.Content.ReadAsStreamAsync(limit.Token).ConfigureAwait(false);
        int length = 0;
        while (length < most)
        {
            Wait();
            int n = await body.ReadAsync(buffer.AsMemory(length, most - length), limit.Token).ConfigureAwait(false);
            if (n == 0) break;
            length += n;
        }
        if (length == most)
        {
            Wait();
            if (await body.ReadAsync(new byte[1], limit.Token).ConfigureAwait(false) > 0)
                throw new TileException(TileProblem.WrongLength, $"tile {name[..16]}: {_address} sent more than its {most} bytes");
        }
        Interlocked.Increment(ref _tilesDownloaded);
        Interlocked.Add(ref _bytesDownloaded, length);
        return length;
    }

    /// <summary>The server answered with a status other than success.</summary>
    private sealed class RefusedException(HttpResponseMessage response) : Exception($"it answered {(int)response.StatusCode}")
    {
        public bool MayPass { get; } = (int)response.StatusCode is 408 or 429 or 500 or 502 or 503 or 504;

        public TimeSpan RetryAfter { get; } = response.Headers.RetryAfter switch
        {
            { Delta: TimeSpan delta } => delta,
            { Date: DateTimeOffset date } => date - DateTimeOffset.UtcNow,
            _ => TimeSpan.Zero,
        };
    }
}
