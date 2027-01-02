using System.Net;
using System.Runtime.Versioning;
using System.Security.Cryptography;
using DotProof.Model;

namespace DotProof.Tools;

/// <summary>
/// Tiles on a web server, each at the address followed by a slash and the tile's id, which is how any server shows a directory of
/// tiles. Every tile that arrives intact is kept in a directory, and asked for only once: a run that streams its layers reads
/// them again on every pass.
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
    public long TilesDownloaded { get; private set; }
    public long BytesDownloaded { get; private set; }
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
        length = Download(Convert.ToHexStringLower(id), destination.Length);
        if (length < 0) return -1;
        _buffer.AsSpan(0, (int)Math.Min(length, destination.Length)).CopyTo(destination);
        // Anything else is left for the reader to refuse.
        if (!Matches(id, destination, length)) return length;
        try { _disk.Write(id, destination[..(int)length]); }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Windows doesn't replace a file that is being read, such as by another command that has just downloaded the same tile.
            if (!Matches(id, destination, _disk.Read(id, destination))) throw;
        }
        return length;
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
    // again after a failure that may pass.
    private long Download(string name, int most)
    {
        if (_buffer.Length < most) _buffer = new byte[most];
        TimeSpan wait = _firstWait;
        for (int attempt = 1; ; attempt++, wait *= 2)
        {
            string reason;
            bool mayPass = true;
            TimeSpan asked = TimeSpan.Zero;
            try
            {
                // The requests are asynchronous because a synchronous read of a body can't be given a time limit.
                return DownloadOnce(name, most).GetAwaiter().GetResult();
            }
            catch (RefusedException e) { (reason, mayPass, asked) = (e.Message, e.MayPass, e.RetryAfter); }
            catch (OperationCanceledException) { reason = "no answer in time"; }
            catch (HttpRequestException e)
            {
                reason = e.GetBaseException().Message; // the outer ones only point to it
                mayPass = e.HttpRequestError != HttpRequestError.SecureConnectionError;
            }
            catch (IOException e) when (e is not TileException) { reason = e.Message; }

            if (!mayPass || attempt == Attempts)
                throw new IOException($"Can't download tile {name[..16]} from {_address}: {reason.TrimEnd('.')}. The tiles downloaded so far are kept in {Directory}.");
            TimeSpan pause = asked > wait ? asked : wait;
            if (pause > LongestWait) pause = LongestWait;
            _log($"  tile {name[..16]}: {reason.TrimEnd('.')}; trying again in {pause.TotalSeconds:0.#} s");
            Thread.Sleep(pause);
        }
    }

    private async Task<long> DownloadOnce(string name, int most)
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
            int n = await body.ReadAsync(_buffer.AsMemory(length, most - length), limit.Token).ConfigureAwait(false);
            if (n == 0) break;
            length += n;
        }
        if (length == most)
        {
            Wait();
            if (await body.ReadAsync(new byte[1], limit.Token).ConfigureAwait(false) > 0)
                throw new TileException(TileProblem.WrongLength, $"tile {name[..16]}: {_address} sent more than its {most} bytes");
        }
        TilesDownloaded++;
        BytesDownloaded += length;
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
