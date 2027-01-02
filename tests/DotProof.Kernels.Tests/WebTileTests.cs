using System.Collections.Concurrent;
using System.Net;
using System.Security.Cryptography;
using System.Text.RegularExpressions;
using DotProof.Model;
using DotProof.Receipts;
using DotProof.Tools;

namespace DotProof.Kernels.Tests;

/// <summary>Tiles from a web server: that a run from them is the same, and what a slow, failing or dishonest server can do.</summary>
public sealed class WebTileTests(ToolTests.Workspace workspace) : IClassFixture<ToolTests.Workspace>, IDisposable
{
    private const string Trust = "--trust @keys/public-key.json";

    private static readonly byte[] Tile = [.. Enumerable.Range(0, 1000).Select(i => (byte)(i * 7))];
    private static readonly byte[] Id = SHA256.HashData(Tile);
    private static readonly string Name = Convert.ToHexStringLower(Id);

    private readonly string _keep = Path.Combine(workspace.Root, "keep-" + Guid.NewGuid().ToString("N"));
    private readonly List<string> _log = [];

    public void Dispose()
    {
        if (Directory.Exists(_keep)) Directory.Delete(_keep, recursive: true);
    }

    /// <summary>A web server on this machine that answers each request on its own thread.</summary>
    private sealed class Server : IDisposable
    {
        private readonly HttpListener _listener;
        private readonly Thread _serving;

        public string Url { get; }
        public ConcurrentQueue<string> Asked { get; } = [];

        public Server(Action<HttpListenerContext> answer)
        {
            (_listener, Url) = TimestampTests.Listen();
            _serving = new Thread(() =>
            {
                while (true)
                {
                    HttpListenerContext c = _listener.GetContext();
                    string path = c.Request.Url!.AbsolutePath;
                    if (path == "/stop") { c.Response.Close(); return; }
                    Asked.Enqueue(path);
                    new Thread(() =>
                    {
                        // The client hangs up on purpose in some tests.
                        try { answer(c); c.Response.Close(); }
                        catch (Exception e) when (e is HttpListenerException or IOException or ObjectDisposedException or InvalidOperationException) { }
                    }) { IsBackground = true }.Start();
                }
            }) { IsBackground = true };
            _serving.Start();
        }

        /// <summary>A server that shows a directory at /tiles/.</summary>
        public static Server Of(string directory) => new(c =>
        {
            string file = Path.Combine(directory, Path.GetFileName(c.Request.Url!.AbsolutePath));
            if (File.Exists(file)) Send(c, File.ReadAllBytes(file));
            else c.Response.StatusCode = 404;
        });

        public void Dispose()
        {
            // Stopping an HttpListener that waits for a request can hang on Windows, so the last request ends the thread.
            using (var http = new HttpClient()) http.GetAsync(Url + "/stop").GetAwaiter().GetResult().Dispose();
            Assert.True(_serving.Join(TimeSpan.FromSeconds(30)));
            _listener.Close();
        }
    }

    private static void Send(HttpListenerContext c, byte[] content)
    {
        c.Response.ContentLength64 = content.Length;
        c.Response.OutputStream.Write(content);
    }

    private string Copy(string name)
    {
        string copy = Directory.CreateDirectory(workspace.In(name)).FullName;
        foreach (string tile in Directory.GetFiles(workspace.In("tiles"))) File.Copy(tile, Path.Combine(copy, Path.GetFileName(tile)));
        return copy;
    }

    private (long Length, byte[] Tile) Read(Server server, double timeout = 30, int room = 1000)
    {
        using var store = new WebTileStore(server.Url, _keep, _log.Add, TimeSpan.FromSeconds(timeout), TimeSpan.FromMilliseconds(1));
        byte[] tile = new byte[room];
        return (store.Read(Id, tile), tile);
    }

    private void Kept(bool kept) => Assert.Equal(kept ? [Name] : [], Directory.Exists(_keep) ? Directory.GetFiles(_keep).Select(Path.GetFileName) : []);

    [Fact]
    public void A_run_from_an_address_is_the_same_and_downloads_each_tile_once()
    {
        using Server server = Server.Of(workspace.In("tiles"));
        int tiles = Directory.GetFiles(workspace.In("tiles")).Length;
        // Little enough memory that layers are streamed, and so read on every pass.
        string from = $"--manifest @manifest.json --tiles {server.Url}/tiles/ --download-dir {_keep}";
        string recorded = workspace.Ok($"record --key @keys/signing-key.json {from} --memory 120k --tokens 1,5,77 --steps 12 --out @web.receipt.json");
        Assert.Matches(@"Fits: [01] of \d+ layers", recorded);
        Assert.Contains($"Tiles from {server.Url}/tiles/, kept in {_keep}", recorded);
        Assert.Contains($"Downloaded {tiles} tiles", recorded);
        Assert.Equal(tiles, server.Asked.Count);
        Assert.Equal(tiles, server.Asked.Distinct().Count());
        Assert.All(server.Asked, path => Assert.Matches("^/tiles/[0-9a-f]{64}$", path));
        string Head(string file) => Convert.ToHexString(ReceiptFile.Read(File.ReadAllText(workspace.In(file))).Chain.HeadHash());
        Assert.Equal(Head("file.receipt.json"), Head("web.receipt.json"));

        // From here on everything is on disk.
        Assert.Contains("Downloaded 0 tiles (0 bytes)", workspace.Ok($"verify {Trust} {from} --memory 120k @web.receipt.json @file.receipt.json"));
        Assert.Contains("Downloaded 0 tiles (0 bytes)", workspace.Ok($"verify-manifest {Trust} --tiles {server.Url}/tiles --download-dir {_keep} --tile-cache 1m @manifest.json"));
        Assert.Equal(tiles, server.Asked.Count);

        // A copy that went bad or was cut short is replaced.
        string[] kept = Directory.GetFiles(_keep);
        byte[] good = File.ReadAllBytes(kept[0]);
        File.WriteAllBytes(kept[0], [(byte)(good[0] ^ 1), .. good[1..]]);
        File.WriteAllBytes(kept[1], []);
        Assert.Contains("Downloaded 2 tiles", workspace.Ok($"verify {Trust} {from} @web.receipt.json"));
        Assert.Equal(good, File.ReadAllBytes(kept[0]));
    }

    [Fact]
    public void A_server_without_the_right_tile_fails_the_check()
    {
        string served = Copy("served");
        string victim = Directory.GetFiles(served)[0], name = Path.GetFileName(victim);
        byte[] bytes = File.ReadAllBytes(victim);
        using Server server = Server.Of(served);
        void Fails(string message)
        {
            foreach (string line in new[] { $"verify-manifest {Trust}", $"verify {Trust} --manifest @manifest.json" })
            {
                string file = line.StartsWith("verify-", StringComparison.Ordinal) ? "@manifest.json" : "@file.receipt.json";
                (int code, string output, string error) = workspace.Run($"{line} --tiles {server.Url} --download-dir {_keep} {file}");
                Assert.True(code == 1, output + error);
                Assert.Contains(message, output);
                Assert.False(File.Exists(Path.Combine(_keep, name)));
            }
        }
        File.WriteAllBytes(victim, [(byte)(bytes[0] ^ 1), .. bytes[1..]]);
        Fails("doesn't match its SHA-256");
        File.WriteAllBytes(victim, bytes[1..]);
        Fails($"is {bytes.Length - 1} bytes; it must be {bytes.Length}");
        File.WriteAllBytes(victim, new byte[1 << 20]);
        Fails($"is {1 << 20} bytes; it must be {bytes.Length}");
        File.Delete(victim);
        Fails("is not in the store");
    }

    [Fact]
    public void A_server_that_refuses_is_not_a_failed_check()
    {
        using var server = new Server(c => c.Response.StatusCode = 403);
        (int code, string output, string error) = workspace.Run($"verify {Trust} --manifest @manifest.json --tiles {server.Url} --download-dir {_keep} @file.receipt.json");
        Assert.Equal(2, code);
        Assert.Contains("it answered 403", error);
        Assert.DoesNotContain("FAIL", output);
        Assert.Single(server.Asked); // asking again wouldn't help
    }

    [Theory]
    [InlineData(3, true)]
    [InlineData(4, false)]
    public void A_failure_that_may_pass_is_tried_again_three_times(int failures, bool arrives)
    {
        int left = failures;
        using var server = new Server(c =>
        {
            switch (left--)
            {
                case > 2: c.Response.StatusCode = 503; break;
                case 2: c.Response.StatusCode = 429; break;
                case 1: // hangs up halfway
                    c.Response.ContentLength64 = Tile.Length;
                    c.Response.OutputStream.Write(Tile, 0, 500);
                    c.Response.OutputStream.Flush();
                    c.Response.Abort();
                    break;
                default: Send(c, Tile); break;
            }
        });
        if (arrives) Assert.Equal(Tile, Read(server).Tile);
        else Assert.Contains("Can't download tile", Assert.Throws<IOException>(() => Read(server)).Message); // not a TileException
        Kept(arrives);
        Assert.Equal(4, server.Asked.Count);
        Assert.Equal(3, _log.Count);
    }

    [Fact]
    public void A_server_says_how_long_to_wait()
    {
        bool busy = true;
        using var server = new Server(c =>
        {
            if (busy) { busy = false; c.Response.StatusCode = 503; c.Response.Headers["Retry-After"] = "1"; }
            else Send(c, Tile);
        });
        Assert.Equal(Tile, Read(server).Tile);
        Assert.EndsWith("trying again in 1 s", Assert.Single(_log));
    }

    [Theory]
    [InlineData(false)] // never answers
    [InlineData(true)] // sends a byte now and then, each within the time limit
    public void A_slow_server_runs_out_of_time(bool drips)
    {
        using var stop = new ManualResetEventSlim();
        using (var server = new Server(c =>
        {
            if (!drips) { stop.Wait(TimeSpan.FromSeconds(30)); return; }
            c.Response.SendChunked = true;
            for (int i = 0; i < Tile.Length && !stop.Wait(50); i++)
            {
                c.Response.OutputStream.WriteByte(Tile[i]);
                c.Response.OutputStream.Flush();
            }
        }))
        {
            Assert.Contains("no answer in time", Assert.ThrowsAny<IOException>(() => Read(server, timeout: 0.3)).Message);
            // A line for each attempt that is tried again. A busy server may not see an attempt before it is given up, so its count can be lower.
            Assert.Equal(3, _log.Count);
            stop.Set();
        }
        Kept(false);
    }

    [Fact]
    public void A_server_can_not_send_without_end()
    {
        using var server = new Server(c =>
        {
            c.Response.SendChunked = true; // so it doesn't say how much is coming
            for (int i = 0; i < 100_000; i++) c.Response.OutputStream.Write(Tile);
        });
        Assert.Equal(TileProblem.WrongLength, Assert.Throws<TileException>(() => Read(server)).Problem);
        Kept(false);
    }

    [Fact]
    public void A_tile_may_be_somewhere_else()
    {
        using var server = new Server(c =>
        {
            if (c.Request.Url!.AbsolutePath == "/" + Name) c.Response.Redirect("/elsewhere");
            else Send(c, Tile);
        });
        // More room than the tile needs is fine.
        (long length, byte[] tile) = Read(server, room: 1500);
        Assert.Equal(Tile.Length, length);
        Assert.Equal(Tile, tile[..Tile.Length]);
        Kept(true);
    }

    // Small tiles of the same size, each different.
    private static readonly byte[][] Many = [.. Enumerable.Range(0, 40).Select(i => Enumerable.Range(0, 1000).Select(j => (byte)(i + j * 7)).ToArray())];

    private static byte[]? Find(HttpListenerContext c) => Many.FirstOrDefault(t => c.Request.Url!.AbsolutePath == "/" + Convert.ToHexStringLower(SHA256.HashData(t)));

    private WebTileStore Fetch(Server server, long memory = long.MaxValue)
    {
        var store = new WebTileStore(server.Url, _keep, _log.Add, TimeSpan.FromSeconds(30), TimeSpan.FromMilliseconds(1));
        // Each is listed twice, as the tiles of an embedding that is also the classifier are.
        try { store.Fetch(Many.Concat(Many).Select(t => (SHA256.HashData(t), t.Length)), memory); }
        catch { store.Dispose(); throw; }
        return store;
    }

    private int KeptCount() => Directory.Exists(_keep) ? Directory.GetFiles(_keep).Length : 0;

    [Theory]
    [InlineData(long.MaxValue, 8, false)]
    [InlineData(long.MaxValue, 8, true)] // a failure before there are others doesn't make it slower
    [InlineData(3999, 3, false)] // no room for a fourth
    [InlineData(10, 1, false)]
    public void Tiles_are_downloaded_together_within_the_memory(long memory, int most, bool failsAtFirst)
    {
        var gate = new object();
        int waiting = 0, answered = 0, peak = 0;
        bool stuck = false;
        int failures = failsAtFirst ? 1 : 0, left = failures;
        using var server = new Server(c =>
        {
            lock (gate)
            {
                if (left > 0) { left--; c.Response.StatusCode = 503; return; }
                peak = Math.Max(peak, ++waiting);
                Monitor.PulseAll(gate);
                // Answers one request at a time, and only once as many wait as the client should have on their way by then.
                while (waiting < Math.Min(Math.Min(most, answered + 1), Many.Length - answered))
                    if (!Monitor.Wait(gate, TimeSpan.FromSeconds(30))) { stuck = true; break; }
                waiting--;
                answered++;
            }
            Send(c, Find(c)!);
        });
        using WebTileStore store = Fetch(server, memory);
        Assert.False(stuck);
        Assert.Equal(most, peak);
        Assert.Equal(Many.Length + failures, server.Asked.Count);
        Assert.Equal(Many.Length, KeptCount());
        Assert.Equal((Many.Length, 1000L * Many.Length), (store.TilesDownloaded, store.BytesDownloaded));
        Assert.Equal(failures, _log.Count);
    }

    [Fact]
    public void A_download_that_fails_among_others_is_tried_again()
    {
        int asked = 0;
        using var server = new Server(c =>
        {
            if (Interlocked.Increment(ref asked) is 12 or 25) c.Response.StatusCode = 503;
            else Send(c, Find(c)!);
        });
        using WebTileStore store = Fetch(server);
        Assert.Equal(Many.Length, KeptCount());
        Assert.Equal(Many.Length + 2, server.Asked.Count);
        // A line for the tile that is tried again on its own. On a busy machine both can fail before the others are done, and then only the first is.
        Assert.InRange(_log.Count, 1, 2);
    }

    [Fact]
    public void An_interrupted_download_goes_on_with_the_missing_tiles()
    {
        int asked = 0;
        using (var server = new Server(c =>
        {
            if (Interlocked.Increment(ref asked) > 20) c.Response.StatusCode = 403;
            else Send(c, Find(c)!);
        }))
            Assert.Contains("it answered 403", Assert.Throws<IOException>(() => Fetch(server)).Message);
        Assert.Equal(20, KeptCount()); // those on their way at the failure are kept too

        using var better = new Server(c => Send(c, Find(c)!));
        using WebTileStore store = Fetch(better);
        Assert.Equal(20, better.Asked.Count);
        Assert.Equal(Many.Length, KeptCount());
    }

    [Theory]
    [InlineData(-1)] // not there
    [InlineData(1000)] // other content
    [InlineData(5000)] // too long
    public void A_wrong_tile_among_others_is_left_to_the_reader(int length)
    {
        string bad = "/" + Convert.ToHexStringLower(SHA256.HashData(Many[15]));
        using var server = new Server(c =>
        {
            if (c.Request.Url!.AbsolutePath != bad) Send(c, Find(c)!);
            else if (length < 0) c.Response.StatusCode = 404;
            else Send(c, new byte[length]);
        });
        using WebTileStore store = Fetch(server);
        Assert.InRange(KeptCount(), 15, Many.Length - 1); // every tile before it, and those that arrived before it was known to be wrong
        Assert.False(File.Exists(Path.Combine(_keep, bad[1..])));
        Assert.Equal(length, store.Read(SHA256.HashData(Many[15]), new byte[1000]));
        Assert.Empty(_log);
    }

    [Theory]
    [InlineData("https://example.org/tiles", true)]
    [InlineData("http://localhost:8000/tiles", true)]
    [InlineData("http://127.0.0.1/", true)]
    [InlineData("http://example.org/tiles", false)]
    [InlineData("http://localhost.example.org/", false)]
    [InlineData("https://user:password@example.org/", false)]
    [InlineData("https://example.org/?key=1", false)]
    [InlineData("ftp://example.org/", false)]
    [InlineData("tiles", false)]
    public void Only_https_addresses_count(string address, bool counts) => Assert.Equal(counts, WebTileStore.IsAddress(address));

    [Fact]
    public void Downloads_go_to_the_users_cache() =>
        Assert.Matches(new Regex(@"^.+[/\\]dotproof[/\\]tiles$"), WebTileStore.DefaultDirectory());
}
