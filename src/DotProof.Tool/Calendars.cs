using System.Net;
using System.Net.Http.Headers;
using System.Runtime.Versioning;
using System.Security.Cryptography;
using DotProof.Receipts;

namespace DotProof.Tools;

/// <summary>
/// OpenTimestamps calendar servers: public, free, without accounts. One takes a hash, puts it in a Bitcoin transaction with
/// everyone else's and later gives out the steps from the hash to the block. A calendar sees only the hash of a file's hash and
/// a random number, and isn't trusted: a wrong answer makes a proof that doesn't verify.
/// </summary>
[UnsupportedOSPlatform("browser")]
internal sealed class Calendars : IDisposable
{
    /// <summary>Where new timestamps are sent: the four that python-opentimestamps uses, run by three parties.</summary>
    public static readonly string[] Default =
    [
        "https://a.pool.opentimestamps.org",
        "https://b.pool.opentimestamps.org",
        "https://a.pool.eternitywall.com",
        "https://ots.btc.catallaxy.com",
    ];

    // A timestamp file names the calendars to ask, and may come from anyone. Only the hosts that OpenTimestamps itself accepts are
    // asked, and those the user names.
    private static readonly string[] KnownHosts = [".calendar.opentimestamps.org", ".calendar.eternitywall.com", ".calendar.catallaxy.com"];
    private const int MaxAnswer = 10_000;
    // A timestamp made with the usual calendars waits for four. A file that names thousands would otherwise make this machine send
    // that many requests, each of which can take the full time limit.
    private const int MaxRequests = 32;

    private readonly string[] _named;
    private readonly HttpClient _http = new(new HttpClientHandler { AllowAutoRedirect = false })
    {
        Timeout = TimeSpan.FromSeconds(15),
        MaxResponseContentBufferSize = MaxAnswer,
    };

    /// <param name="named">The calendars the user names; empty for the usual ones.</param>
    public Calendars(string[] named)
    {
        foreach (string url in named)
        {
            // Plain http only to this machine, for someone who runs a calendar of their own.
            if (!Uri.TryCreate(url, UriKind.Absolute, out Uri? u) || !(u.Scheme == Uri.UriSchemeHttps || (u.Scheme == Uri.UriSchemeHttp && u.IsLoopback))
                || u.Query.Length > 0 || u.Fragment.Length > 0 || u.UserInfo.Length > 0)
                throw new ArgumentException($"--calendars value {url} is not an https address.");
        }
        _named = [.. named.Select(Trim)];
        _http.DefaultRequestHeaders.Accept.Add(new MediaTypeWithQualityHeaderValue("application/vnd.opentimestamps.v1"));
        _http.DefaultRequestHeaders.UserAgent.ParseAdd("DotProof");
    }

    /// <summary>
    /// Asks every calendar to timestamp a file's SHA-256. The proof is complete only once <see cref="Upgrade"/> finds it in a block.
    /// Throws <see cref="IOException"/> if none answers.
    /// </summary>
    public OtsProof Stamp(byte[] fileSha256, Action<string> log)
    {
        var root = new OtsNode(fileSha256);
        // The random bytes keep a calendar from recognizing the file's hash if it sees the file later.
        OtsNode commitment = root.Then(OtsOp.Append(RandomNumberGenerator.GetBytes(16))).Then(OtsOp.Sha256);
        string[] calendars = _named.Length > 0 ? _named : Default;
        int answers = 0;
        foreach (string calendar in calendars)
        {
            try
            {
                using var body = new ByteArrayContent(commitment.Message);
                body.Headers.ContentType = new MediaTypeHeaderValue("application/x-www-form-urlencoded"); // what OpenTimestamps' own client sends
                OtsNode answer = OtsNode.Parse(Send(new HttpRequestMessage(HttpMethod.Post, calendar + "/digest") { Content = body })
                    ?? throw new HttpRequestException("it has no /digest"), commitment.Message);
                if (!answer.Attestations().Any()) throw new InvalidDataException("its answer holds no claim");
                commitment.Merge(answer);
                answers++;
                log($"  {calendar}: accepted");
            }
            catch (Exception e) when (IsFailure(e)) { log($"  {calendar}: {Reason(e)}"); }
        }
        if (answers == 0) throw new IOException("No calendar accepted the timestamp.");
        if (answers == 1 && calendars.Length > 1) log("  Only one calendar accepted it. If that one shuts down before the proof is finished, the timestamp is lost.");
        return new OtsProof(root);
    }

    /// <summary>
    /// Asks the calendars a proof is waiting for whether it is in a block, and adds what they answer. Returns whether the
    /// proof now names a Bitcoin block. Sends each request once and at most 32 for a proof.
    /// </summary>
    public bool Upgrade(OtsProof proof, Action<string> log)
    {
        foreach (var (node, calendar) in Requests(proof, log))
        {
            try
            {
                byte[]? answer = Send(new HttpRequestMessage(HttpMethod.Get, $"{calendar}/timestamp/{Convert.ToHexStringLower(node.Message)}"));
                if (answer is null) { log($"  {calendar}: not in a Bitcoin block yet"); continue; }
                node.Merge(OtsNode.Parse(answer, node.Message));
                log($"  {calendar}: answered");
            }
            catch (Exception e) when (IsFailure(e)) { log($"  {calendar}: {Reason(e)}"); }
        }
        return proof.Root.Attestations().Any(a => a.Attestation.BitcoinHeight is not null);
    }

    /// <summary>
    /// The requests <see cref="Upgrade"/> sends for a proof, those to calendars the user names first, so that a file can't use
    /// up the limit with others. Logs what is left out.
    /// </summary>
    internal List<(OtsNode Node, string Calendar)> Requests(OtsProof proof, Action<string> log)
    {
        var requests = new List<(OtsNode Node, string Calendar)>();
        var seen = new HashSet<(string, string)>();
        foreach (var (node, attestation) in proof.Root.Attestations())
        {
            if (attestation.CalendarUri is not string uri) continue;
            string calendar = Trim(uri);
            // A calendar that isn't asked is logged once, whatever it is said to hold.
            bool known = IsKnown(calendar);
            if (!seen.Add((calendar, known ? Convert.ToHexString(node.Message) : ""))) continue;
            if (known) requests.Add((node, calendar));
            else log($"  {calendar}: not asked; add it with --calendars if you trust it with the request");
        }
        if (requests.Count <= MaxRequests) return requests;
        log($"  This timestamp waits for {requests.Count} answers. Only {MaxRequests} are asked for; {requests.Count - MaxRequests} more are skipped.");
        return [.. requests.OrderBy(r => _named.Contains(r.Calendar, StringComparer.Ordinal) ? 0 : 1).Take(MaxRequests)];
    }

    public void Dispose() => _http.Dispose();

    // The answer's bytes, or null for 404, which is how a calendar says that it has nothing (yet).
    private byte[]? Send(HttpRequestMessage request)
    {
        using (request)
        {
            using HttpResponseMessage response = _http.Send(request);
            if (response.StatusCode == HttpStatusCode.NotFound) return null;
            if (response.StatusCode != HttpStatusCode.OK) throw new HttpRequestException($"it answered {(int)response.StatusCode}");
            using var ms = new MemoryStream();
            using Stream body = response.Content.ReadAsStream();
            body.CopyTo(ms);
            return ms.ToArray();
        }
    }

    private bool IsKnown(string calendar) => _named.Contains(calendar, StringComparer.Ordinal)
        || (Uri.TryCreate(calendar, UriKind.Absolute, out Uri? u) && u.Scheme == Uri.UriSchemeHttps && u.IsDefaultPort && u.AbsolutePath == "/"
            && KnownHosts.Any(h => u.Host.EndsWith(h, StringComparison.Ordinal)));

    private static string Trim(string url) => url.TrimEnd('/');

    private static bool IsFailure(Exception e) => e is HttpRequestException or TaskCanceledException or InvalidDataException or IOException;

    private static string Reason(Exception e) => e is TaskCanceledException ? "no answer in time" : e.Message;
}
