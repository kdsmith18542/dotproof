using System.Net;
using System.Text;
using DotProof.Receipts;
using DotProof.Tools;

namespace DotProof.Kernels.Tests;

/// <summary>
/// Timestamps: an OpenTimestamps proof leads from a receipt file's SHA-256 to a Bitcoin block header the verifier trusts. The
/// fixture was made by OpenTimestamps' own Python library (timestamp-fixture.py), and another test follows real steps to
/// the real header of Bitcoin's block 1. A changed file or proof, another block, a header without a real block's work and
/// a proof that is still waiting must all fail.
/// </summary>
public class TimestampTests
{
    private static byte[] Receipt => File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "gate3-fixture.receipt.json"));
    private static byte[] Stamp => File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "gate3-fixture.receipt.json.ots"));
    private static IReadOnlyDictionary<uint, BitcoinHeader> Blocks =>
        BitcoinHeader.ReadList(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "gate3-fixture.blocks.txt")));

    // Bitcoin's block 1, mined 2009-01-09.
    private const string Block1 = "010000006fe28c0ab6f1b372c1a6a246ae63f74f931e8365e15a089c68d6190000000000982051fd1e4ba744bbbe680e1fee14677ba1a3c3540bf7b1cdb606e857233e0e61bc6649ffff001d01e36299";

    private static OtsProof Proof(Action<OtsNode> build)
    {
        var root = new OtsNode(System.Security.Cryptography.SHA256.HashData(Receipt));
        build(root);
        return new OtsProof(root);
    }

    [Fact]
    public void A_proof_made_by_the_reference_library_verifies()
    {
        TimestampResult t = TimestampVerifier.Verify(Receipt, OtsProof.Parse(Stamp), Blocks, minDifficulty: 0);
        Assert.True(t.Result.Passed);
        Assert.Equal(new DateTimeOffset(2026, 12, 31, 0, 0, 0, TimeSpan.Zero), t.ExistedBy);
        Assert.Equal(1000u, t.Height);

        // The receipt itself is the one Gate 3 has pinned since before there were timestamps.
        var key = ReceiptFile.ReadPublicKey(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "gate3-fixture.public-key.json")));
        Assert.True(Verifier.Verify(ReceiptFile.Read(Encoding.UTF8.GetString(Receipt)), new VerifyOptions([key], Replay: ReplayMode.None)).Passed);
    }

    [Fact]
    public void Writing_a_proof_gives_the_reference_librarys_bytes() => Assert.Equal(Stamp, OtsProof.Parse(Stamp).ToArray());

    [Fact]
    public void Real_steps_lead_to_a_real_bitcoin_header()
    {
        // From the public key that block 1's reward went to, through the block's one transaction, to its Merkle root.
        byte[] publicKey = Convert.FromHexString("0496b538e853519c726a2c91e61ec11600ae1390813a627c66fb8be7947be63c52da7589379515d4e0a604f8141781e62294721166bf621e73a82cbf2342c858ee");
        OtsNode steps = OtsNode.Parse(Convert.FromHexString("f14001000000010000000000000000000000000000000000000000000000000000000000000000ffffffff0704ffff001d0104ffffffff0100f2052a010000004341f005ac000000000808000588960d73d719010101"), publicKey);
        var (node, attestation) = Assert.Single(steps.Attestations());
        var header = new BitcoinHeader(Convert.FromHexString(Block1));
        Assert.Equal(1u, attestation.BitcoinHeight);
        Assert.Equal(header.MerkleRoot, node.Message);
        Assert.Equal("00000000839a8e6886ab5951d76f411475428afc90947ee320161bbf18eb6048", header.HashHex);
        Assert.Equal(new DateTimeOffset(2009, 1, 9, 2, 54, 25, TimeSpan.Zero), header.Time);
        Assert.True(header.HasWork(1));
        Assert.False(header.HasWork(2));
        Assert.False(header.HasWork(TimestampVerifier.DefaultMinDifficulty));
    }

    [Fact]
    public void Every_changed_byte_of_the_receipt_or_the_proof_fails()
    {
        IReadOnlyDictionary<uint, BitcoinHeader> blocks = Blocks;
        byte[] receipt = Receipt, stamp = Stamp;
        OtsProof good = OtsProof.Parse(stamp);
        for (int i = 0; i < receipt.Length; i += 97)
        {
            byte[] changed = [.. receipt];
            changed[i] ^= 1;
            Assert.Equal("timestamp covers this file", TimestampVerifier.Verify(changed, good, blocks, 0).Result.FirstFailure!.Name);
        }
        // The calendar's address is the one part that proves nothing: changing it leaves the proof as good as it was.
        int uri = stamp.AsSpan().IndexOf("https://"u8);
        for (int i = 0; i < stamp.Length; i++)
        {
            byte[] changed = [.. stamp];
            changed[i] ^= 1;
            bool passed;
            try { passed = TimestampVerifier.Verify(receipt, OtsProof.Parse(changed), blocks, 0).Result.Passed; }
            catch (InvalidDataException) { passed = false; }
            Assert.True(!passed || (i >= uri - 10 && i < uri + 45), $"byte {i} doesn't matter");
        }
        for (int length = 0; length < stamp.Length; length++)
            Assert.Throws<InvalidDataException>(() => OtsProof.Parse(stamp[..length]));
        Assert.Throws<InvalidDataException>(() => OtsProof.Parse([.. stamp, 0]));
    }

    [Fact]
    public void The_header_must_be_given_match_and_carry_work()
    {
        OtsProof proof = OtsProof.Parse(Stamp);
        string Failure(IReadOnlyDictionary<uint, BitcoinHeader> blocks, ulong difficulty = 0)
        {
            TimestampResult t = TimestampVerifier.Verify(Receipt, proof, blocks, difficulty);
            Assert.Null(t.ExistedBy);
            Assert.Null(t.Height);
            return t.Result.FirstFailure!.Detail;
        }
        Assert.Contains("block 1000 is needed", Failure(new Dictionary<uint, BitcoinHeader>()));
        Assert.Contains("doesn't lead", Failure(new Dictionary<uint, BitcoinHeader> { [1000] = new(Convert.FromHexString(Block1)) }));
        // By default a header made up at a low difficulty is refused even when everything else fits.
        Assert.Contains("proof of work", Failure(Blocks, TimestampVerifier.DefaultMinDifficulty));

        // Moving the block's time keeps the Merkle root, but the hash changes and the work is gone. The fixture's target is so
        // easy that half of all hashes meet it, so try 16 times; a real block's is met about once in 10^23 tries.
        string line = File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "gate3-fixture.blocks.txt")).Split('\n')[1].Split(' ')[1];
        int refused = 0;
        for (int day = 1; day <= 16; day++)
        {
            byte[] header = Convert.FromHexString(line.Trim());
            BitConverter.TryWriteBytes(header.AsSpan(68), BitConverter.ToUInt32(header, 68) - (uint)(day * 86400));
            if (!new BitcoinHeader(header).HasWork(0)) refused++;
        }
        Assert.InRange(refused, 1, 16);
    }

    [Fact]
    public void Only_a_bitcoin_block_counts()
    {
        OtsProof waiting = Proof(n => n.Then(OtsOp.Sha256).Add(OtsAttestation.Pending("https://alice.btc.calendar.opentimestamps.org")));
        Assert.Contains("not in a Bitcoin block yet", TimestampVerifier.Verify(Receipt, waiting, Blocks, 0).Result.FirstFailure!.Detail);

        // A claim of a kind DotProof doesn't know (here Litecoin's) is kept in the file and proves nothing.
        byte[] file = Proof(n => n.Add(OtsAttestation.Bitcoin(1000))).ToArray();
        byte[] bitcoin = [0x05, 0x88, 0x96, 0x0d, 0x73, 0xd7, 0x19, 0x01], litecoin = [0x06, 0x86, 0x9a, 0x0d, 0x73, 0xd7, 0x1b, 0x45];
        litecoin.CopyTo(file, file.AsSpan().IndexOf(bitcoin));
        OtsProof other = OtsProof.Parse(file);
        Assert.Equal(file, other.ToArray());
        Assert.Contains("no Bitcoin block", TimestampVerifier.Verify(Receipt, other, Blocks, 0).Result.FirstFailure!.Detail);

        // Naming a block without steps that lead to it proves nothing either.
        Assert.False(TimestampVerifier.Verify(Receipt, Proof(n => n.Add(OtsAttestation.Bitcoin(1000))), Blocks, 0).Result.Passed);
    }

    [Fact]
    public void The_earliest_block_that_checks_out_is_the_one_reported()
    {
        // Two blocks whose Merkle root is the receipt's own hash, a day apart, and a third that isn't given.
        byte[] Header(uint time)
        {
            byte[] h = Convert.FromHexString(Block1);
            System.Security.Cryptography.SHA256.HashData(Receipt).CopyTo(h, 36);
            BitConverter.TryWriteBytes(h.AsSpan(68), time);
            BitConverter.TryWriteBytes(h.AsSpan(72), 0x207fffffu);
            for (uint nonce = 0; ; nonce++)
            {
                BitConverter.TryWriteBytes(h.AsSpan(76), nonce);
                if (new BitcoinHeader(h).HasWork(0)) return h;
            }
        }
        var blocks = new Dictionary<uint, BitcoinHeader> { [20] = new(Header(1_800_086_400)), [10] = new(Header(1_800_000_000)) };
        OtsProof proof = Proof(n => { n.Add(OtsAttestation.Bitcoin(20)); n.Add(OtsAttestation.Bitcoin(30)); n.Add(OtsAttestation.Bitcoin(10)); });
        TimestampResult t = TimestampVerifier.Verify(Receipt, OtsProof.Parse(proof.ToArray()), blocks, 0);
        Assert.True(t.Result.Passed);
        Assert.Equal(10u, t.Height);
    }

    [Fact]
    public void Weak_hashes_loops_and_oversized_fields_are_refused()
    {
        byte[] start = Stamp[..65];
        byte[] claim = [0x00, 0x05, 0x88, 0x96, 0x0d, 0x73, 0xd7, 0x19, 0x01, 0x01, 0x0a];
        OtsProof.Parse([.. start, .. claim]);
        foreach (byte op in new byte[] { 0x02, 0x03, 0x67, 0xf2, 0xf3, 0x55 })
            Assert.Throws<InvalidDataException>(() => OtsProof.Parse([.. start, op, .. claim]));
        // The file's own hash must be SHA-256 too.
        byte[] sha1 = [.. start];
        sha1[32] = 0x02;
        Assert.Throws<InvalidDataException>(() => OtsProof.Parse([.. sha1, .. claim]));

        byte[] Hashes(int count) => [.. start, .. Enumerable.Repeat((byte)0x08, count), .. claim];
        OtsProof.Parse(Hashes(255));
        Assert.Throws<InvalidDataException>(() => OtsProof.Parse(Hashes(256)));
        Assert.Throws<InvalidDataException>(() => OtsProof.Parse(Hashes(100_000)));

        Assert.Throws<InvalidDataException>(() => OtsProof.Parse([.. start, 0xf0, 0x00, .. claim])); // appends nothing
        Assert.Throws<InvalidDataException>(() => OtsProof.Parse([.. start, 0xf0, 0x81, 0x20, .. new byte[4097], .. claim])); // appends 4,097 bytes
        Assert.Throws<InvalidDataException>(() => OtsProof.Parse([.. start, 0xf0, 0x80, 0x20, .. new byte[4096], .. claim])); // makes 4,128 bytes
        Assert.Throws<InvalidDataException>(() => OtsProof.Parse([.. start, 0xff, 0x08, .. claim, 0x08, .. claim])); // the same step twice
        Assert.Throws<InvalidDataException>(() => OtsProof.Parse([.. start, 0xf0, .. Enumerable.Repeat((byte)0xff, 12)])); // an endless number
        Assert.Throws<InvalidDataException>(() => OtsProof.Parse(new byte[OtsProof.MaxFileSize + 1]));
        Assert.Throws<InvalidDataException>(() => OtsAttestation.Pending("https://example.org/?a=b"));
        Assert.Throws<InvalidOperationException>(() => Proof(n => n.Then(OtsOp.Sha256)).ToArray());
    }

    [Theory]
    [InlineData("1000")]
    [InlineData("x 00")]
    [InlineData("-1 HEADER")]
    [InlineData("1000 HEADER extra")]
    [InlineData("1000 HEADER00")]
    [InlineData("1000 HEADER\n1000 HEADER")]
    public void Malformed_header_lists_are_refused(string text) =>
        Assert.Throws<InvalidDataException>(() => BitcoinHeader.ReadList(text.Replace("HEADER", Block1)));

    [Theory]
    [InlineData(0x00000000u)] // no mantissa
    [InlineData(0x20ffffffu)] // the sign bit is set
    [InlineData(0xff7fffffu)] // a target over 2^256
    [InlineData(0x027fffffu)] // under one unit
    public void A_target_that_makes_no_sense_is_no_work(uint bits)
    {
        byte[] header = Convert.FromHexString(Block1);
        BitConverter.TryWriteBytes(header.AsSpan(72), bits);
        Assert.False(new BitcoinHeader(header).HasWork(0));
    }

    // Starts a web server on this machine, on the first of a few ports that is free.
    internal static (HttpListener Server, string Url) Listen()
    {
        for (int port = 23117; ; port += 7)
        {
            string url = $"http://localhost:{port}";
            var server = new HttpListener(); // a new one each time: one that fails to start can't be used again
            server.Prefixes.Add(url + "/");
            try { server.Start(); return (server, url); }
            catch (HttpListenerException) when (port < 23400) { }
        }
    }

    [Fact]
    public void A_test_calendar_moves_on_from_a_port_that_is_taken()
    {
        (HttpListener first, string url) = Listen();
        using (first)
        {
            (HttpListener second, string other) = Listen();
            using (second) Assert.NotEqual(url, other);
        }
    }

    [Fact]
    public void Upgrade_sends_each_request_once_and_only_so_many_for_a_file()
    {
        (HttpListener server, string url) = Listen();
        using HttpListener _ = server;
        var asked = new List<string>();
        var serving = new Thread(() =>
        {
            while (true)
            {
                HttpListenerContext c;
                try { c = server.GetContext(); }
                catch (Exception e) when (e is HttpListenerException or ObjectDisposedException or InvalidOperationException) { return; }
                string path = c.Request.Url!.AbsolutePath;
                asked.Add(path);
                c.Response.StatusCode = 404;
                c.Response.Close();
                if (path == "/last/digest") return;
            }
        }) { IsBackground = true };
        serving.Start();

        var log = new List<string>();
        using (var calendars = new Calendars([url]))
        {
            // The same calendar and value twice: the address with and without a slash.
            var twice = new OtsNode(new byte[32]);
            twice.Add(OtsAttestation.Pending(url));
            twice.Add(OtsAttestation.Pending(url + "/"));
            Assert.False(calendars.Upgrade(new OtsProof(twice), log.Add));
            Assert.Single(asked);

            var many = new OtsNode(new byte[32]);
            for (int i = 0; i < 500; i++) many.Then(OtsOp.Append([(byte)i, (byte)(i >> 8)])).Add(OtsAttestation.Pending(url));
            asked.Clear();
            Assert.False(calendars.Upgrade(new OtsProof(many), log.Add));
            Assert.Equal(32, asked.Count);
            Assert.Equal(32, asked.Distinct().Count());
            Assert.Contains(log, l => l.Contains("468 more"));
        }
        using (var last = new Calendars([url + "/last"])) Assert.Throws<IOException>(() => last.Stamp(new byte[32], log.Add));
        Assert.True(serving.Join(TimeSpan.FromSeconds(30)));
        server.Stop();
    }

    [Fact]
    public void Upgrade_asks_the_calendars_the_user_names_first()
    {
        // Nothing is sent here.
        const string own = "https://calendar.example.org", known = "https://alice.btc.calendar.opentimestamps.org";
        var root = new OtsNode(new byte[32]);
        for (int i = 0; i < 40; i++) root.Then(OtsOp.Append([(byte)i])).Add(OtsAttestation.Pending(known));
        root.Then(OtsOp.Append([99])).Add(OtsAttestation.Pending(own));
        root.Then(OtsOp.Append([100])).Add(OtsAttestation.Pending("https://elsewhere.example.org"));
        var proof = new OtsProof(root);

        var log = new List<string>();
        using (var usual = new Calendars([])) Assert.All(usual.Requests(proof, log.Add), r => Assert.Equal(known, r.Calendar));
        Assert.Contains(log, l => l.Contains($"{own}: not asked"));
        using var named = new Calendars([own]);
        log.Clear();
        List<(OtsNode Node, string Calendar)> requests = named.Requests(proof, log.Add);
        Assert.Equal(32, requests.Count);
        Assert.Equal(own, requests[0].Calendar);
        Assert.All(requests.Skip(1), r => Assert.Equal(known, r.Calendar));
        Assert.Equal(2, log.Count);
        Assert.Contains("https://elsewhere.example.org: not asked", log[0]);
        Assert.Contains("9 more", log[1]);
    }

    [Fact]
    public void Stamp_and_upgrade_talk_to_a_calendar()
    {
        // A calendar on this machine that answers as OpenTimestamps' server does: a promise first, the rest once it is in a block.
        (HttpListener server, string url) = Listen();
        using HttpListener _ = server;
        bool inBlock = false;
        byte[]? promised = null;
        var serving = new Thread(() =>
        {
            while (true)
            {
                HttpListenerContext c;
                try { c = server.GetContext(); }
                catch (Exception e) when (e is HttpListenerException or ObjectDisposedException or InvalidOperationException) { return; }
                byte[] answer = [];
                if (c.Request.HttpMethod == "POST" && c.Request.Url!.AbsolutePath == "/digest")
                {
                    var body = new MemoryStream();
                    c.Request.InputStream.CopyTo(body);
                    var node = new OtsNode(body.ToArray());
                    OtsNode promise = node.Then(OtsOp.Prepend([1, 2, 3, 4])).Then(OtsOp.Append([5, 6, 7, 8]));
                    promise.Add(OtsAttestation.Pending(url));
                    promised = promise.Message;
                    answer = Tail(node);
                }
                else if (inBlock && c.Request.Url!.AbsolutePath == "/timestamp/" + Convert.ToHexStringLower(promised!))
                {
                    var node = new OtsNode(promised!);
                    node.Then(OtsOp.Sha256).Add(OtsAttestation.Bitcoin(1234));
                    answer = Tail(node);
                }
                else c.Response.StatusCode = c.Request.Url!.AbsolutePath == "/broken/digest" ? 500 : 404;
                c.Response.OutputStream.Write(answer);
                c.Response.Close();
                if (c.Request.Url!.AbsolutePath == "/last/digest") return;
            }
        }) { IsBackground = true };
        serving.Start();

        var log = new List<string>();
        byte[] hash = System.Security.Cryptography.SHA256.HashData(Receipt);
        using (var calendars = new Calendars([url + "/", url + "/broken"]))
        {
            OtsProof proof = OtsProof.Parse(calendars.Stamp(hash, log.Add).ToArray());
            Assert.Equal(hash, proof.FileSha256);
            Assert.Contains(log, l => l.Contains("accepted"));
            Assert.Contains(log, l => l.Contains("500"));

            Assert.False(calendars.Upgrade(proof, log.Add));
            inBlock = true;
            // Someone else's file can't make this machine call an address of its choosing.
            using (var others = new Calendars([])) Assert.False(others.Upgrade(proof, log.Add));
            Assert.Contains(log, l => l.Contains("not asked"));

            Assert.True(calendars.Upgrade(proof, log.Add), string.Join("\n", log));
            OtsProof read = OtsProof.Parse(proof.ToArray());
            var (node, _) = Assert.Single(read.Root.Attestations(), a => a.Attestation.BitcoinHeight == 1234);
            byte[] header = Convert.FromHexString(Block1);
            node.Message.CopyTo(header, 36);
            BitConverter.TryWriteBytes(header.AsSpan(72), 0x207fffffu);
            while (!new BitcoinHeader(header).HasWork(0)) header[76]++;
            Assert.True(TimestampVerifier.Verify(Receipt, read, new Dictionary<uint, BitcoinHeader> { [1234] = new(header) }, 0).Result.Passed);
        }

        // The commands: stamp, upgrade while the proof is waiting (exit code 1), and upgrade once it is in a block.
        string file = Path.Combine(Directory.CreateTempSubdirectory("dotproof-stamp-").FullName, "file.txt");
        File.WriteAllText(file, "stamped");
        (int Code, string Output) Tool(params string[] args)
        {
            var output = new StringWriter();
            return (Commands.Run([.. args, "--calendars", url], output, output), output.ToString());
        }
        inBlock = false;
        Assert.Equal(0, Tool("stamp", file).Code);
        Assert.Equal(2, Tool("stamp", file).Code); // it already has a proof
        Assert.Equal(1, Tool("upgrade", file + ".ots").Code);
        inBlock = true;
        // A link planted where the new proof might be written first must not lead to another file being overwritten.
        string other = file + ".other", planted = file + ".ots.part";
        File.WriteAllText(other, "precious");
        if (!OperatingSystem.IsWindows()) File.CreateSymbolicLink(planted, other); // links need a privilege there
        (int code, string finished) = Tool("upgrade", file + ".ots");
        Assert.Equal(0, code);
        Assert.Equal("precious", File.ReadAllText(other));
        Assert.Null(new FileInfo(file + ".ots").LinkTarget);
        string[] left = OperatingSystem.IsWindows() ? [] : [planted];
        Assert.Equal(left, Directory.GetFiles(Path.GetDirectoryName(file)!, "*.part"));
        Assert.Contains("Finished: Bitcoin block 1234.", finished);
        Assert.Contains(OtsProof.Parse(File.ReadAllBytes(file + ".ots")).Root.Attestations(), a => a.Attestation.BitcoinHeight == 1234);
        Directory.Delete(Path.GetDirectoryName(file)!, recursive: true);

        // No calendar accepts this one. The server's thread also ends with it: stopping an HttpListener that waits for a request
        // can hang on Windows.
        using (var broken = new Calendars([url + "/last"])) Assert.Throws<IOException>(() => broken.Stamp(hash, log.Add));
        Assert.True(serving.Join(TimeSpan.FromSeconds(30)));
        server.Stop();

        static byte[] Tail(OtsNode node)
        {
            var ms = new MemoryStream();
            node.Write(ms);
            return ms.ToArray();
        }
    }

    [Theory]
    [InlineData("http://example.org")]
    [InlineData("ftp://example.org")]
    [InlineData("https://user@example.org")]
    [InlineData("https://example.org/?a=b")]
    [InlineData("example.org")]
    public void Calendars_are_https_addresses(string url) => Assert.Throws<ArgumentException>(() => new Calendars([url]).Dispose());
}
