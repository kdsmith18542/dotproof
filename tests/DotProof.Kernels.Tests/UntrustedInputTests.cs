using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using DotProof.Model;
using DotProof.Model.Conformance;
using DotProof.Receipts;
using DotProof.Receipts.Conformance;
using DotProof.Tools;

namespace DotProof.Kernels.Tests;

/// <summary>
/// Files and answers from someone who means harm: each is refused with the error its reader documents, and a small file
/// can't make a reader use memory or time out of proportion to its size.
/// </summary>
public class UntrustedInputTests
{
    private static readonly ReceiptSigningKey Key = ReceiptSigningKey.Generate(), Other = ReceiptSigningKey.Generate();
    private static readonly ReceiptChain Chain = Gate3Check.SyntheticGreedy(IsaPath.Scalar);
    private static readonly ModelManifest Manifest = ModelManifest.Build(SyntheticCheck.Model, new byte[32], new byte[32], new MemoryTileStore());

    // Every reader, with a good file for it.
    private static readonly Dictionary<string, (string Json, Action<string> Read)> Readers = new()
    {
        ["receipt"] = (ReceiptFile.Write(Key.Seal(Chain)), s => ReceiptFile.Read(s)),
        ["public key"] = (ReceiptFile.WritePublicKey(Key.PublicKey), s => ReceiptFile.ReadPublicKey(s)),
        ["signing key"] = (ReceiptFile.WriteSigningKey(Key), s => ReceiptFile.ReadSigningKey(s, "password")),
        ["encrypted signing key"] = (ReceiptFile.WriteSigningKey(Key, "password", new byte[32], new byte[12], 1), s => ReceiptFile.ReadSigningKey(s, "password")),
        ["rotation"] = (ReceiptFile.WriteRotation(Key.SealRotation(Other)), s => ReceiptFile.ReadRotation(s)),
        ["revocation"] = (ReceiptFile.WriteRevocation(Key.Seal(new KeyRevocation(Key.PublicKey, [Other.PublicKey.KeyId]))), s => ReceiptFile.ReadRevocation(s)),
        ["link"] = (ReceiptFile.WriteReceiptLink(Key.Seal(new ReceiptLink(new byte[32], new byte[32]))), s => ReceiptFile.ReadReceiptLink(s)),
        ["release"] = (ReleaseFile.Write(Key.Seal(new ReleaseStatement("1.0.0", new string('a', 40), [new("A", 9, new byte[32], [new("A.nuspec", 5, new byte[32])])]))), s => ReleaseFile.Read(s)),
        ["vector receipt"] = (VectorReceiptFile.Write(Key.Seal(VectorReceipt.Of(Gate3Check.Synthetic, 9, [new VectorText("a", "b", [1])], [new int[64]]))), s => VectorReceiptFile.Read(s)),
        ["manifest"] = (ManifestFile.Write(Key.Seal(Manifest)), s => ManifestFile.Read(s)),
    };

    public static TheoryData<string> ReaderNames => [.. Readers.Keys];

    private static void Refused(string reader, string json, string why)
    {
        Exception? e = Record.Exception(() => Readers[reader].Read(json));
        Assert.True(e is InvalidDataException, $"{reader}, {why}: {e?.GetType().Name ?? "accepted"} {e?.Message}");
    }

    [Theory]
    [MemberData(nameof(ReaderNames))]
    public void Every_reader_refuses_a_malformed_file_with_InvalidDataException(string reader)
    {
        string good = Readers[reader].Json;
        Readers[reader].Read(good);
        foreach (string json in new[] { "", "{", "null", "[]", "3", "\"text\"", "{}", good[..^2], good.Replace("\"format\"", "\"unknown\"") }) Refused(reader, json, json[..Math.Min(json.Length, 20)]);

        // Each field in turn, at any depth, gets a value of the wrong type or size, or none. Every one of them matters.
        foreach (string path in Paths(JsonNode.Parse(good)!, ""))
        {
            foreach (string value in new[] { "null", "[]", "{}", "\"\"", "\"AAAA\"", "\"\\u00e9\"", "[null]" })
            {
                // A receipt's or manifest's signature of the wrong size is left for the verifier to fail.
                if (reader is "receipt" or "manifest" && path.EndsWith("_signature", StringComparison.Ordinal) && value is "\"\"" or "\"AAAA\"") continue;
                JsonNode root = JsonNode.Parse(good)!;
                Set(root, path, JsonNode.Parse(value));
                Refused(reader, root.ToJsonString(), $"{path} = {value}");
            }
        }
    }

    [Theory]
    [MemberData(nameof(ReaderNames))]
    public void Every_reader_refuses_a_field_that_is_there_twice(string reader)
    {
        string good = Readers[reader].Json;
        foreach (string path in Paths(JsonNode.Parse(good)!, "").Where(p => !char.IsAsciiDigit(p[^1]) || p.Split('/')[^1].Length > 1))
        {
            // The object that holds the field is written with the field's own value in front once more, so only the repetition is wrong.
            JsonNode root = JsonNode.Parse(good)!, at = root;
            string[] parts = path[1..].Split('/');
            foreach (string p in parts[..^1]) at = at is JsonArray a ? a[int.Parse(p)]! : at[p]!;
            string whole = at.ToJsonString();
            const string mark = "\"@@\"";
            string twice = $"{{\"{parts[^1]}\":{at[parts[^1]]?.ToJsonString() ?? "null"},{whole[1..]}";
            string json = parts.Length == 1 ? twice : Marked(root, "/" + string.Join('/', parts[..^1])).Replace(mark, twice);
            Refused(reader, json, $"{path} twice");
        }

        static string Marked(JsonNode root, string path)
        {
            Set(root, path, "@@");
            return root.ToJsonString();
        }
    }

    [Fact]
    public void A_long_name_for_the_format_is_cut_short_in_the_message()
    {
        string json = Readers["receipt"].Json.Replace(ReceiptFormat.Format, new string('x', 100_000));
        Assert.True(Assert.Throws<InvalidDataException>(() => ReceiptFile.Read(json)).Message.Length < 200);
    }

    // The paths of an object's fields, and of the first item of each list.
    private static IEnumerable<string> Paths(JsonNode node, string path)
    {
        IEnumerable<(string, JsonNode?)> children = node switch
        {
            JsonObject o => o.Select(p => (p.Key, p.Value)),
            JsonArray { Count: > 0 } a => [("0", a[0])],
            _ => [],
        };
        foreach ((string name, JsonNode? child) in children)
        {
            yield return $"{path}/{name}";
            if (child is not null) foreach (string p in Paths(child, $"{path}/{name}")) yield return p;
        }
    }

    private static void Set(JsonNode root, string path, JsonNode? value)
    {
        string[] parts = path[1..].Split('/');
        JsonNode at = root;
        foreach (string p in parts[..^1]) at = at is JsonArray a ? a[int.Parse(p)]! : at[p]!;
        if (at is JsonArray list) list[int.Parse(parts[^1])] = value;
        else at[parts[^1]] = value;
    }

    [Theory]
    [InlineData(ReplayMode.None)]
    [InlineData(ReplayMode.Steps)]
    [InlineData(ReplayMode.Full)]
    public void A_sealed_receipt_with_a_negative_prompt_token_fails_a_check(ReplayMode mode)
    {
        ReceiptChain chain = Chain with { Header = Chain.Header with { PromptTokens = [-1, .. Chain.Header.PromptTokens[1..]] } };
        VerifyResult v = Verifier.Verify(Key.Seal(chain), new VerifyOptions([Key.PublicKey], Gate3Check.Synthetic, mode, [0]));
        Assert.Equal("chain structure", v.FirstFailure?.Name);
        Assert.Contains("negative", v.FirstFailure!.Detail);
    }

    [Fact]
    public void Verify_reports_a_broken_receipt_and_goes_on_to_the_next()
    {
        string dir = Directory.CreateTempSubdirectory("dotproof-broken-").FullName;
        try
        {
            string Write(string name, string text) { File.WriteAllText(Path.Combine(dir, name), text); return Path.Combine(dir, name); }
            JsonNode broken = JsonNode.Parse(Readers["receipt"].Json)!;
            broken["steps"]!.AsArray()[0] = null;
            var output = new StringWriter();
            int code = Commands.Run(["verify", "--trust", Write("key.json", Readers["public key"].Json), "--replay", "none",
                Write("broken.json", broken.ToJsonString()), Write("good.json", Readers["receipt"].Json)], output, output);
            Assert.Equal(1, code);
            Assert.Contains("1 of 2 receipt(s) FAILED", output.ToString());
        }
        finally { Directory.Delete(dir, recursive: true); }
    }

    [Theory]
    [InlineData(5, int.MinValue)]       // a vocabulary whose size has no absolute value
    [InlineData(5, int.MaxValue)]       // an embedding larger than one array
    [InlineData(2, (1 << 16) + 1)]      // more layers than any other reader accepts
    [InlineData(2, int.MaxValue)]
    [InlineData(6, 1 << 20)]            // a key/value cache larger than one array
    [InlineData(4, 0)]
    [InlineData(3, 5)]
    public void A_checkpoint_header_follows_the_rules_of_every_config(int field, int value)
    {
        byte[] file = SyntheticModel.ModelFile(SyntheticCheck.Seed);
        BinaryPrimitives.WriteInt32LittleEndian(file.AsSpan(4 * field), value);
        if (field == 6) BinaryPrimitives.WriteInt32LittleEndian(file.AsSpan(8), 1 << 10);
        var e = Assert.Throws<InvalidDataException>(() => Llama2Checkpoint.Parse(file));
        Assert.Contains("header", e.Message);
        Assert.DoesNotContain("Expected", e.Message); // refused for what it says, not for the file's length
    }

    [Fact]
    public void A_run_generates_at_least_one_token()
    {
        var t = new Transformer(SyntheticCheck.Model);
        Assert.Throws<ArgumentOutOfRangeException>(() => Generator.Run(t, SyntheticCheck.Prompt, 0, new Sampler(), []));
        Assert.Throws<ArgumentOutOfRangeException>(() => Generator.Run(t, SyntheticCheck.Prompt, 0, new Sampler(), stopAtBos: false));
        Assert.Single(Generator.Run(t, SyntheticCheck.Prompt, 1, new Sampler(), []).Tokens);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(4)]
    [InlineData(63)]
    [InlineData(int.MaxValue)]
    public void A_plan_refuses_a_tile_size_no_manifest_may_have(int tileBytes)
    {
        ModelManifest bad = Manifest with { TileBytes = tileBytes };
        var run = new RunShape(3, 4);
        Assert.ThrowsAny<ArgumentException>(() => BudgetPlanner.Plan(bad, run, new Budget(1 << 30)));
        Assert.ThrowsAny<ArgumentException>(() => BudgetPlanner.PlanFor(bad, run, 0, 1));

        string file = Path.GetTempFileName();
        try
        {
            File.WriteAllText(file, ManifestFile.Write(Key.Seal(bad)));
            var errors = new StringWriter();
            Assert.Equal(2, Commands.Run(["plan", "--manifest", file, "--prompt-tokens", "3", "--memory", "1g"], new StringWriter(), errors));
            Assert.Contains("tile_bytes", errors.ToString());
        }
        finally { File.Delete(file); }
    }

    [Theory]
    [InlineData(0, 4, 1)]
    [InlineData(-5, 4, 1)]
    [InlineData(3, 0, 1)]
    [InlineData(3, -5, 1)]
    [InlineData(3, 4, 0)]
    public void Both_ways_to_plan_refuse_a_run_that_makes_no_sense(int prompt, int steps, int threads)
    {
        var run = new RunShape(prompt, steps, MaxThreads: threads);
        Assert.Throws<ArgumentOutOfRangeException>(() => BudgetPlanner.Plan(Manifest, run, new Budget(1 << 30)));
        Assert.Throws<ArgumentOutOfRangeException>(() => BudgetPlanner.PlanFor(Manifest, run, 0, 1));
    }

    [Fact]
    public void Neither_way_to_plan_fits_a_prompt_longer_than_the_context()
    {
        var run = new RunShape(Manifest.Config.SeqLen + 1, 4);
        foreach (BudgetPlan plan in new[] { BudgetPlanner.Plan(Manifest, run, new Budget(1 << 30)), BudgetPlanner.PlanFor(Manifest, run, 0, 1) })
        {
            Assert.False(plan.Fits);
            Assert.Contains("the model's context is", plan.Reason);
        }
        Assert.True(BudgetPlanner.PlanFor(Manifest, run with { PromptTokens = Manifest.Config.SeqLen }, 0, 1).Fits);
    }

    [Fact]
    public void A_small_manifest_of_a_huge_model_is_refused_without_laying_it_out()
    {
        // A few KB that claim 2^29 rows in the smallest tiles: over 80 million of them.
        var config = new ModelConfig(2, 1, 1, 1, 1, 1 << 29, 1, true);
        ModelManifest claim = Manifest with
        {
            Config = config, TileBytes = TileLayout.MinTileBytes,
            Tensors = [.. TileLayout.Tensors(config).Select(t => new TensorTiles(t.Name, t.Kind, t.Rows, t.Cols, [new byte[32]]))],
        };
        SealedManifest read = ManifestFile.Read(ManifestFile.Write(Other.Seal(claim)));
        long before = GC.GetAllocatedBytesForCurrentThread();
        Assert.Contains("tiles", read.Manifest.CheckLayout());
        Assert.False(ManifestVerifier.Verify(read, new ManifestVerifyOptions([Key.PublicKey])).Passed);
        Assert.InRange(GC.GetAllocatedBytesForCurrentThread() - before, 0, 16 << 20);
    }

    [Theory]
    [InlineData(TensorKind.Matrix)]
    [InlineData(TensorKind.Gains)]
    public void Counting_tiles_gives_the_layouts_own_numbers(TensorKind kind)
    {
        foreach (int tileBytes in new[] { 64, 65, 100, 1000, 4096 })
            foreach (int rows in new[] { 1, 7, 8, 9, 16, 17, 100, 1001 })
                foreach (int cols in kind == TensorKind.Gains ? [1] : new[] { 1, 3, 63, 64, 65, 5000 })
                {
                    TileSpan[] spans = TileLayout.Spans(kind, rows, cols, tileBytes);
                    Assert.Equal(((long)spans.Length, spans.Max(s => s.Bytes)), TileLayout.Count(kind, rows, cols, tileBytes));
                }
    }

    [Fact]
    public void A_tile_that_arrived_damaged_is_not_kept_in_the_cache()
    {
        var inner = new MemoryTileStore();
        byte[] tile = [1, 2, 3, 4], id = SHA256.HashData(tile);
        inner.Write(id, [9, 9, 9, 9]);
        var cache = new CachingTileStore(inner, 64);
        Assert.Throws<TileException>(() => new TileReader(cache, 4).Read(id, 4, "tile").Length);
        inner.Replace(id, tile); // the store is repaired, or the next read is good
        Assert.Equal(tile, new TileReader(cache, 4).Read(id, 4, "tile").ToArray());
        Assert.True(cache.IsCached(id));

        cache.Write(id, [9, 9, 9, 9]);
        Assert.False(cache.IsCached(id));
    }

    // A proof whose steps start with a long prefix, followed by the given bytes.
    private static byte[] Proof(byte[] steps)
    {
        byte[] start = new OtsProof(Claimed()).ToArray();
        return [.. start[..^12], .. steps]; // the claim is a tag, 8 bytes that name its kind, a length and 2 bytes of height
    }

    private static readonly byte[] Claim = [0, 0x05, 0x88, 0x96, 0x0d, 0x73, 0xd7, 0x19, 0x01, 2, 0x80, 1];

    private static OtsNode Claimed()
    {
        var root = new OtsNode(new byte[32]);
        root.Add(OtsAttestation.Bitcoin(128));
        return root;
    }

    [Fact]
    public void A_timestamp_cannot_expand_far_beyond_its_size()
    {
        // One step makes the value nearly as long as allowed; then each 3-byte step makes another copy of it.
        var steps = new List<byte> { 0xf0, 0x80, 0x1e };
        steps.AddRange(new byte[0xf00]);
        for (int branch = 0; steps.Count < OtsProof.MaxFileSize - 2000; branch++)
        {
            steps.AddRange([0xff, 0xf0, 2, (byte)branch, (byte)(branch >> 8)]);
            for (int i = 0; i < 200; i++) steps.AddRange([0xf0, 1, 0]);
            steps.AddRange(Claim);
        }
        steps.AddRange(Claim);
        byte[] file = Proof([.. steps]);
        Assert.True(file.Length <= OtsProof.MaxFileSize);
        long before = GC.GetAllocatedBytesForCurrentThread();
        Assert.Throws<InvalidDataException>(() => OtsProof.Parse(file));
        Assert.InRange(GC.GetAllocatedBytesForCurrentThread() - before, 0, 512L << 20);
    }

    [Fact]
    public void A_timestamp_with_many_forks_is_read_in_a_moment()
    {
        var steps = new List<byte>();
        for (int branch = 0; steps.Count < OtsProof.MaxFileSize - 200; branch++)
        {
            steps.AddRange([0xff, 0xf0, 3, (byte)branch, (byte)(branch >> 8), (byte)(branch >> 16)]);
            steps.AddRange(Claim);
        }
        steps.AddRange(Claim);
        var watch = System.Diagnostics.Stopwatch.StartNew();
        OtsProof proof = OtsProof.Parse(Proof([.. steps]));
        Assert.True(proof.Root.Attestations().Count() > 50_000);
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(5), $"{watch.Elapsed}");
    }

    [Fact]
    public void A_calendars_answer_must_fit_where_it_is_added()
    {
        var root = new OtsNode(new byte[32]);
        OtsNode at = root.Then(OtsOp.Append([1])).Then(OtsOp.Sha256);
        byte[] Answer(int steps) => [.. Enumerable.Repeat((byte)0x08, steps), .. Claim];
        at.Merge(OtsNode.Parse(Answer(253), at.Message)); // the last value is the 256th
        Assert.Single(OtsProof.Parse(new OtsProof(root).ToArray()).Root.Attestations());
        Assert.Throws<InvalidDataException>(() => at.Merge(OtsNode.Parse(Answer(254), at.Message)));
        Assert.Single(root.Attestations()); // nothing was added
    }

    [Fact]
    public void Text_that_a_small_vocabulary_cannot_spell_is_refused()
    {
        var ms = new MemoryStream();
        using var w = new BinaryWriter(ms);
        w.Write(1);
        foreach (string piece in new[] { "?", "<s>", "</s>", " ", "a" }) { w.Write(0f); w.Write(piece.Length); w.Write(Encoding.ASCII.GetBytes(piece)); }
        Tokenizer t = Tokenizer.Parse(ms.ToArray(), 5);
        Assert.Equal([1, 3, 4], t.Encode("a"));
        Assert.Throws<InvalidDataException>(() => t.Encode("b"));
    }
}
