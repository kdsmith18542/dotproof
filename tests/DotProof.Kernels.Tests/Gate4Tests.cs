using System.Security.Cryptography;
using System.Text.Json;
using DotProof.Model;
using DotProof.Model.Conformance;
using DotProof.Receipts;
using DotProof.Receipts.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>
/// Gate 4: a budget planner, a tile store and signed manifests. The synthetic model must run from its tiles with the
/// same bits as from memory under every plan, using exactly the memory, multiply-adds and store reads the planner
/// predicts; a signed manifest must pin every tile; and receipts must record and verify from tiles.
/// </summary>
public class Gate4Tests
{
    private static string Fixture(string name) => File.ReadAllText(Path.Combine(AppContext.BaseDirectory, name));

    private static readonly Lazy<(ModelManifest Manifest, MemoryTileStore Store)> Synthetic = new(() => Gate4Check.Build(Gate4Check.Synthetic));

    private static readonly Lazy<(ModelManifest Manifest, MemoryTileStore Store)> Settings = new(() => Gate4Check.Build(Gate4Check.SyntheticSettings));

    private static void AllPass(IEnumerable<Gate4Result> results, int atLeast = 1)
    {
        var list = results.ToList();
        Assert.True(list.Count >= atLeast, $"{list.Count} checks, expected at least {atLeast}");
        Assert.All(list, r => Assert.True(r.Passed, $"{r.Name}: {r.Detail}"));
    }

    [Fact]
    public void Synthetic_tiles_have_the_pinned_manifest_and_hash_back_to_the_model()
    {
        (ModelManifest m, MemoryTileStore store) = Synthetic.Value;
        AllPass(Gate4Check.Tiles(Gate4Check.Synthetic, m, store, Gate4Check.SyntheticManifestSha256, Gate4Check.SyntheticTiles), 7);
        using JsonDocument golden = JsonDocument.Parse(Fixture("gate4-golden.json"));
        Assert.Equal(ManifestFormat.Format, golden.RootElement.GetProperty("format").GetString());
        JsonElement g = golden.RootElement.GetProperty("cases").GetProperty(Gate4Check.Synthetic.Label);
        Assert.Equal(Gate4Check.SyntheticManifestSha256, g.GetProperty("manifest_sha256").GetString());
        Assert.Equal(Gate4Check.SyntheticTiles, g.GetProperty("tiles").GetInt32());
        Assert.Equal(Gate4Check.SyntheticTileBytes, g.GetProperty("tile_bytes").GetInt32());
    }

    [Fact]
    public void Runs_from_tiles_give_the_same_logits_and_match_their_plans_exactly()
    {
        (ModelManifest m, MemoryTileStore store) = Synthetic.Value;
        AllPass(Gate4Check.Plans(Gate4Check.Synthetic, m, store, SyntheticCheck.GreedyLogitsSha256), 1 + 3 * (m.Config.Layers + 1));
    }

    [Fact]
    public void Replays_from_tiles_give_the_run_s_logits_and_match_their_plans_exactly()
    {
        (ModelManifest m, MemoryTileStore store) = Synthetic.Value;
        AllPass(Gate4Check.Replays(Gate4Check.Synthetic, m, store), 4 * (m.Config.Layers + 1));
    }

    [Fact]
    public void The_planner_fits_every_budget_from_its_minimum_and_refuses_the_rest()
    {
        AllPass(Gate4Check.Planner(Gate4Check.Synthetic, Synthetic.Value.Manifest), 10);
    }

    [Fact]
    public void Signed_manifests_verify_and_every_tampering_is_rejected()
    {
        (ModelManifest m, MemoryTileStore store) = Synthetic.Value;
        AllPass(Gate4Check.Manifests(Gate4Check.Synthetic, m, store, ReceiptSigningKey.Generate()), 40);
    }

    [Fact]
    public void Receipts_record_and_verify_from_tiles()
    {
        (ModelManifest m, MemoryTileStore store) = Synthetic.Value;
        var key = ReceiptSigningKey.Generate();
        AllPass(Gate4Check.ReceiptsFromTiles(Gate4Check.Synthetic, m, store, key, 0, 0, Gate3Check.SyntheticGreedyHead), 7);
        AllPass(Gate4Check.ReceiptsFromTiles(Gate4Check.Synthetic, m, store, key, SyntheticCheck.SampledTemperatureQ16, SyntheticCheck.SampledSeed,
            Gate3Check.SyntheticSampledHead), 7);
    }

    [Fact]
    public void A_model_with_other_settings_runs_from_tiles_and_its_manifest_pins_them()
    {
        (ModelManifest m, MemoryTileStore store) = Settings.Value;
        Gate4Subject s = Gate4Check.SyntheticSettings;
        AllPass(Gate4Check.Tiles(s, m, store, Gate4Check.SettingsManifestSha256, Gate4Check.SettingsTiles), 7);
        AllPass(Gate4Check.Plans(s, m, store, SyntheticSettingsCheck.GreedyLogitsSha256), 1 + 3 * (m.Config.Layers + 1));
        AllPass(Gate4Check.Replays(s, m, store), 4 * (m.Config.Layers + 1));
        AllPass(Gate4Check.Manifests(s, m, store, ReceiptSigningKey.Generate()), 40);
        AllPass(Gate4Check.ReceiptsFromTiles(s, m, store, ReceiptSigningKey.Generate(), SyntheticCheck.SampledTemperatureQ16, SyntheticCheck.SampledSeed,
            Gate3Check.SettingsSampledHead), 7);
    }

    [Fact]
    public void A_model_with_16_bit_activations_runs_from_tiles_as_planned()
    {
        Gate4Subject s = Gate4Check.SyntheticSplit;
        (ModelManifest m, MemoryTileStore store) = Gate4Check.Build(s);
        AllPass(Gate4Check.Tiles(s, m, store, Gate4Check.SplitManifestSha256, Gate4Check.SettingsTiles), 7);
        AllPass(Gate4Check.Plans(s, m, store, SyntheticSplitCheck.GreedyLogitsSha256), 1 + 3 * (m.Config.Layers + 1));
        AllPass(Gate4Check.Replays(s, m, store), 4 * (m.Config.Layers + 1));
        AllPass(Gate4Check.Planner(s, m), 10);
        AllPass(Gate4Check.Manifests(s, m, store, ReceiptSigningKey.Generate()), 40);
        AllPass(Gate4Check.ReceiptsFromTiles(s, m, store, ReceiptSigningKey.Generate(), SyntheticCheck.SampledTemperatureQ16, SyntheticCheck.SampledSeed,
            Gate3Check.SplitSampledHead), 7);
    }

    [Fact]
    public void Tiles_cover_every_row_and_scale_exactly_once()
    {
        foreach ((TensorKind kind, int rows, int cols, int tileBytes) in new[]
        {
            (TensorKind.Matrix, 512, 64, 1024), (TensorKind.Matrix, 172, 64, 1024), (TensorKind.Matrix, 7, 3000, 64),
            (TensorKind.Gains, 64, 1, 64), (TensorKind.Gains, 1000, 1, 1024), (TensorKind.Matrix, 3, 5, 1 << 18),
        })
        {
            TileSpan[] spans = TileLayout.Spans(kind, rows, cols, tileBytes);
            Assert.All(spans, s => Assert.True(s.Bytes > 0 && (s.Bytes <= tileBytes || (s.Content == TileContent.Values && s.Count == 1))));
            Assert.Equal(TileLayout.TensorBytes(kind, rows, cols), spans.Sum(s => (long)s.Bytes));
            foreach (TileContent content in spans.Select(s => s.Content).Distinct())
            {
                TileSpan[] part = [.. spans.Where(s => s.Content == content)];
                Assert.Equal(rows, part.Sum(s => s.Count));
                Assert.Equal(0, part[0].Start);
                for (int i = 1; i < part.Length; i++) Assert.Equal(part[i - 1].Start + part[i - 1].Count, part[i].Start);
            }
        }
    }

    [Fact]
    public void A_directory_store_replaces_a_damaged_tile_and_keeps_an_intact_one()
    {
        string dir = Path.Combine(Path.GetTempPath(), "dotproof-gate4-test-" + Convert.ToHexStringLower(RandomNumberGenerator.GetBytes(8)));
        try
        {
            var store = new DirectoryTileStore(dir);
            byte[] payload = [1, 2, 3, 4, 5];
            byte[] id = SHA256.HashData(payload);
            store.Write(id, payload);
            File.WriteAllBytes(store.PathOf(id), [9, 9]);
            store.Write(id, payload);
            Assert.Equal(payload, File.ReadAllBytes(store.PathOf(id)));
            DateTime written = File.GetLastWriteTimeUtc(store.PathOf(id));
            store.Write(id, payload);
            Assert.Equal(written, File.GetLastWriteTimeUtc(store.PathOf(id)));
            var buffer = new byte[8];
            Assert.Equal(5, store.Read(id, buffer));
            Assert.Equal(-1, store.Read(SHA256.HashData(buffer), buffer));
            Assert.Single(Directory.GetFiles(dir));
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void A_tile_cache_evicts_least_recently_used_and_never_caches_oversize_or_missing_tiles()
    {
        var inner = new MemoryTileStore();
        byte[] a = [1, 1, 1, 1], b = [2, 2, 2, 2], c = [3, 3, 3, 3], big = [7, 7, 7, 7, 7, 7, 7, 7, 7];
        byte[] aId = SHA256.HashData(a), bId = SHA256.HashData(b), cId = SHA256.HashData(c), bigId = SHA256.HashData(big);
        foreach ((byte[] id, byte[] payload) in new[] { (aId, a), (bId, b), (cId, c), (bigId, big) }) inner.Write(id, payload);
        var cache = new CachingTileStore(inner, 8); // holds two 4-byte tiles
        var buffer = new byte[16];

        Assert.Equal(4, cache.Read(aId, buffer)); // miss
        Assert.Equal(a, buffer[..4]);
        Assert.Equal(4, cache.Read(bId, buffer)); // miss
        Assert.Equal(4, cache.Read(aId, buffer)); // hit: a is now most recently used
        Assert.Equal(4, cache.Read(cId, buffer)); // miss: evicts b, not a
        Assert.False(cache.IsCached(bId));
        Assert.True(cache.IsCached(aId) && cache.IsCached(cId));
        Assert.Equal(1, cache.Hits);
        Assert.Equal(3, cache.UnderlyingTilesRead);
        Assert.Equal(12, cache.UnderlyingBytesRead);
        Assert.Equal(8, cache.CachedBytes);
        Assert.Equal(2, cache.CachedTiles);

        Assert.Equal(9, cache.Read(bigId, buffer)); // larger than the cache: fetched, never cached
        Assert.False(cache.IsCached(bigId));
        Assert.Equal(4, cache.UnderlyingTilesRead);
        Assert.Equal(-1, cache.Read(SHA256.HashData(new byte[] { 42 }), buffer)); // missing: not cached, not counted
        Assert.Equal(4, cache.UnderlyingTilesRead);

        byte[] d = [5, 5];
        byte[] dId = SHA256.HashData(d);
        cache.Write(dId, d); // write-through, and cached by evicting a (now least recently used)
        Assert.False(cache.IsCached(aId));
        Assert.True(cache.IsCached(dId));
        Assert.Equal(2, inner.Read(dId, buffer));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CachingTileStore(inner, 0));
    }

    [Fact]
    public void A_cached_store_gives_the_same_receipt_and_reads_the_store_once_across_runs()
    {
        (ModelManifest m, MemoryTileStore store) = Synthetic.Value;
        SealedManifest sealedManifest = ReceiptSigningKey.Generate().Seal(m);
        var cache = new CachingTileStore(store, store.TotalBytes);

        ReceiptModel Tiled() => ReceiptModel.FromManifest(sealedManifest, cache, 0);
        ReceiptChain Record(ReceiptModel model) => Recorder.Record(model, Gate4Check.Synthetic.Prompt, Gate4Check.Synthetic.Steps, 0, 0, stopAtBos: false);

        ReceiptModel firstModel = Tiled();
        ReceiptChain first = Record(firstModel);
        Assert.Equal(Gate3Check.SyntheticGreedyHead, Convert.ToHexStringLower(first.HeadHash()));
        Assert.True(cache.Hits > 0, "streamed layers re-read in the first run should hit the cache");
        Assert.True(cache.UnderlyingTilesRead < ((TiledWeights)firstModel.Model).TilesRead,
            "the cache should fetch fewer tiles from the store than the reader was handed");
        long tilesAfterFirst = cache.UnderlyingTilesRead, bytesAfterFirst = cache.UnderlyingBytesRead;

        // A second run through the same cache (the hash pass included) reads nothing from the underlying store.
        ReceiptChain second = Record(Tiled());
        Assert.Equal(first.HeadHash(), second.HeadHash());
        Assert.Equal(tilesAfterFirst, cache.UnderlyingTilesRead);
        Assert.Equal(bytesAfterFirst, cache.UnderlyingBytesRead);
    }

    [Fact]
    public void Tiled_weights_refuse_a_manifest_that_does_not_match_its_config()
    {
        (ModelManifest m, MemoryTileStore store) = Synthetic.Value;
        Assert.Throws<InvalidDataException>(() => new TiledWeights(m with { TileBytes = m.TileBytes * 2 }, store, 0));
        Assert.Throws<InvalidDataException>(() => new TiledWeights(m with { Config = m.Config with { Heads = 3 } }, store, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new TiledWeights(m, store, m.Config.Layers + 1));
        MemoryTileStore missing = store.Clone();
        missing.Remove(m.Tensors[0].Tiles[0]);
        Assert.Equal(TileProblem.Missing, Assert.Throws<TileException>(() => new TiledWeights(m, missing, 0)).Problem);
    }

    [Fact]
    public void Config_problems_are_named()
    {
        ModelConfig good = SyntheticCheck.Model.Config;
        Assert.Null(good.Problem());
        Assert.NotNull((good with { Heads = 0 }).Problem());
        Assert.NotNull((good with { Heads = 5 }).Problem());
        Assert.NotNull((good with { KvHeads = 3 }).Problem());
        Assert.NotNull((good with { SeqLen = -1 }).Problem());
        Assert.NotNull((good with { Dim = 6, Heads = 2, KvHeads = 2 }).Problem()); // odd head size
    }

    [Fact]
    public void The_key_value_cache_holds_only_the_positions_a_run_reaches()
    {
        Assert.Equal(89, Generator.PositionsNeeded(10, 80, 96));
        Assert.Equal(96, Generator.PositionsNeeded(10, 500, 96));
        Assert.Equal(10, Generator.PositionsNeeded(10, 1, 96));
        var small = new Transformer(SyntheticCheck.Model, IsaPath.Scalar, 1, 4);
        var logits = new int[SyntheticCheck.Model.Config.VocabSize];
        for (int p = 0; p < 4; p++) small.Forward([p + 1], p, logits);
        Assert.Throws<ArgumentOutOfRangeException>(() => small.Forward([1], 4, logits));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Transformer(SyntheticCheck.Model, IsaPath.Scalar, 1, SyntheticCheck.Model.Config.SeqLen + 1));
        Assert.True(small.BufferBytes < new Transformer(SyntheticCheck.Model).BufferBytes);
    }

    [Fact]
    public void Manifest_and_receipt_seals_are_not_interchangeable()
    {
        var key = ReceiptSigningKey.Generate();
        ModelManifest m = Synthetic.Value.Manifest;
        SealedManifest good = key.Seal(m);
        byte[] hash = ManifestFormat.Hash(m);
        // The manifest seal's signatures don't verify as a receipt seal over the same digest.
        Assert.False(good.Seal.MlDsa65Valid(hash));
        Assert.False(good.Seal.Ed25519Valid(hash));
        Assert.True(ManifestVerifier.Verify(good, new ManifestVerifyOptions([key.PublicKey])).Passed);
        Assert.False(ManifestVerifier.Verify(good, new ManifestVerifyOptions([])).Passed);
    }

    // The real model, when present.
    [Fact]
    public void Stories260K_manifest_matches_the_golden_file_and_runs_from_tiles()
    {
        string? dir = Environment.GetEnvironmentVariable("DOTPROOF_MODEL_DIR");
        bool required = Environment.GetEnvironmentVariable("DOTPROOF_REQUIRE_MODEL") == "1";
        if (dir is null || !File.Exists(Path.Combine(dir, Gate2.ModelFile)))
        {
            Assert.False(required, "DOTPROOF_REQUIRE_MODEL is set but the model is not in DOTPROOF_MODEL_DIR.");
            Assert.Skip("Set DOTPROOF_MODEL_DIR to a folder with stories260K.bin and tok512.bin (the Gate 2 runner's --fetch downloads them).");
        }
        Gate2.Loaded loaded = Gate2.Load(dir);
        var s = new Gate4Subject("stories260K", loaded.Model, Convert.FromHexString(Gate2.ModelSha256), Convert.FromHexString(Gate2.TokenizerSha256),
            Gate4Check.Stories260KTileBytes, loaded.Tokenizer.Encode("Once upon a time"), 48);
        (ModelManifest m, MemoryTileStore store) = Gate4Check.Build(s);
        using JsonDocument golden = JsonDocument.Parse(Fixture("gate4-golden.json"));
        JsonElement g = golden.RootElement.GetProperty("cases").GetProperty(s.Label);
        Assert.Equal(s.TileBytes, g.GetProperty("tile_bytes").GetInt32());
        AllPass(Gate4Check.Tiles(s, m, store, g.GetProperty("manifest_sha256").GetString(), g.GetProperty("tiles").GetInt32()), 7);
        AllPass(Gate4Check.Plans(s, m, store, null), 3 * (m.Config.Layers + 1));
        AllPass(Gate4Check.Replays(s, m, store), 4 * (m.Config.Layers + 1));
        AllPass(Gate4Check.ReceiptsFromTiles(s, m, store, ReceiptSigningKey.Generate(), FixedPoint.One, 42, null), 6);
    }
}
