using System.Security.Cryptography;
using DotProof.Kernels;
using DotProof.Model;
using DotProof.Model.Conformance;

namespace DotProof.Receipts.Conformance;

/// <summary>One Gate 4 check and whether it passed.</summary>
public sealed record Gate4Result(string Name, bool Passed, string Detail);

/// <summary>
/// A model for the Gate 4 checks: its integer weights and file hashes, the tile size to split it into, and a run
/// (prompt and number of tokens) to plan and replay.
/// </summary>
public sealed record Gate4Subject(string Label, QuantizedModel Model, byte[] ModelSha256, byte[] TokenizerSha256, int TileBytes, int[] Prompt, int Steps)
{
    /// <summary>The model's stop tokens, which its manifest lists.</summary>
    public IReadOnlyList<int> StopTokens { get; init; } = Model.Config.Settings == ModelSettings.Llama2C ? DotProof.Model.StopTokens.Llama2C : [];

    public RunShape Run => new(Prompt.Length, Steps);
}

/// <summary>
/// The Gate 4 checks, shared by the test project and the Gate 4 runner (which also runs on WebAssembly): a model
/// split into content-addressed tiles runs from them with the same bits as from memory, whatever the budget; the
/// budget planner predicts a run's memory, multiply-adds and store reads exactly; a signed manifest pins every tile,
/// and every kind of tampering with the manifest or the store is caught; and receipts record and verify from tiles.
/// </summary>
public static class Gate4Check
{
    /// <summary>Tile size for the synthetic model: small, so every tensor is split into several tiles.</summary>
    public const int SyntheticTileBytes = 1024;

    /// <summary>Tile size for stories260K in the Gate 4 checks.</summary>
    public const int Stories260KTileBytes = 4096;

    /// <summary>The synthetic model's manifest hash at <see cref="SyntheticTileBytes"/>, the same on every machine.</summary>
    public const string SyntheticManifestSha256 = "277e9f5cb2757236f254990b09ccade303e88dd3c18bb8059effce52d029cd2a";

    /// <summary>Tiles listed in the synthetic model's manifest (the shared classifier lists the embedding's tiles again).</summary>
    public const int SyntheticTiles = 247;

    public static Gate4Subject Synthetic { get; } = new("synthetic", SyntheticCheck.Model, Gate3Check.Synthetic.ModelSha256,
        Gate3Check.Synthetic.TokenizerSha256, SyntheticTileBytes, SyntheticCheck.Prompt, SyntheticCheck.Steps);

    /// <summary>The manifest hash of the second synthetic model (<see cref="SyntheticSettingsCheck"/>), in manifest format 2.</summary>
    public const string SettingsManifestSha256 = "f182c26bedc1a52d4643d1f2c040d4449a4aff304711296517bec1a1559abb5d";

    /// <summary>Tiles listed in that manifest.</summary>
    public const int SettingsTiles = 247;

    /// <summary>The second synthetic model, whose settings aren't llama2.c's.</summary>
    public static Gate4Subject SyntheticSettings { get; } = new("synthetic settings", SyntheticSettingsCheck.Model, Gate3Check.SyntheticSettings.ModelSha256,
        Gate3Check.SyntheticSettings.TokenizerSha256, SyntheticTileBytes, SyntheticCheck.Prompt, SyntheticSettingsCheck.Steps) { StopTokens = SyntheticSettingsCheck.StopTokens };

    /// <summary>The manifest hash of the second synthetic model with 16-bit activations (<see cref="SyntheticSplitCheck"/>). Its tiles are the same.</summary>
    public const string SplitManifestSha256 = "b981f18a3ca6c061578e5e4fbb1cc60f4900be0f158622d192803a0661633cc6";

    /// <summary>The second synthetic model with 16-bit activations.</summary>
    public static Gate4Subject SyntheticSplit { get; } = SyntheticSettings with { Label = "synthetic split", Model = SyntheticSplitCheck.Model };

    private static int IndexOf(ModelManifest m, string tensor) => Enumerable.Range(0, m.Tensors.Count).First(i => m.Tensors[i].Name == tensor);

    /// <summary>Splits the subject's model into tiles in a new in-memory store and returns its manifest.</summary>
    public static (ModelManifest Manifest, MemoryTileStore Store) Build(Gate4Subject s)
    {
        var store = new MemoryTileStore();
        return (ModelManifest.Build(s.Model, s.ModelSha256, s.TokenizerSha256, store, s.TileBytes, s.StopTokens), store);
    }

    /// <summary>
    /// The manifest is well formed and (if given) has the pinned hash; the tiles hash back to the integer model, from
    /// memory and from a directory store; and building twice gives the same manifest.
    /// </summary>
    public static IEnumerable<Gate4Result> Tiles(Gate4Subject s, ModelManifest m, MemoryTileStore store, string? expectedManifestSha256, int? expectedTiles = null)
    {
        string label = s.Label;
        string? layout = m.CheckLayout();
        int tiles = m.Tensors.Sum(t => t.Tiles.Count);
        yield return new($"{label}: manifest layout", layout is null, layout ?? $"{m.Tensors.Count} tensors, {tiles} tiles ({store.Count} distinct) of up to {m.TileBytes} bytes");
        if (expectedTiles is int n)
            yield return new($"{label}: tile count", tiles == n, tiles == n ? $"{tiles}, as pinned" : $"{tiles}, pinned {n}");
        string hash = ManifestFormat.HashHex(m);
        if (!string.IsNullOrEmpty(expectedManifestSha256))
            yield return new($"{label}: manifest hash", hash == expectedManifestSha256, hash == expectedManifestSha256 ? "same as pinned" : $"{hash}, pinned {expectedManifestSha256}");

        string expected = s.Model.Sha256();
        bool quantized = Convert.ToHexStringLower(m.QuantizedSha256) == expected;
        yield return new($"{label}: manifest names the integer model", quantized, quantized ? expected[..16] : "quantized_sha256 differs from the model's");
        string fromTiles = m.HashTiles(m.Reader(store));
        yield return new($"{label}: tiles hash to the integer model (memory store)", fromTiles == expected, fromTiles == expected ? "same" : $"{fromTiles[..16]}, expected {expected[..16]}");

        string again = ManifestFormat.HashHex(Build(s).Manifest);
        yield return new($"{label}: building again gives the same manifest", again == hash, again == hash ? "same" : "DIFFERENT");

        string dir = Path.Combine(Path.GetTempPath(), "dotproof-gate4-" + Convert.ToHexStringLower(RandomNumberGenerator.GetBytes(8)));
        string fromDirectory;
        try
        {
            var directory = new DirectoryTileStore(dir);
            ModelManifest onDisk = ModelManifest.Build(s.Model, s.ModelSha256, s.TokenizerSha256, directory, s.TileBytes, s.StopTokens);
            fromDirectory = ManifestFormat.HashHex(onDisk) == hash ? onDisk.HashTiles(onDisk.Reader(directory)) : "manifest differs";
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
        yield return new($"{label}: tiles hash to the integer model (directory store)", fromDirectory == expected, fromDirectory == expected ? "same" : fromDirectory);
    }

    /// <summary>
    /// Runs the subject from tiles with every number of resident layers and several prompt batch sizes, across the
    /// CPU paths this machine supports, and checks each run against the run from memory and against its plan: the
    /// same logits, and exactly the memory, multiply-adds and store reads the planner predicted.
    /// <paramref name="expectedLogitsSha256"/> is the pinned logits hash of the greedy run, or null to skip that check.
    /// </summary>
    public static IEnumerable<Gate4Result> Plans(Gate4Subject s, ModelManifest m, ITileStore store, string? expectedLogitsSha256)
    {
        string label = s.Label;
        ModelConfig c = m.Config;
        RunShape run = s.Run;
        int positions = Generator.PositionsNeeded(s.Prompt.Length, s.Steps, c.SeqLen);
        string reference = Generator.Run(new Transformer(s.Model, IsaPath.Scalar, 1, positions), s.Prompt, s.Steps, new Sampler(), stopAtBos: false).LogitsSha256;
        if (!string.IsNullOrEmpty(expectedLogitsSha256))
            yield return new($"{label}: logits from memory", reference == expectedLogitsSha256, reference == expectedLogitsSha256 ? "same as pinned" : $"{reference}, pinned {expectedLogitsSha256}");

        IsaPath[] paths = [.. Int8MatMul.SupportedPaths()];
        int[] chunks = [.. new[] { 1, 3, s.Prompt.Length }.Where(x => x <= s.Prompt.Length).Distinct()];
        int k = 0;
        for (int resident = 0; resident <= c.Layers; resident++)
        {
            foreach (int chunk in chunks)
            {
                IsaPath path = paths[k % paths.Length];
                int threads = k == 0 ? 1 : k % 5 == 4 ? 4 : 1;
                k++;
                BudgetPlan plan = BudgetPlanner.PlanFor(m, run with { MaxThreads = threads }, resident, chunk);
                var weights = new TiledWeights(m, store, resident);
                var t = new Transformer(weights, path, threads, plan.Positions);
                string logits = Generator.Run(t, s.Prompt, s.Steps, new Sampler(), stopAtBos: false, prefillChunk: chunk).LogitsSha256;
                long bytesRead = weights.BytesRead, tilesRead = weights.TilesRead;
                string sha = weights.Sha256();

                var wrong = new List<string>();
                if (logits != reference) wrong.Add("logits DIFFER from the run from memory");
                if (weights.WeightBytes != plan.Memory.Weights) wrong.Add($"weights hold {weights.WeightBytes} bytes, predicted {plan.Memory.Weights}");
                if (t.BufferBytes != plan.Memory.Transformer) wrong.Add($"buffers hold {t.BufferBytes} bytes, predicted {plan.Memory.Transformer}");
                if (t.MatMulMacs != plan.MatMulMacs || t.AttentionMacs != plan.AttentionMacs)
                    wrong.Add($"{t.MatMulMacs}+{t.AttentionMacs} multiply-adds, predicted {plan.MatMulMacs}+{plan.AttentionMacs}");
                if (bytesRead != plan.RunBytesRead || tilesRead != plan.RunTilesRead)
                    wrong.Add($"read {tilesRead} tiles ({bytesRead} bytes), predicted {plan.RunTilesRead} ({plan.RunBytesRead})");
                if (weights.BytesRead - bytesRead != plan.CheckBytesRead || weights.TilesRead - tilesRead != plan.CheckTilesRead)
                    wrong.Add($"hash check read {weights.TilesRead - tilesRead} tiles, predicted {plan.CheckTilesRead}");
                if (sha != Convert.ToHexStringLower(m.QuantizedSha256)) wrong.Add("tiles hash to another integer model");
                yield return new($"{label}: {resident} of {c.Layers} layers resident, prompt batches of {chunk}, {path}{(threads > 1 ? $", {threads} threads" : "")}",
                    wrong.Count == 0,
                    wrong.Count == 0 ? $"same logits; {plan.Memory.Total} bytes, {plan.TotalMacs} multiply-adds, {plan.RunBytesRead} bytes read, as predicted" : string.Join("; ", wrong));
            }
        }
    }

    /// <summary>
    /// Replays the subject's greedy run from tiles, as a verifier does (<see cref="Generator.Replay"/>), with every number
    /// of resident layers and several batch sizes, and checks each step's logits against the run from memory and the
    /// memory, multiply-adds and store reads against the plan.
    /// </summary>
    public static IEnumerable<Gate4Result> Replays(Gate4Subject s, ModelManifest m, ITileStore store)
    {
        string label = s.Label;
        ModelConfig c = m.Config;
        IsaPath[] paths = [.. Int8MatMul.SupportedPaths()];
        var expected = new List<byte[]>();
        int positions = Generator.PositionsNeeded(s.Prompt.Length, s.Steps, c.SeqLen);
        int[] generated = Generator.Run(new Transformer(s.Model, paths[^1], 1, positions), s.Prompt, s.Steps, new Sampler(), stopAtBos: false,
            onLogits: (_, logits) => expected.Add(Recorder.LogitsSha256(logits))).Tokens;
        int k = 0;
        for (int resident = 0; resident <= c.Layers; resident++)
        {
            // Batches that end inside the prompt, just past it, and nowhere before the end.
            foreach (int batch in new[] { 1, 3, s.Prompt.Length + 1, positions })
            {
                IsaPath path = paths[k % paths.Length];
                int threads = k % 5 == 4 ? 4 : 1;
                k++;
                BudgetPlan plan = BudgetPlanner.PlanFor(m, new RunShape(s.Prompt.Length, generated.Length, MaxThreads: threads, Replay: true), resident, batch);
                var weights = new TiledWeights(m, store, resident);
                var t = new Transformer(weights, path, threads, plan.Positions);
                int next = 0;
                bool same = true;
                Generator.Replay(t, s.Prompt, generated, batch, (i, logits) =>
                {
                    same &= i == next && i < expected.Count && Recorder.LogitsSha256(logits).AsSpan().SequenceEqual(expected[i]);
                    next++;
                    return true;
                });

                var wrong = new List<string>();
                if (!same || next != expected.Count) wrong.Add($"logits DIFFER from the run ({next} of {expected.Count} steps seen)");
                if (weights.WeightBytes != plan.Memory.Weights) wrong.Add($"weights hold {weights.WeightBytes} bytes, predicted {plan.Memory.Weights}");
                if (t.BufferBytes != plan.Memory.Transformer) wrong.Add($"buffers hold {t.BufferBytes} bytes, predicted {plan.Memory.Transformer}");
                if (t.MatMulMacs != plan.MatMulMacs || t.AttentionMacs != plan.AttentionMacs)
                    wrong.Add($"{t.MatMulMacs}+{t.AttentionMacs} multiply-adds, predicted {plan.MatMulMacs}+{plan.AttentionMacs}");
                if (weights.BytesRead != plan.RunBytesRead || weights.TilesRead != plan.RunTilesRead)
                    wrong.Add($"read {weights.TilesRead} tiles ({weights.BytesRead} bytes), predicted {plan.RunTilesRead} ({plan.RunBytesRead})");
                yield return new($"{label}: replay, {resident} of {c.Layers} layers resident, batches of {batch}, {path}{(threads > 1 ? $", {threads} threads" : "")}",
                    wrong.Count == 0,
                    wrong.Count == 0 ? $"same logits; {plan.Memory.Total} bytes, {plan.TotalMacs} multiply-adds, {plan.ForwardCalls} forward passes, {plan.RunBytesRead} bytes read, as predicted" : string.Join("; ", wrong));
            }
        }
    }

    /// <summary>
    /// The planner fits every budget from its stated minimum up, never goes over, keeps as many layers resident and
    /// prompt batches as large as the budget allows, refuses budgets below the minimum and runs over a multiply-add
    /// limit, and spot checks stay within their multiply-add budget.
    /// </summary>
    public static IEnumerable<Gate4Result> Planner(Gate4Subject s, ModelManifest m)
    {
        string label = s.Label;
        ModelConfig c = m.Config;
        RunShape run = s.Run;
        int p = s.Prompt.Length;
        long Need(int resident, int chunk) => BudgetPlanner.Memory(c, m.TileBytes, run, resident, chunk).Total;
        long minimum = Need(0, 1), full = Need(c.Layers, p);

        BudgetPlan below = BudgetPlanner.Plan(m, run, new Budget(minimum - 1));
        yield return new($"{label}: plan refuses a budget one byte under the minimum", !below.Fits && below.MinimumBytes == minimum,
            below.Fits ? "FITS" : below.Reason);
        BudgetPlan atMinimum = BudgetPlanner.Plan(m, run, new Budget(minimum));
        bool minOk = atMinimum.Fits && atMinimum.ResidentLayers == 0 && atMinimum.PrefillChunk == 1 && atMinimum.Memory.Total == minimum;
        yield return new($"{label}: plan at the minimum budget", minOk, minOk ? $"{minimum} bytes: no layers resident, one prompt token at a time" : $"{atMinimum.Reason}: {atMinimum.ResidentLayers} resident, batches of {atMinimum.PrefillChunk}");
        BudgetPlan unlimited = BudgetPlanner.Plan(m, run, new Budget(long.MaxValue));
        bool fullOk = unlimited.Fits && unlimited.ResidentLayers == c.Layers && unlimited.PrefillChunk == p && unlimited.Memory.Total == full;
        yield return new($"{label}: plan with no limit", fullOk, fullOk ? $"{full} bytes: every layer resident, the whole prompt at once" : $"{unlimited.ResidentLayers} resident, batches of {unlimited.PrefillChunk}");

        yield return Budgets(label, m, run, p);
        // A verifier's replay needs no more than the run did at the least, and can batch the generated tokens too.
        RunShape replay = run with { Replay = true };
        long replayMinimum = BudgetPlanner.Memory(c, m.TileBytes, replay, 0, 1).Total;
        yield return new($"{label}: a replay's minimum budget", replayMinimum == minimum, $"{replayMinimum} bytes; the run's is {minimum}");
        yield return Budgets($"{label}, replay", m, replay, Math.Min(Generator.ReplayBatch, Generator.PositionsNeeded(p, run.MaxNewTokens, c.SeqLen)));

        int steps = BudgetPlanner.Steps(c, run);
        long total = BudgetPlanner.Macs(c, p, steps).Total;
        BudgetPlan capped = BudgetPlanner.Plan(m, run, new Budget(long.MaxValue, total - 1));
        bool capOk = !capped.Fits && capped.MaxNewTokensWithinMacs == steps - 1 && BudgetPlanner.Macs(c, p, steps - 1).Total <= total - 1;
        yield return new($"{label}: plan refuses a multiply-add limit one under the run's", capOk, capOk ? capped.Reason : $"fits={capped.Fits}, {capped.MaxNewTokensWithinMacs} tokens within the limit");
        BudgetPlan exact = BudgetPlanner.Plan(m, run, new Budget(long.MaxValue, total));
        yield return new($"{label}: plan fits a multiply-add limit equal to the run's", exact.Fits && exact.TotalMacs == total, exact.Fits ? $"{total} multiply-adds" : exact.Reason);
        long firstStep = BudgetPlanner.StepMacs(c, p, 0), oneToken = BudgetPlanner.Macs(c, p, 1).Total;
        yield return new($"{label}: recomputing step 0 costs the prompt and one token", firstStep == oneToken, $"{firstStep} and {oneToken} multiply-adds");

        long spotBudget = total / 3;
        (int[] picked, long used) = SpotCheck.Pick(c, p, steps, spotBudget, 12345);
        (int[] again, _) = SpotCheck.Pick(c, p, steps, spotBudget, 12345);
        (int[] other, _) = SpotCheck.Pick(c, p, steps, spotBudget, 54321);
        long cost = picked.Sum(i => BudgetPlanner.StepMacs(c, p, i));
        bool spotOk = picked.Length > 0 && used <= spotBudget && cost == used && picked.SequenceEqual(again)
            && picked.Zip(picked.Skip(1)).All(z => z.First < z.Second) && picked.All(i => i >= 0 && i < steps) && !picked.SequenceEqual(other);
        yield return new($"{label}: spot check within a third of the run's multiply-adds", spotOk,
            $"steps {string.Join(",", picked)}: {used} of {spotBudget} multiply-adds; another seed picks {string.Join(",", other)}");
    }

    // Budgets from the minimum to everything, and a few bytes either side of each layer's threshold.
    private static Gate4Result Budgets(string label, ModelManifest m, RunShape run, int largestBatch)
    {
        ModelConfig c = m.Config;
        long Need(int resident, int chunk) => BudgetPlanner.Memory(c, m.TileBytes, run, resident, chunk).Total;
        long minimum = Need(0, 1), full = Need(c.Layers, largestBatch);
        var budgets = new SortedSet<long>();
        for (int i = 0; i <= 16; i++) budgets.Add(minimum + (full - minimum) * i / 16);
        for (int r = 0; r <= c.Layers; r++)
            foreach (long d in new long[] { -1, 0, 1 })
                if (Need(r, 1) + d >= minimum) budgets.Add(Need(r, 1) + d);
        var problems = new List<string>();
        int lastResident = -1;
        foreach (long b in budgets)
        {
            BudgetPlan plan = BudgetPlanner.Plan(m, run, new Budget(b));
            if (!plan.Fits) { problems.Add($"{b}: does not fit"); continue; }
            if (plan.Memory.Total > b) problems.Add($"{b}: plans {plan.Memory.Total} bytes");
            if (plan.ResidentLayers < c.Layers && Need(plan.ResidentLayers + 1, 1) <= b) problems.Add($"{b}: another layer would fit");
            if (plan.PrefillChunk < largestBatch && Need(plan.ResidentLayers, plan.PrefillChunk + 1) <= b) problems.Add($"{b}: a larger batch would fit");
            if (plan.ResidentLayers < lastResident) problems.Add($"{b}: fewer layers than a smaller budget");
            if (plan.Memory != BudgetPlanner.Memory(c, m.TileBytes, run, plan.ResidentLayers, plan.PrefillChunk)) problems.Add($"{b}: memory breakdown differs");
            lastResident = plan.ResidentLayers;
        }
        return new($"{label}: {budgets.Count} budgets from {minimum} to {full} bytes", problems.Count == 0,
            problems.Count == 0 ? "each fits, stays within budget, and keeps the most layers and the largest batch it can" : string.Join("; ", problems.Take(4)));
    }

    /// <summary>
    /// Seals the manifest, checks that it verifies with and without the store and survives a round trip through its
    /// JSON file, then tampers with the manifest, its seal, its file and the store in every way that must be caught.
    /// </summary>
    public static IEnumerable<Gate4Result> Manifests(Gate4Subject s, ModelManifest m, MemoryTileStore store, ReceiptSigningKey key,
        Action<SealedManifest>? onSealed = null)
    {
        string label = s.Label;
        var trusted = new[] { key.PublicKey };
        var other = ReceiptSigningKey.Generate();
        SealedManifest good = key.Seal(m);
        onSealed?.Invoke(good);
        string json = ManifestFile.Write(good);
        SealedManifest read = ManifestFile.Read(json);
        bool roundTrip = ManifestFormat.HashHex(read.Manifest) == ManifestFormat.HashHex(m) && ManifestFile.Write(read) == json;
        yield return new($"{label}: manifest JSON round trip", roundTrip, roundTrip ? "same manifest after writing and reading" : "manifest changed");
        foreach ((string what, ManifestVerifyOptions o) in new[]
        {
            ("verify manifest, seal only", new ManifestVerifyOptions(trusted)),
            ("verify manifest and every tile", new ManifestVerifyOptions(trusted, store)),
        })
        {
            VerifyResult v = ManifestVerifier.Verify(read, o);
            yield return new($"{label}: {what}", v.Passed, v.Passed ? "PASS" : $"failed: {v.FirstFailure!.Name}: {v.FirstFailure.Detail}");
        }

        TensorTiles embedding = m.Tensors[0];
        byte[] firstTile = embedding.Tiles[0];
        int length = (int)store.Read(firstTile, Span<byte>.Empty);
        var payload = new byte[length];
        store.Read(firstTile, payload);
        MemoryTileStore Damaged(Action<MemoryTileStore> damage)
        {
            MemoryTileStore copy = store.Clone();
            damage(copy);
            return copy;
        }
        ModelManifest WithTensor(int index, TensorTiles t) => m with { Tensors = [.. m.Tensors.Select((x, i) => i == index ? t : x)] };
        int w1 = IndexOf(m, "layers.0.w1");
        TensorTiles swappedTiles = m.Tensors[w1] with { Tiles = [m.Tensors[w1].Tiles[1], m.Tensors[w1].Tiles[0], .. m.Tensors[w1].Tiles.Skip(2)] };
        int lastLayer = TileLayout.FirstTensorOfLayer(m.Config, m.Config.Layers - 1);

        ModelSettings settings = m.Config.Settings;
        SealedManifest Resettle(ModelSettings x) => key.Seal(m with { Config = m.Config with { Settings = x }, Arithmetic = x.Arithmetic });

        string[] otherArithmetics = [.. new[] { ModelSettings.Int1, ModelSettings.Int2, ModelSettings.Int3 }.Where(a => a != settings.Arithmetic)];

        var cases = new List<(string Name, SealedManifest Manifest, ManifestVerifyOptions Options)>
        {
            ("a tile with one bit flipped in the store", good, new(trusted, Damaged(d => d.Replace(firstTile, Flip(payload, length / 2))))),
            ("a tile missing from the store", good, new(trusted, Damaged(d => d.Remove(firstTile)))),
            ("a tile cut short in the store", good, new(trusted, Damaged(d => d.Replace(firstTile, payload[..^1])))),
            ("a tile with a byte added in the store", good, new(trusted, Damaged(d => d.Replace(firstTile, [.. payload, 0])))),
            ("two tiles of a layer swapped, trusted reseal", key.Seal(WithTensor(w1, swappedTiles)), new(trusted, store)),
            ("a false integer model hash, trusted reseal", key.Seal(m with { QuantizedSha256 = SHA256.HashData(m.QuantizedSha256) }), new(trusted, store)),
            ("a tile id changed, seal left as it was", good with { Manifest = WithTensor(0, embedding with { Tiles = [SHA256.HashData(firstTile), .. embedding.Tiles.Skip(1)] }) }, new(trusted)),
            ("model file hash changed, seal left as it was", good with { Manifest = m with { ModelSha256 = SHA256.HashData(m.ModelSha256) } }, new(trusted)),
            ("tile size changed, trusted reseal", key.Seal(m with { TileBytes = m.TileBytes * 2 }), new(trusted)),
            ("one layer fewer in the config, trusted reseal", key.Seal(m with { Config = m.Config with { Layers = m.Config.Layers - 1 } }), new(trusted)),
            ("last layer's tensors dropped, trusted reseal", key.Seal(m with { Tensors = [.. m.Tensors.Where((_, i) => i < lastLayer || i >= lastLayer + 9)] }), new(trusted)),
            ("a tile dropped from a tensor, trusted reseal", key.Seal(WithTensor(0, embedding with { Tiles = [.. embedding.Tiles.Skip(1)] })), new(trusted)),
            ("tensor renamed, trusted reseal", key.Seal(WithTensor(1, m.Tensors[1] with { Name = "layers.0.attention_gain" })), new(trusted)),
            ("arithmetic name changed, trusted reseal", key.Seal(m with { Arithmetic = "dotproof-int/0" }), new(trusted)),
            ($"{otherArithmetics[0]} as the arithmetic's name, trusted reseal", key.Seal(m with { Arithmetic = otherArithmetics[0] }), new(trusted)),
            ($"{otherArithmetics[1]} as the arithmetic's name, trusted reseal", key.Seal(m with { Arithmetic = otherArithmetics[1] }), new(trusted)),
            ("the other activation rounding, trusted reseal", Resettle(settings with { ActivationBits = 24 - settings.ActivationBits }), new(trusted, store)),
            ("another rotary base, trusted reseal", Resettle(settings with { RopeBase = settings.RopeBase + 1 }), new(trusted, store)),
            ("the other pair layout, trusted reseal", Resettle(settings with { RopeLayout = 1 - settings.RopeLayout }), new(trusted, store)),
            ("another norm epsilon, trusted reseal", Resettle(settings with { NormEpsilonQ32 = settings.NormEpsilonQ32 + 1 }), new(trusted, store)),
            ("query and key norms claimed or denied, trusted reseal", Resettle(settings with { QkNorm = !settings.QkNorm }), new(trusted)),
            ("another head size, trusted reseal", key.Seal(m with { Config = m.Config with { HeadSize = 2 * m.Config.HeadSize } }), new(trusted)),
            ("settings of the other version, trusted reseal", Resettle(settings == ModelSettings.Llama2C ? SyntheticSettingsCheck.Settings : ModelSettings.Llama2C), new(trusted, store)),
            ("stop tokens changed, seal left as it was", good with { Manifest = m with { StopTokens = [.. m.StopTokens, m.Config.VocabSize - 1] } }, new(trusted)),
            ("a stop token outside the vocabulary, trusted reseal", key.Seal(m with { StopTokens = [m.Config.VocabSize] }), new(trusted)),
            ("valid seal by an untrusted key", other.Seal(m), new(trusted)),
            ("a receipt seal over the manifest's hash", good with { Seal = key.Sign(SealDomain.Receipt, ManifestFormat.Hash(m)) }, new(trusted)),
            ("ML-DSA-65 signature removed", good with { Seal = good.Seal with { MlDsa65Signature = [] } }, new(trusted)),
            ("Ed25519 signature removed", good with { Seal = good.Seal with { Ed25519Signature = [] } }, new(trusted)),
            ("ML-DSA-65 signature with one bit flipped", good with { Seal = good.Seal with { MlDsa65Signature = Flip(good.Seal.MlDsa65Signature, 1000) } }, new(trusted)),
            ("Ed25519 signature with one bit flipped", good with { Seal = good.Seal with { Ed25519Signature = Flip(good.Seal.Ed25519Signature, 40) } }, new(trusted)),
            ("trusted ML-DSA-65 key paired with another Ed25519 key", good with { Seal = good.Seal with { PublicKey = new ReceiptPublicKey(key.PublicKey.MlDsa65, other.PublicKey.Ed25519) } }, new(trusted)),
        };
        foreach ((string name, SealedManifest sm, ManifestVerifyOptions o) in cases)
        {
            VerifyResult v = ManifestVerifier.Verify(sm, o);
            yield return new($"{label}: rejects {name}", !v.Passed, v.Passed ? "ACCEPTED" : $"rejected by {v.FirstFailure!.Name}: {v.FirstFailure.Detail}");
        }

        // A manifest seal is never a valid receipt seal either.
        ReceiptChain chain = Recorder.Record(new ReceiptModel(s.Model, s.ModelSha256, s.TokenizerSha256), s.Prompt, 2, stopAtBos: false);
        VerifyResult crossed = Verifier.Verify(new SealedReceipt(chain, key.Sign(SealDomain.Manifest, chain.HeadHash())), new VerifyOptions(trusted, Replay: ReplayMode.None));
        yield return new($"{label}: rejects a manifest seal over a receipt's head", !crossed.Passed,
            crossed.Passed ? "ACCEPTED" : $"rejected by {crossed.FirstFailure!.Name}: {crossed.FirstFailure.Detail}");

        string firstHex = Convert.ToHexStringLower(firstTile);
        foreach ((string name, string edited) in new[]
        {
            ("stored hash left stale after editing a tile id", json.Replace(firstHex, Convert.ToHexStringLower(SHA256.HashData(firstTile)))),
            ("unknown field added", json.Replace("\"format\":", "\"comment\": \"x\", \"format\":")),
            ("unknown format", json.Replace(ManifestFormat.Name(m), "dotproof-manifest/9")),
            ("the other format's name", json.Replace(ManifestFormat.Name(m), ManifestFormat.Version(m) == 1 ? ManifestFormat.Format2 : ManifestFormat.Format)),
            ("a head size that isn't the model's", ManifestFormat.Version(m) == 1
                ? json.Replace("\"seq_len\":", "\"head_size\": 8, \"seq_len\":")
                : json.Replace($"\"head_size\": {m.Config.HeadSize}", $"\"head_size\": {m.Config.HeadSize * 2}")),
            ("unknown tensor kind", json.Replace("\"kind\": \"gains\"", "\"kind\": \"vector\"")),
            ("a tile id that isn't 32 bytes", json.Replace(firstHex, firstHex[..62])),
        })
        {
            bool rejected = edited != json && Throws(() => ManifestFile.Read(edited));
            yield return new($"{label}: manifest file with {name}", rejected, rejected ? "rejected when read" : edited == json ? "EDIT DID NOT APPLY" : "ACCEPTED");
        }
    }

    /// <summary>
    /// Records a receipt from tiles under the smallest memory budget and checks it is the receipt recorded from memory
    /// (and, if given, has the pinned head); then verifies the receipt recorded from memory from tiles, by full replay
    /// under a tight plan and by spot checks the planner picks, and checks that a damaged store makes it fail.
    /// </summary>
    public static IEnumerable<Gate4Result> ReceiptsFromTiles(Gate4Subject s, ModelManifest m, MemoryTileStore store, ReceiptSigningKey key,
        int temperatureQ16, ulong seed, string? expectedHead)
    {
        string label = $"{s.Label} {(temperatureQ16 == 0 ? "greedy" : "sampled")}";
        var inMemory = new ReceiptModel(s.Model, s.ModelSha256, s.TokenizerSha256);
        SealedManifest sealedManifest = key.Seal(m);
        ReceiptChain reference = Recorder.Record(inMemory, s.Prompt, s.Steps, temperatureQ16, seed, stopAtBos: false);
        string head = Convert.ToHexStringLower(reference.HeadHash());
        if (!string.IsNullOrEmpty(expectedHead))
            yield return new($"{label}: head hash from memory", head == expectedHead, head == expectedHead ? "same as pinned" : $"{head}, pinned {expectedHead}");

        RunShape run = new(s.Prompt.Length, s.Steps, temperatureQ16 > 0);
        long minimum = BudgetPlanner.Memory(m.Config, m.TileBytes, run, 0, 1).Total;
        IsaPath[] paths = [.. Int8MatMul.SupportedPaths()];
        foreach ((string what, long budget, IsaPath path) in new[] { ("smallest budget", minimum, IsaPath.Scalar), ("a third more", minimum * 4 / 3, paths[^1]) })
        {
            BudgetPlan plan = BudgetPlanner.Plan(m, run, new Budget(budget));
            ReceiptModel tiled = ReceiptModel.FromManifest(sealedManifest, store, plan.ResidentLayers);
            ReceiptChain chain = Recorder.Record(tiled, s.Prompt, s.Steps, temperatureQ16, seed, stopAtBos: false, path, prefillChunk: plan.PrefillChunk);
            bool same = Convert.ToHexStringLower(chain.HeadHash()) == head;
            yield return new($"{label}: recorded from tiles, {what} ({plan.ResidentLayers} of {m.Config.Layers} layers resident, prompt batches of {plan.PrefillChunk}, {path})",
                same, same ? "same receipt as from memory" : "DIFFERENT receipt");
        }

        SealedReceipt sealedReceipt = key.Seal(reference);
        var trusted = new[] { key.PublicKey };
        BudgetPlan tight = BudgetPlanner.Plan(m, run, new Budget(minimum));

        // A full replay, planned as one: it must verify and read from the store exactly what the plan says.
        RunShape replay = new(s.Prompt.Length, reference.Steps.Count, temperatureQ16 > 0, Replay: true);
        foreach ((string what, long budget) in new[] { ("the smallest budget", minimum), ("a third more", minimum * 4 / 3) })
        {
            BudgetPlan plan = BudgetPlanner.Plan(m, replay, new Budget(budget));
            var weights = new TiledWeights(m, store, plan.ResidentLayers);
            VerifyResult v = Verifier.Verify(sealedReceipt, new VerifyOptions(trusted, new ReceiptModel(weights, s.ModelSha256, s.TokenizerSha256),
                ReplayMode.Full, Path: paths[^1], PrefillChunk: plan.PrefillChunk));
            bool reads = weights.BytesRead == plan.RunBytesRead + plan.CheckBytesRead && weights.TilesRead == plan.RunTilesRead + plan.CheckTilesRead;
            yield return new($"{label}: verified from tiles by full replay under {what} ({plan.ResidentLayers} of {m.Config.Layers} layers resident, batches of {plan.PrefillChunk})",
                plan.Fits && v.Passed && reads, !v.Passed ? $"failed: {v.FirstFailure!.Name}: {v.FirstFailure.Detail}"
                    : reads ? $"PASS; {plan.ForwardCalls} forward passes, {weights.BytesRead} bytes read, as predicted" : $"read {weights.BytesRead} bytes, predicted {plan.RunBytesRead + plan.CheckBytesRead}");
        }
        long total = BudgetPlanner.Macs(m.Config, s.Prompt.Length, reference.Steps.Count).Total;
        (int[] spot, long spotMacs) = SpotCheck.Pick(m.Config, s.Prompt.Length, reference.Steps.Count, total / 4, 0xD07_9200F);
        ReceiptModel Tiled(ITileStore st) => ReceiptModel.FromManifest(sealedManifest, st, tight.ResidentLayers);
        foreach ((string what, VerifyOptions o) in new[]
        {
            ($"verified from tiles by spot checks within a quarter of the run's multiply-adds (steps {string.Join(",", spot)}, {spotMacs} multiply-adds)",
                new VerifyOptions(trusted, Tiled(store), ReplayMode.Steps, spot, paths[^1], PrefillChunk: tight.PrefillChunk)),
        })
        {
            VerifyResult v = Verifier.Verify(sealedReceipt, o);
            yield return new($"{label}: {what}", v.Passed, v.Passed ? "PASS" : $"failed: {v.FirstFailure!.Name}: {v.FirstFailure.Detail}");
        }

        // A damaged store: the receipt is honest, but the weights it would be checked against are not the signed ones.
        byte[] victim = m.Tensors[IndexOf(m, $"layers.{m.Config.Layers - 1}.w2")].Tiles[0];
        MemoryTileStore damaged = store.Clone();
        int length = (int)store.Read(victim, Span<byte>.Empty);
        var bytes = new byte[length];
        store.Read(victim, bytes);
        damaged.Replace(victim, Flip(bytes, 0));
        VerifyResult bad = Verifier.Verify(sealedReceipt, new VerifyOptions(trusted, Tiled(damaged), ReplayMode.Full, PrefillChunk: tight.PrefillChunk));
        yield return new($"{label}: rejects verification against a store with one bit flipped", !bad.Passed,
            bad.Passed ? "ACCEPTED" : $"rejected by {bad.FirstFailure!.Name}: {bad.FirstFailure.Detail}");
    }

    private static byte[] Flip(byte[] b, int index)
    {
        byte[] c = [.. b];
        c[index] ^= 1;
        return c;
    }

    private static bool Throws(Action a)
    {
        try { a(); return false; }
        catch (InvalidDataException) { return true; }
        catch (ArgumentException) { return true; }
    }
}
