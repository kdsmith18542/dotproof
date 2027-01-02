using DotProof.Model;
using DotProof.Receipts;

namespace DotProof.Tools;

internal sealed partial class Commands
{
    private int Tiles()
    {
        string dir = Need("--out", "the directory to write the tiles to");
        CheckModelChoice(["--model-dir", "--model", "--synthetic"]);
        OnlyWith("--model", Given("--model"), "--tokenizer");
        OnlyWith("--manifest", Given("--manifest"), "--key", "--force");
        OnlyWith("--key", Given("--key"), "--manifest", "--password-env");
        // Only the manifest is protected: a tile's name is its hash, so a directory can be used again.
        string? output = Given("--manifest") ? Output("--manifest", "the manifest file to write") : null;
        int tileBytes = (int)Number("--tile-bytes", TileLayout.DefaultTileBytes, TileLayout.MinTileBytes, TileLayout.MaxTileBytes);
        _options.ActivationBits(8); // refuses a wrong value before anything is read
        ReceiptSigningKey? key = Given("--key") ? SigningKey() : null;
        FileModel source = OpenFileModel();
        ReceiptModel model = source.Chosen(_options);
        ModelManifest m = ModelManifest.Build((QuantizedModel)model.Model, model.ModelSha256, model.TokenizerSha256, new DirectoryTileStore(dir), tileBytes, source.StopTokens);
        _out.WriteLine($"{m.Tensors.Sum(t => t.Tiles.Count)} tiles of up to {m.TileBytes} bytes in {dir}; manifest {ManifestFormat.HashHex(m)}");
        if (key is not null && output is not null)
        {
            WriteOutput(output, ManifestFile.Write(key.Seal(m)));
            _out.WriteLine($"Wrote {output}, sealed by {key.PublicKey.KeyIdHex}");
        }
        return 0;
    }

    private int Plan()
    {
        string file = Need("--manifest", "the model's manifest");
        long memory = Bytes(Given("--memory") ? "--memory" : throw new ArgumentException("--memory is required: the memory budget."));
        NotTogether("--tokens", "--prompt-tokens");
        if (!Given("--tokens") && !Given("--prompt-tokens")) throw new ArgumentException("The prompt's length is needed: --prompt-tokens N or --tokens \"1 2 3\".");
        int prompt = Given("--tokens") ? Integers("--tokens", ' ').Length : (int)Number("--prompt-tokens", 1, 1);
        var run = new RunShape(prompt, (int)Number("--steps", 256, 1), _options.Has("--sampling"), Threads());
        long? maxMacs = Given("--max-macs") ? Number("--max-macs", 0, 0, long.MaxValue) : null;
        ModelManifest m = ReadFile(file, ManifestFile.Read, MaxLargeFile).Manifest;
        BudgetPlan plan = BudgetPlanner.Plan(m, run, new Budget(memory, maxMacs));
        _out.WriteLine("(planned from the manifest's config alone; its signatures are not checked)");
        PrintPlan(m, run, plan);
        return plan.Fits ? 0 : 1;
    }

    private int VerifyManifest()
    {
        if (_options.Files.Count == 0) throw new ArgumentException("verify-manifest needs at least one manifest file.");
        OnlyWith("--tiles", Given("--tiles"), "--download-dir", "--tile-cache");
        ReceiptPublicKey root = TrustedKey();
        IReadOnlyList<ReceiptPublicKey> trusted = ResolveTrust(root);
        ITileStore? store = Given("--tiles") ? OpenTiles() : null;
        _out.WriteLine($"Trusting key {root.KeyIdHex}; {(store is null ? "not reading tiles" : "reading every tile")}");
        int failed = 0;
        foreach (string file in _options.Files)
        {
            VerifyResult result;
            try
            {
                SealedManifest manifest = ManifestFile.Read(Text(ReadBytes(file, MaxLargeFile)));
                if (manifest.Manifest.CheckLayout() is null) FetchTiles(manifest.Manifest, long.MaxValue); // another layout is refused without reading tiles
                result = ManifestVerifier.Verify(manifest, new ManifestVerifyOptions(trusted, store));
            }
            catch (Exception e) when (IsBadContent(e)) { result = Failed("read", e.Message); }
            if (!result.Passed) failed++;
            Report(file, result);
        }
        _out.WriteLine();
        _out.WriteLine(failed > 0 ? $"{failed} of {_options.Files.Count} manifest(s) FAILED."
            : $"All {_options.Files.Count} manifest(s) verified{(store is null ? ", signatures and layout only. Add --tiles to check the tiles" : "")}.");
        PrintCache(store);
        return failed == 0 ? 0 : 1;
    }

    private void PrintPlan(ModelManifest m, RunShape run, BudgetPlan p)
    {
        MemoryUse u = p.Memory;
        _out.WriteLine(p.Fits ? $"Fits: {p.ResidentLayers} of {m.Config.Layers} layers in memory, prompt in batches of {p.PrefillChunk}" : $"Does not fit: {p.Reason}");
        _out.WriteLine($"  memory  {u.Total} bytes (minimum {p.MinimumBytes}): weights {u.Weights} (layers {u.ResidentLayers}, layer buffer {u.LayerBuffer}, tile buffer {u.TileBuffer}), "
            + $"key/value cache {u.KeyValueCache}, activations {u.Activations}, scratch {u.Scratch}, logits {u.Logits}, sampler {u.Sampler}");
        _out.WriteLine($"  compute {p.TotalMacs} multiply-adds ({p.MatMulMacs} in matrices, {p.AttentionMacs} in attention) over {p.ForwardCalls} forward calls"
            + (p.MaxNewTokensWithinMacs < BudgetPlanner.Steps(m.Config, run) ? $"; {p.MaxNewTokensWithinMacs} tokens fit the limit" : ""));
        _out.WriteLine($"  reads   {p.RunBytesRead} bytes in {p.RunTilesRead} tiles for the run, {p.CheckBytesRead} bytes in {p.CheckTilesRead} tiles to check the integer model's hash");
    }
}
