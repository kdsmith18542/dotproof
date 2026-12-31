using System.Security.Cryptography;
using System.Text.Json;
using DotProof.Model;
using DotProof.Receipts;

namespace DotProof.Tools;

internal sealed partial class Commands
{
    private int Record()
    {
        string output = Need("--out", "the receipt file to write");
        Need("--key", "the signing key");
        CheckModelChoice(ModelChoices);
        bool tiled = Given("--manifest");
        OnlyWith("--manifest", tiled, "--tiles", "--memory", "--tile-cache", "--trust", "--rotations", "--revocations");
        OnlyWith("--model or --manifest", Given("--model") || tiled, "--tokenizer");
        if (tiled)
        {
            Need("--tiles", "the directory that holds the tiles");
            if (Given("--activations")) throw new ArgumentException("--activations can't be used with --manifest, which fixes the activation rounding.");
        }
        NotTogether("--prompt", "--tokens");
        if (!Given("--prompt") && !Given("--tokens")) throw new ArgumentException("A prompt is needed: --prompt TEXT or --tokens \"1 2 3\".");
        if (tiled && Given("--prompt")) Need("--tokenizer", "with --manifest, --prompt needs the model's tokenizer file");
        NotTogether("--stop-tokens", "--no-stop-at-bos");
        int steps = (int)Number("--steps", 256, 1), temperature = (int)Number("--temperature-q16", 0, 0), threads = Threads();
        ulong seed = Unsigned("--seed", 0);
        if (temperature > 0 && seed == 0) throw new ArgumentException("--temperature-q16 above 0 needs --seed N, which can't be 0.");
        if (temperature == 0 && seed != 0) throw new ArgumentException("--seed needs --temperature-q16 above 0; a greedy run uses no seed.");
        var path = CpuPath();

        ReceiptSigningKey key = SigningKey();
        int[] Prompt(Func<string, int[]> encode)
        {
            int[] tokens = Given("--tokens") ? Integers("--tokens", ' ') : encode(Need("--prompt"));
            return tokens.Length > 0 ? tokens : throw new ArgumentException("The prompt is empty, and this model's tokenizer adds no start token.");
        }
        IReadOnlyList<int> Stops(IReadOnlyList<int> modelStops) =>
            Given("--stop-tokens") ? Integers("--stop-tokens", ',') : _options.Has("--no-stop-at-bos") ? [] : modelStops;

        ReceiptChain chain;
        Func<int, IEnumerable<int>, string>? decode;
        ITileStore? store = null;
        if (tiled)
        {
            (SealedManifest manifest, store) = OpenTiledModel(ResolveTrust(Given("--trust") ? TrustedKey() : key.PublicKey));
            ModelManifest m = manifest.Manifest;
            Tokenizer? tokenizer = TiledTokenizer(m);
            int[] prompt = Prompt(text => tokenizer!.Encode(text));
            var run = new RunShape(prompt.Length, steps, temperature > 0, threads);
            BudgetPlan plan = BudgetPlanner.Plan(m, run, new Budget(MemoryBudget()));
            PrintPlan(m, run, plan);
            if (!plan.Fits) return 1;
            ReceiptModel model = ReceiptModel.FromManifest(manifest, store, plan.ResidentLayers);
            chain = Recorder.Record(model, prompt, steps, temperature, seed, Stops(m.StopTokens), path, threads, plan.PrefillChunk);
            var weights = (TiledWeights)model.Model;
            _out.WriteLine($"Read {weights.TilesRead} tiles ({weights.BytesRead} bytes, with one pass to hash the integer model); streamed layers loaded {weights.LayerLoads} times");
            decode = tokenizer is null ? null : (previous, tokens) => tokenizer.Decode(previous, tokens.Where(t => t != Tokenizer.Bos));
        }
        else
        {
            int bits = _options.ActivationBits(0);
            FileModel source = OpenFileModel();
            ReceiptModel model = bits == 0 ? source.Known[0] : source.Known[0].WithActivationBits(bits);
            chain = Recorder.Record(model, Prompt(source.Encode), steps, temperature, seed, Stops(source.StopTokens), path, threads);
            decode = source.Decode;
        }
        File.WriteAllText(output, ReceiptFile.Write(key.Seal(chain)));
        ReceiptHeader h = chain.Header;
        _out.WriteLine($"{h.Arithmetic}, {h.Settings.ActivationBits}-bit activations");
        _out.WriteLine($"{chain.Steps.Count} steps, stopped at {ReceiptFile.ReasonName(chain.End.Reason)}, head {Convert.ToHexStringLower(chain.HeadHash())}");
        if (decode is not null) _out.WriteLine(decode(h.PromptTokens[^1], chain.Steps.Select(s => s.Token).Where(t => !h.StopTokens.Contains(t))));
        _out.WriteLine($"Wrote {output}, sealed by {key.PublicKey.KeyIdHex}");
        PrintCache(store);
        return 0;
    }

    private int Verify()
    {
        IReadOnlyList<string> files = _options.Files;
        if (files.Count == 0) throw new ArgumentException("verify needs at least one receipt file.");
        Need("--trust", "the public key you trust");
        string replay = _options.Value("--replay") ?? "full";
        if (replay is not ("full" or "spot" or "steps" or "none")) throw new ArgumentException($"--replay is full, spot, steps or none, not {replay}.");
        OnlyWith("--replay steps", replay == "steps", "--at");
        if (replay == "steps" && !Given("--at")) throw new ArgumentException("--replay steps needs --at 0,5,-1.");
        OnlyWith("--replay spot", replay == "spot", "--spot-macs", "--spot-seed");
        bool tiled = Given("--manifest");
        if (replay == "none")
        {
            OnlyWith("a replay, and --replay none runs no model", false,
                [.. ModelChoices, "--tokenizer", "--config", "--tiles", "--memory", "--tile-cache", "--path", "--threads"]);
        }
        else
        {
            CheckModelChoice(ModelChoices, ", or check only the signatures with --replay none");
            OnlyWith("--manifest", tiled, "--tiles", "--memory", "--tile-cache");
            OnlyWith("--model", Given("--model"), "--tokenizer");
            if (tiled) Need("--tiles", "the directory that holds the tiles");
        }
        OnlyWith("--timestamps", Given("--timestamps"), "--blocks", "--min-difficulty");
        OnlyWith("--blocks", Given("--blocks"), "--timestamps");
        int[] at = Given("--at") ? Integers("--at", ',') : [];
        long? spotMacs = Given("--spot-macs") ? Number("--spot-macs", 0, 0, long.MaxValue) : null;
        ulong spotSeed = Unsigned("--spot-seed", BitConverter.ToUInt64(RandomNumberGenerator.GetBytes(8)));
        ulong minDifficulty = Unsigned("--min-difficulty", TimestampVerifier.DefaultMinDifficulty);
        long memory = MemoryBudget();
        int threads = Threads();
        var path = CpuPath();

        ReceiptPublicKey root = TrustedKey();
        IReadOnlyList<ReceiptPublicKey> trusted = ResolveTrust(root);
        var links = _options.List("--links").Select(f => ReadFile(f, ReceiptFile.ReadReceiptLink)).ToList();
        var stamps = _options.List("--timestamps").Select(f => (File: f, Proof: ReadProof(f))).ToList();
        var blocks = _options.Value("--blocks") is string b ? ReadFile(b, BitcoinHeader.ReadList) : new Dictionary<uint, BitcoinHeader>();
        FileModel? source = replay == "none" || tiled ? null : OpenFileModel();
        (SealedManifest? manifest, ITileStore? store) = tiled ? OpenTiledModel(trusted) : default;
        _out.WriteLine($"Trusting key {root.KeyIdHex}; {(replay == "none" ? "no replay" : $"replay {replay} on {path}{(tiled ? ", from tiles" : "")}")}");

        int failed = 0;
        var read = new List<SealedReceipt>();
        var bytes = new List<byte[]>();
        foreach (string file in files)
        {
            // The bytes a timestamp is checked against are the ones the receipt is read from.
            byte[] content = File.ReadAllBytes(file);
            bytes.Add(content);
            VerifyResult result;
            try
            {
                using var text = new StreamReader(new MemoryStream(content));
                SealedReceipt receipt = ReceiptFile.Read(text.ReadToEnd());
                read.Add(receipt);
                result = VerifyOne(receipt);
            }
            catch (TileException e) { result = Failed("tiles", e.Message); }
            catch (Exception e) when (IsBadContent(e)) { result = Failed("read", e.Message); }
            if (!result.Passed) failed++;
            Report(file, result);
        }

        VerifyResult VerifyOne(SealedReceipt receipt)
        {
            ReceiptHeader h = receipt.Chain.Header;
            int count = receipt.Chain.Steps.Count;
            ReceiptModel? model = null;
            int chunk = 0;
            if (source is not null)
            {
                // Replay in the arithmetic the receipt names. An unknown name is refused by the structure check.
                model = (source.Known.FirstOrDefault(m => m.ModelSha256.AsSpan().SequenceEqual(h.ModelSha256)) ?? source.Known[0])
                    .WithActivationBits(ModelSettings.ActivationBitsOf(h.Arithmetic));
            }
            else if (manifest is not null)
            {
                ModelManifest m = manifest.Manifest;
                if (!h.ModelSha256.AsSpan().SequenceEqual(m.ModelSha256)) return Failed("model files", "the receipt is for another model than the manifest names");
                var run = new RunShape(h.PromptTokens.Length, Math.Max(1, count), h.TemperatureQ16 > 0, threads, Replay: replay == "full");
                BudgetPlan plan = BudgetPlanner.Plan(m, run, new Budget(memory));
                if (!plan.Fits) return Failed("memory", $"can't replay within the budget: {plan.Reason}");
                _out.WriteLine($"{plan.ResidentLayers} of {m.Config.Layers} layers in memory, {(run.Replay ? "" : "prompt ")}batches of {plan.PrefillChunk}, {plan.Memory.Total} bytes");
                model = ReceiptModel.FromManifest(manifest, store!, plan.ResidentLayers);
                chunk = plan.PrefillChunk;
            }
            int[]? steps = replay == "steps" ? [.. at.Select(i => i < 0 ? count + i : i)] : null;
            if (replay == "spot")
            {
                ModelConfig c = model!.Model.Config;
                long budget = spotMacs ?? BudgetPlanner.Macs(c, h.PromptTokens.Length, count).Total / 4;
                (steps, long used) = SpotCheck.Pick(c, h.PromptTokens.Length, count, budget, spotSeed);
                if (steps.Length == 0) return Failed("spot check", $"no step fits in {budget} multiply-adds; recomputing step 0 takes {BudgetPlanner.StepMacs(c, h.PromptTokens.Length, 0)}");
                _out.WriteLine($"Spot check: steps {string.Join(",", steps)} of {count} ({used} of {budget} multiply-adds)");
            }
            ReplayMode mode = replay switch { "full" => ReplayMode.Full, "none" => ReplayMode.None, _ => ReplayMode.Steps };
            return Verifier.Verify(receipt, new VerifyOptions(trusted, model, mode, steps, path, threads, chunk));
        }

        bool chainFailed = false;
        if (links.Count > 0)
        {
            VerifyResult chain = ReceiptLinkVerifier.Verify(read, links, trusted);
            chainFailed = !chain.Passed;
            Report("receipt chain", chain);
        }
        int undated = stamps.Count > 0 ? CheckTimestamps(files, bytes, stamps, blocks, minDifficulty) : 0;
        PrintCache(store);
        _out.WriteLine();
        if (failed > 0 || chainFailed || undated > 0)
        {
            _out.WriteLine($"{failed} of {files.Count} receipt(s) FAILED{(chainFailed ? ", and the receipt chain FAILED" : "")}{(undated > 0 ? $", and {undated} timestamp check(s) FAILED" : "")}.");
            return 1;
        }
        _out.WriteLine(replay switch
        {
            "full" => $"All {files.Count} receipt(s) verified: every step was recomputed.",
            "none" => $"All {files.Count} receipt(s) verified, signatures and chain only: no step was recomputed.",
            _ => $"All {files.Count} receipt(s) verified: only the chosen steps were recomputed.",
        });
        return 0;
    }

    // What reading or checking a malformed receipt or manifest throws. That is a failed check, not a mistake in the command.
    private static bool IsBadContent(Exception e) => e is InvalidDataException or JsonException or ArgumentException or FormatException or OverflowException;
}
