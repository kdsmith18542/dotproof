using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using DotProof.Model;
using DotProof.Model.Conformance;
using DotProof.Receipts;
using DotProof.Tools;

namespace DotProof.Kernels.Tests;

/// <summary>
/// The dotproof command line, which the Gate 3 and Gate 4 runners share: what each command does, its exit codes, and that an
/// option with no effect is refused.
/// </summary>
public sealed class ToolTests : IClassFixture<ToolTests.Workspace>
{
    /// <summary>A folder with two keys, model files, tiles with a signed manifest, and a receipt made from each.</summary>
    public sealed class Workspace : IDisposable
    {
        public string Root { get; } = Directory.CreateTempSubdirectory("dotproof-tool-").FullName;

        public Workspace()
        {
            // The built-in test model's own files, as a llama2.c checkpoint and as a Hugging Face model.
            File.WriteAllBytes(In("model.bin"), SyntheticModel.ModelFile(SyntheticCheck.Seed));
            File.WriteAllBytes(In("tok.bin"), SyntheticModel.TokenizerFile());
            File.WriteAllBytes(In("model.safetensors"), SyntheticSafetensors.ModelFile("F32"));
            File.WriteAllText(In("config.json"), SyntheticSafetensors.Config);
            (byte[] index, IReadOnlyDictionary<string, byte[]> shards) = SyntheticSafetensors.Shards("F32");
            File.WriteAllBytes(In("model.safetensors.index.json"), index);
            foreach ((string name, byte[] file) in shards) File.WriteAllBytes(In(name), file);
            foreach ((string kind, string name) in new[] { ("byte-level", "tokenizer.json"), ("llama3", "llama3.json"), ("block", "llama2.json") })
                File.Copy(Path.Combine(AppContext.BaseDirectory, kind + "-tokenizer.json"), In(name));
            foreach (string name in new[] { "public-key.json", "receipt.json", "receipt.json.ots", "blocks.txt" })
                File.Copy(Path.Combine(AppContext.BaseDirectory, "gate3-fixture." + name), In("fixture." + name));
            Ok("keygen --out @keys");
            Ok("keygen --out @other");
            Ok("tiles --out @tiles --model @model.bin --tokenizer @tok.bin --tile-bytes 1024 --key @keys/signing-key.json --manifest @manifest.json");
            Ok("record --key @keys/signing-key.json --model @model.bin --tokenizer @tok.bin --tokens 1,5,77 --steps 12 --out @file.receipt.json");
            Ok("record --key @keys/signing-key.json --manifest @manifest.json --tiles @tiles --tokens 1,5,77 --steps 12 --out @tiled.receipt.json");
            File.WriteAllText(In("changed.receipt.json"), Regex.Replace(File.ReadAllText(In("file.receipt.json")), "\"max_new_tokens\": 12", "\"max_new_tokens\": 13"));
        }

        public string In(string name) => Path.Combine(Root, name);

        /// <summary>Runs a command line: @ stands for the folder, and commas in --tokens for spaces.</summary>
        public (int Code, string Out, string Error) Run(string line)
        {
            string[] args = [.. line.Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(a => a.Replace("@", Root + Path.DirectorySeparatorChar))];
            int tokens = Array.IndexOf(args, "--tokens");
            if (tokens >= 0) args[tokens + 1] = args[tokens + 1].Replace(',', ' ');
            var output = new StringWriter();
            var errors = new StringWriter();
            return (Commands.Run(args, output, errors), output.ToString(), errors.ToString());
        }

        public string Ok(string line)
        {
            (int code, string output, string error) = Run(line);
            Assert.True(code == 0, $"{line}: exit code {code}\n{output}{error}");
            return output;
        }

        public void Dispose() => Directory.Delete(Root, recursive: true);
    }

    private const string Files = "--model @model.bin --tokenizer @tok.bin";
    private const string Tiles = "--manifest @manifest.json --tiles @tiles";
    private const string Trust = "--trust @keys/public-key.json";

    private readonly Workspace _w;

    public ToolTests(Workspace workspace) => _w = workspace;

    private void Fails(int code, string message, string line)
    {
        (int actual, string output, string error) = _w.Run(line);
        Assert.True(actual == code, $"{line}: exit code {actual}, expected {code}\n{output}{error}");
        Assert.Contains(message, code == 2 ? error : output);
    }

    [Fact]
    public void Help_covers_every_command_and_its_examples_are_accepted()
    {
        string overview = _w.Ok("--help");
        Assert.Equal(overview, _w.Ok("-h"));
        foreach (Command c in Commands.All)
        {
            Assert.Contains($"  {c.Name} ", overview);
            string help = _w.Ok($"{c.Name} --help");
            Assert.All(c.Groups.SelectMany(g => g.Options), o => Assert.Contains(o.Name, help));
            Assert.All(help.Split('\n').TakeWhile(l => !l.StartsWith("Example", StringComparison.Ordinal)), l => Assert.True(l.TrimEnd().Length <= 100, l));
            foreach (string example in c.Examples)
            {
                string[] args = [.. Regex.Matches(example, "\"([^\"]*)\"|(\\S+)").Select(m => m.Groups[1].Success ? m.Groups[1].Value : m.Value)];
                Assert.Equal(c.Name, args[0]);
                CommandLine.Parse(c.Name, args[1..], c.Spec);
            }
        }
    }

    [Fact]
    public void Version_names_the_package_version() => Assert.Matches(@"^dotproof \d+\.\d+\.\d+\S* \(", _w.Ok("--version"));

    [Theory]
    [InlineData("", "Usage: dotproof COMMAND")]
    [InlineData("frobnicate", "Unknown command frobnicate. Commands: keygen, record, verify,")]
    [InlineData("--verbose", "Unknown command --verbose.")]
    [InlineData("verify " + Trust + " --replay none @file.receipt.json --help", "--help takes no other arguments.")]
    public void Without_a_real_command_the_exit_code_is_2(string line, string message) => Fails(2, message, line);

    [Fact]
    public void Contracts_and_their_runs_are_checked()
    {
        var key = ReceiptFile.ReadSigningKey(File.ReadAllText(_w.In("keys/signing-key.json")));
        (PlanContract contract, SealedContractRun run, SealedReceipt receipt) = ContractTests.Example(key);
        File.WriteAllText(_w.In("c.contract.json"), ContractFile.Write(contract));
        File.WriteAllText(_w.In("tight.contract.json"), ContractFile.Write(contract with { Policy = contract.Policy with { MaxCostMicroUsd = 1 } }));
        File.WriteAllText(_w.In("other.contract.json"), ContractFile.Write(contract with { Name = "other" }));
        File.WriteAllText(_w.In("c.run.json"), ContractFile.WriteRun(run));
        File.WriteAllText(_w.In("stopped.run.json"), ContractFile.WriteRun(key.Seal(run.Run with { Calls = [.. run.Run.Calls.Take(2)] })));
        File.WriteAllText(_w.In("c.receipt.json"), ReceiptFile.Write(receipt));

        string report = _w.Ok("check-contract --verbose @c.contract.json");
        Assert.Contains("costs at most $0.012 (limit $0.02)", report);
        Assert.Contains("sends data up to internal (limit internal)", report);
        Assert.Contains("trusts these steps to lower sensitivity: review", report);
        Assert.Contains("step draft: draft, result personal", report);
        Fails(1, "the plan can cost $0.012; the policy's limit is $0.000001", "check-contract @c.contract.json @tight.contract.json");
        Fails(2, "at least one contract file", "check-contract");
        Fails(2, "Not a contract", "check-contract @c.run.json");

        string verify = $"verify-run {Trust} --contract @c.contract.json";
        string passed = _w.Ok($"{verify} --receipts @c.receipt.json @c.run.json");
        Assert.Contains("The run made all 5 call(s) of reply.", passed);
        Assert.Contains("No model was run", passed);
        Assert.Contains("The run stopped after 2 of 5 call(s)", _w.Ok($"{verify} @stopped.run.json"));
        Assert.Contains("every step was recomputed", _w.Ok($"verify {Trust} --synthetic @c.receipt.json"));
        Fails(1, "was not given", $"{verify} @c.run.json");
        Fails(1, "belong to no call", $"{verify} --receipts @c.receipt.json @stopped.run.json");
        Fails(1, "contract hash", $"verify-run {Trust} --contract @other.contract.json @c.run.json");
        Fails(1, "trusted key", $"verify-run --trust @other/public-key.json --contract @c.contract.json --receipts @c.receipt.json @c.run.json");
        Fails(1, "FAIL", $"{verify} @file.receipt.json");
        Fails(2, "exactly one run record", verify);
        Fails(2, "--contract is required", $"verify-run {Trust} @c.run.json");
    }

    [Fact]
    public void The_first_receipt_in_the_help_works()
    {
        _w.Ok("record --key @keys/signing-key.json --synthetic --prompt Once --out @first.receipt.json");
        Assert.Contains("every step was recomputed", _w.Ok($"verify {Trust} --synthetic @first.receipt.json"));
    }

    [Theory]
    [InlineData(Files)]
    [InlineData("--synthetic")]
    [InlineData(Tiles)]
    [InlineData(Tiles + " --memory 200k --tile-cache 1m")]
    public void Receipts_from_files_and_from_tiles_verify_either_way(string model)
    {
        Assert.Contains("All 2 receipt(s) verified: every step was recomputed.", _w.Ok($"verify {Trust} {model} @file.receipt.json @tiled.receipt.json"));
        Assert.Contains("only the chosen steps", _w.Ok($"verify {Trust} {model} --replay steps --at 0,-1 @file.receipt.json"));
        Assert.Contains("Spot check: steps ", _w.Ok($"verify {Trust} {model} --replay spot @file.receipt.json"));
    }

    [Fact]
    public void Recording_from_files_and_from_tiles_gives_the_same_chain() => Assert.Equal(
        ReceiptFile.Read(File.ReadAllText(_w.In("file.receipt.json"))).Chain.HeadHash(),
        ReceiptFile.Read(File.ReadAllText(_w.In("tiled.receipt.json"))).Chain.HeadHash());

    [Fact]
    public void A_prompt_from_tiles_is_read_with_the_models_tokenizer()
    {
        const string record = "record --key @keys/signing-key.json --steps 4 --prompt Once";
        string fromFiles = _w.Ok($"{record} {Files} --out @p1.receipt.json"), fromTiles = _w.Ok($"{record} {Tiles} --tokenizer @tok.bin --out @p2.receipt.json");
        string Head(string output) => Regex.Match(output, "head [0-9a-f]{64}").Value;
        Assert.NotEmpty(Head(fromFiles));
        Assert.Equal(Head(fromFiles), Head(fromTiles));
        Fails(2, "is not the tokenizer the manifest names", $"{record} {Tiles} --tokenizer @model.bin --out @p3.receipt.json");
    }

    [Fact]
    public void A_hugging_face_model_records_and_verifies_with_16_bit_activations()
    {
        const string model = "--model @model.safetensors --config @config.json --tokenizer @tokenizer.json";
        Assert.Contains("16-bit activations", _w.Ok($"record --key @keys/signing-key.json {model} --tokens 5,77 --steps 6 --out @hf.receipt.json"));
        _w.Ok($"verify {Trust} {model} @hf.receipt.json");
        Fails(1, "model files", $"verify {Trust} {Files} @hf.receipt.json");
    }

    [Theory]
    [InlineData("llama3", 500)]
    [InlineData("llama2", 1)]
    public void Other_tokenizers_put_their_start_token_before_the_prompt(string name, int start)
    {
        string model = $"--model @model.safetensors --config @config.json --tokenizer @{name}.json";
        _w.Ok($"record --key @keys/signing-key.json {model} --prompt word --steps 3 --out @{name}.receipt.json");
        _w.Ok($"verify {Trust} {model} @{name}.receipt.json");
        Assert.Equal(start, ReceiptFile.Read(File.ReadAllText(_w.In(name + ".receipt.json"))).Chain.Header.PromptTokens[0]);
        Fails(1, "model files", $"verify {Trust} --model @model.safetensors --config @config.json --tokenizer @tokenizer.json @{name}.receipt.json");
    }

    [Fact]
    public void A_hugging_face_model_in_shards_records_and_verifies()
    {
        const string rest = "--config @config.json --tokenizer @tokenizer.json", shards = "--model @model.safetensors.index.json " + rest;
        _w.Ok($"record --key @keys/signing-key.json {shards} --tokens 5,77 --steps 6 --out @sharded.receipt.json");
        _w.Ok($"verify {Trust} {shards} @sharded.receipt.json");
        // The same weights in one file are other files.
        Fails(1, "model files", $"verify {Trust} --model @model.safetensors {rest} @sharded.receipt.json");
        File.WriteAllText(_w.In("lost.index.json"), "{\"weight_map\":{\"a\":\"lost.safetensors\"}}");
        Fails(2, "lost.safetensors", $"verify {Trust} --model @lost.index.json {rest} @sharded.receipt.json");
    }

    [Theory]
    [InlineData("model.safetensors", "tokenizer", "")]
    [InlineData("model.safetensors", "llama3", "")]
    [InlineData("model.safetensors", "llama2", "")]
    [InlineData("model.safetensors", "tokenizer", " --activations 8")]
    [InlineData("model.safetensors.index.json", "tokenizer", "")]
    public void A_hugging_face_model_runs_the_same_from_tiles(string weights, string tokenizer, string activations)
    {
        string name = "hf-" + Path.GetRandomFileName(), files = $"--model @{weights} --config @config.json --tokenizer @{tokenizer}.json";
        string tiled = $"--manifest @{name}.manifest.json --tiles @{name}", key = "--key @keys/signing-key.json";
        _w.Ok($"tiles --out @{name} {files}{activations} --tile-bytes 1024 {key} --manifest @{name}.manifest.json");
        _w.Ok($"verify-manifest {Trust} --tiles @{name} @{name}.manifest.json");
        ModelManifest m = ManifestFile.Read(File.ReadAllText(_w.In(name + ".manifest.json"))).Manifest;
        Assert.Equal(activations == "" ? 16 : 8, m.Config.Settings.ActivationBits);
        Assert.Equal([0, 2], m.StopTokens); // from config.json

        long memory = BudgetPlanner.Plan(m, new RunShape(8, 6), new Budget(long.MaxValue)).MinimumBytes;
        string budget = $"--memory {memory}", run = $"{key} --prompt word --steps 6";
        string fromFiles = _w.Ok($"record {run} {files}{activations} --out @{name}.1.json");
        string fromTiles = _w.Ok($"record {run} {tiled} {budget} --tokenizer @{tokenizer}.json --out @{name}.2.json");
        // The same head, and the same text printed.
        string Result(string output) => Regex.Match(output, @"\d+ steps, stopped at.*(?=^Wrote )", RegexOptions.Singleline | RegexOptions.Multiline).Value;
        Assert.NotEmpty(Result(fromFiles));
        Assert.Equal(Result(fromFiles), Result(fromTiles));
        foreach (string model in new[] { files, $"{tiled} {budget}" }) _w.Ok($"verify {Trust} {model} @{name}.1.json @{name}.2.json");
        Fails(2, "is not the tokenizer the manifest names", $"record {run} {tiled} --tokenizer @tok.bin --out @x.json");
    }

    [Theory]
    [InlineData("trusted key", "--trust @other/public-key.json " + Files + " @file.receipt.json")]
    [InlineData("trusted key", "--trust @other/public-key.json --replay none @file.receipt.json")]
    [InlineData("the manifest is not trusted", "--trust @other/public-key.json " + Tiles + " @file.receipt.json")]
    [InlineData("read: ", Trust + " " + Files + " @changed.receipt.json")]
    [InlineData("1 of 2 receipt(s) FAILED", Trust + " " + Files + " @file.receipt.json @changed.receipt.json")]
    [InlineData("read: ", Trust + " --replay none @config.json")]
    [InlineData("can't replay within the budget", Trust + " " + Tiles + " --memory 1k @file.receipt.json")]
    [InlineData("no step fits", Trust + " " + Files + " --replay spot --spot-macs 1 @file.receipt.json")]
    public void A_failed_check_has_exit_code_1(string message, string arguments) => Fails(1, message, "verify " + arguments);

    [Fact]
    public void A_receipt_of_a_built_in_model_is_refused_with_another_model()
    {
        _w.Ok("record --key @keys/signing-key.json --synthetic --tokens 1,5 --steps 3 --out @builtin.receipt.json");
        const string model = "--model @model.safetensors --config @config.json --tokenizer @tokenizer.json";
        Fails(1, "model files", $"verify {Trust} {model} @builtin.receipt.json");
    }

    [Fact]
    public void A_damaged_tile_fails_the_manifest_and_the_receipt()
    {
        string damaged = Directory.CreateDirectory(_w.In("damaged")).FullName;
        foreach (string tile in Directory.GetFiles(_w.In("tiles"))) File.Copy(tile, Path.Combine(damaged, Path.GetFileName(tile)));
        string first = Directory.GetFiles(damaged)[0];
        byte[] bytes = File.ReadAllBytes(first);
        bytes[7] ^= 1;
        File.WriteAllBytes(first, bytes);
        _w.Ok($"verify-manifest {Trust} --tiles @tiles @manifest.json");
        Assert.Contains("signatures and layout only", _w.Ok($"verify-manifest {Trust} @manifest.json"));
        Fails(1, "FAIL", $"verify-manifest {Trust} --tiles @damaged @manifest.json");
        Fails(1, "FAIL", $"verify {Trust} --manifest @manifest.json --tiles @damaged @file.receipt.json");
        Fails(1, "FAIL", "verify-manifest --trust @other/public-key.json @manifest.json");
    }

    [Fact]
    public void Rotations_revocations_and_links_count_from_files_and_from_tiles()
    {
        _w.Ok("rotate --old-key @keys/signing-key.json --new-key @other/signing-key.json --out @rotation.json");
        _w.Ok($"record --key @other/signing-key.json {Files} --tokens 1,5 --steps 5 --out @next.receipt.json");
        _w.Ok("link --key @keys/signing-key.json --previous @file.receipt.json --next @next.receipt.json --out @link.json");
        string id = ReceiptFile.ReadPublicKey(File.ReadAllText(_w.In("other/public-key.json"))).KeyIdHex;
        _w.Ok($"revoke --key @keys/signing-key.json --revoke {id} --out @revocation.json");
        foreach (string model in new[] { Files, Tiles, "--replay none" })
        {
            string verify = $"verify {Trust} {model} --links @link.json";
            Assert.Contains("PASS receipt chain", _w.Ok($"{verify} --rotations @rotation.json @file.receipt.json @next.receipt.json"));
            Fails(1, "FAIL receipt chain", $"{verify} --rotations @rotation.json @next.receipt.json @file.receipt.json");
            Fails(1, "trusted key", $"{verify} @file.receipt.json @next.receipt.json");
            Fails(1, "trusted key", $"{verify} --rotations @rotation.json --revocations @revocation.json @file.receipt.json @next.receipt.json");
        }
    }

    [Fact]
    public void A_revocation_list_that_does_not_count_stops_the_command()
    {
        ReceiptSigningKey Key(string dir) => ReceiptFile.ReadSigningKey(File.ReadAllText(_w.In(dir + "/signing-key.json")));
        string dir = Directory.CreateDirectory(_w.In("revoking")).FullName;
        ReceiptSigningKey root = Key("keys"), middle = Key("other"), last = ReceiptSigningKey.Generate();
        void Write(string name, string text) => File.WriteAllText(Path.Combine(dir, name), text);
        Write("r1.json", ReceiptFile.WriteRotation(root.SealRotation(middle)));
        Write("r2.json", ReceiptFile.WriteRotation(middle.SealRotation(last)));
        SealedRevocation good = root.Seal(new KeyRevocation(root.PublicKey, [middle.PublicKey.KeyId]));
        byte[] signature = [.. good.Seal.Ed25519Signature];
        signature[5] ^= 1;
        Write("good.json", ReceiptFile.WriteRevocation(good));
        Write("broken.json", ReceiptFile.WriteRevocation(good with { Seal = good.Seal with { Ed25519Signature = signature } }));
        Write("stranger.json", ReceiptFile.WriteRevocation(middle.Seal(new KeyRevocation(middle.PublicKey, [middle.PublicKey.KeyId]))));
        Write("both.json", ReceiptFile.WriteRevocation(root.Seal(new KeyRevocation(root.PublicKey, [middle.PublicKey.KeyId, last.PublicKey.KeyId]))));
        Write("retired.json", ReceiptFile.WriteRevocation(root.Seal(new KeyRevocation(root.PublicKey, [root.PublicKey.KeyId]))));

        string trust = $"{Trust} --rotations @revoking/r1.json,@revoking/r2.json --revocations @revoking/";
        foreach (string command in new[] { "verify {0} --replay none @file.receipt.json", "verify-manifest {0} @manifest.json",
            $"record --key @keys/signing-key.json {Tiles} {{0}} --tokens 1 --steps 1 --out @revoking/never.json" })
        {
            Fails(1, "its seal is INVALID", string.Format(command, trust + "broken.json"));
            Fails(1, "can revoke keys", string.Format(command, trust + "stranger.json"));
            Fails(1, "its seal is INVALID", string.Format(command, trust + "good.json,@revoking/broken.json"));
        }
        Assert.False(File.Exists(Path.Combine(dir, "never.json")));

        // The root's own receipt still verifies, with a warning if a key is trusted only through the revoked one.
        const string rest = " --replay none @file.receipt.json";
        Assert.Contains($"Warning: key {last.PublicKey.KeyIdHex} is still trusted", _w.Ok($"verify {trust}good.json{rest}"));
        Assert.DoesNotContain("Warning", _w.Ok($"verify {trust}both.json{rest}"));
        Fails(1, "trusted key", $"verify {trust}retired.json{rest}");
        Assert.DoesNotContain("Warning", _w.Run($"verify {trust}retired.json{rest}").Out);
    }

    [Fact]
    public void Files_over_the_limit_are_not_read()
    {
        void Big(string name, long length) { using FileStream f = File.Create(_w.In(name)); f.SetLength(length); }
        Big("big.key.json", (16 << 20) + 1);
        Big("big.receipt.json", (128 << 20) + 1);
        Big("big.ots", (1 << 20) + 1);
        Fails(2, "too large: at most 16777216 bytes", "verify --trust @big.key.json --replay none @file.receipt.json");
        Fails(2, "too large: at most 1048576 bytes", "upgrade @big.ots");
        Fails(1, "too large: at most 134217728 bytes", $"verify {Trust} --replay none @big.receipt.json @file.receipt.json");
        Fails(1, "1 of 2 receipt(s) FAILED", $"verify {Trust} --replay none @big.receipt.json @file.receipt.json");
        Fails(1, "too large", $"verify-manifest {Trust} @big.receipt.json");
    }

    [Fact]
    public void The_stored_receipt_and_its_timestamp_verify()
    {
        const string stamps = "--timestamps @fixture.receipt.json.ots --blocks @fixture.blocks.txt";
        const string stamped = $"verify --trust @fixture.public-key.json --synthetic {stamps} @fixture.receipt.json";
        Assert.Contains("it existed by 2026-12-31 00:00 UTC", _w.Ok($"{stamped} --min-difficulty 0"));
        Fails(1, "FAIL timestamp", stamped);
        Fails(1, "none of the timestamps is for this file", $"verify {Trust} --replay none {stamps} @file.receipt.json");
    }

    private const string Vectors = "--model @q.safetensors --config @q-config.json --tokenizer @q-tokenizer.json";

    // A model shaped like Qwen3-Embedding: its tokenizer ends every text with token 0.
    private (QuantizedModel Model, HuggingFaceTokenizer Tokenizer) VectorModel()
    {
        JsonNode tokenizer = JsonNode.Parse(File.ReadAllText(_w.In("tokenizer.json")))!;
        tokenizer["post_processor"] = JsonNode.Parse("""
            {"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|endoftext|>","type_id":0}}],
             "pair":[],"special_tokens":{"<|endoftext|>":{"id":"<|endoftext|>","ids":[0],"tokens":["<|endoftext|>"]}}}
            """);
        File.WriteAllText(_w.In("q-tokenizer.json"), tokenizer.ToJsonString());
        File.WriteAllText(_w.In("q-config.json"), SyntheticQwen3.Config);
        File.WriteAllBytes(_w.In("q.safetensors"), SyntheticQwen3.ModelFile());
        return (SyntheticQwen3.Model, HuggingFaceTokenizer.Parse(File.ReadAllBytes(_w.In("q-tokenizer.json")), 512));
    }

    private List<(string Id, int Tokens, int[] Vector)> ReadVectors(string name) => [.. File.ReadLines(_w.In(name)).Select(line =>
    {
        using JsonDocument doc = JsonDocument.Parse(line);
        JsonElement r = doc.RootElement;
        return (r.GetProperty("id").GetString()!, r.GetProperty("tokens").GetInt32(), r.GetProperty("vector").EnumerateArray().Select(v => v.GetInt32()).ToArray());
    })];

    [Fact]
    public void Embed_writes_the_librarys_vectors_in_order()
    {
        (QuantizedModel model, HuggingFaceTokenizer tokenizer) = VectorModel();
        (string Id, string Text)[] texts = [("short", "word"), ("\u00e9 \"1\"", "a longer text\nwith two lines"), ("empty", ""), ("4", "one more"), ("5", "and the last")];
        // With a byte order mark, Windows line ends, an empty line and a field that means nothing here.
        File.WriteAllText(_w.In("t.jsonl"), "\uFEFF" + string.Join("\r\n\r\n", texts.Select(t => JsonSerializer.Serialize(new { id = t.Id, title = 3, text = t.Text }))));
        string report = _w.Ok($"embed {Vectors} --texts @t.jsonl --out @v1.jsonl");
        Assert.DoesNotContain("Warning", report);
        Assert.Contains(SyntheticQwen3.QuantizedSha256, report);
        byte[] file = File.ReadAllBytes(_w.In("v1.jsonl"));
        Assert.Contains($"5 vector(s) of 64 numbers, SHA-256 {Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(file))}", report);

        var embedder = new Embedder(model, 80);
        var vectors = ReadVectors("v1.jsonl");
        Assert.Equal(texts.Select(t => t.Id), vectors.Select(v => v.Id));
        foreach ((var text, var v) in texts.Zip(vectors))
        {
            int[] tokens = tokenizer.Encode(text.Text);
            Assert.Equal(tokens.Length, v.Tokens);
            Assert.Equal(embedder.Embed(tokens), v.Vector);
        }

        foreach (string how in new[] { "--threads 2", "--threads 12", "--path Scalar" })
        {
            _w.Ok($"embed {Vectors} --texts @t.jsonl {how} --force --out @v2.jsonl");
            Assert.Equal(file, File.ReadAllBytes(_w.In("v2.jsonl")));
        }
        _w.Ok($"embed {Vectors} --text word --threads 3 --out @v3.jsonl");
        (string id, _, int[] vector) = Assert.Single(ReadVectors("v3.jsonl"));
        Assert.Equal("text", id);
        Assert.Equal(vectors[0].Vector, vector);
        _w.Ok($"embed {Vectors} --text word --activations 8 --out @v4.jsonl");
        Assert.NotEqual(vector, ReadVectors("v4.jsonl")[0].Vector);
    }

    [Fact]
    public void Embed_cuts_a_long_text_only_when_told_and_keeps_its_end_token()
    {
        (QuantizedModel model, HuggingFaceTokenizer tokenizer) = VectorModel();
        string text = string.Concat(Enumerable.Repeat("7", 200)); // a digit is always a token of its own
        int[] tokens = tokenizer.Encode(text);
        Assert.Equal(201, tokens.Length);
        Fails(2, "Text text has 201 tokens; this model takes at most 80.", $"embed {Vectors} --text {text} --out @long.jsonl");
        Fails(2, "--max-tokens is at most 80", $"embed {Vectors} --text {text} --max-tokens 81 --out @long.jsonl");
        Fails(2, "--max-tokens must be more than 1", $"embed {Vectors} --text {text} --max-tokens 1 --out @long.jsonl");
        Assert.False(File.Exists(_w.In("long.jsonl")));
        Assert.Contains("1 text(s) cut to 10", _w.Ok($"embed {Vectors} --text {text} --max-tokens 10 --out @long.jsonl"));
        (_, int count, int[] vector) = Assert.Single(ReadVectors("long.jsonl"));
        Assert.Equal(10, count);
        Assert.Equal(new Embedder(model, 10).Embed([.. tokens[..9], 0]), vector);
    }

    [Fact]
    public void Embed_warns_when_the_tokenizer_ends_texts_with_nothing()
    {
        Assert.Contains("Warning: this tokenizer adds no token", _w.Ok("embed --synthetic --text --help --out @plain.jsonl"));
        const string model = "--model @model.safetensors --config @config.json --tokenizer @tokenizer.json";
        File.WriteAllText(_w.In("nothing.jsonl"), "{\"id\":\"n\",\"text\":\"\"}");
        Fails(2, "Text n is empty", $"embed {model} --texts @nothing.jsonl --out @x.json");
    }

    [Theory]
    [InlineData("{\"id\":\"a\",\"text\":\"b\"}\n{\"id\":\"a\",\"text\":\"c\"}", "line 2: its id is used twice")]
    [InlineData("\n{\"id\":1,\"text\":\"b\"}", "line 2: it must be a JSON object")]
    [InlineData("{\"id\":\"a\"}", "\"text\" is missing")]
    [InlineData("[]", "line 1: it must be a JSON object")]
    [InlineData("{\"id\":\"a\",", "line 1: this is not a JSON object")]
    [InlineData("{\"id\":\"a\",\"text\":\"b\",\"text\":\"c\"}", "line 1: this is not a JSON object")]
    [InlineData("{\"id\":\"a\",\"text\":\"\\ud800\"}", "line 1: a string isn't valid Unicode")]
    [InlineData("{\"id\":\"a\",\"text\":\"\u00ff\"}", "line 1: a string isn't valid Unicode")] // written as Latin-1, so not as UTF-8
    [InlineData("\n \n", "has no texts")]
    public void Embed_refuses_a_broken_file_of_texts(string content, string message)
    {
        string name = Path.GetRandomFileName();
        File.WriteAllText(_w.In(name), content, System.Text.Encoding.Latin1);
        Fails(2, message, $"embed --synthetic --texts @{name} --out @x.json");
        Assert.False(File.Exists(_w.In("x.json")));
    }

    [Fact]
    public void Embed_overwrites_a_file_only_with_force()
    {
        File.WriteAllText(_w.In("old.jsonl"), "old");
        Fails(2, "already exists; add --force", "embed --synthetic --text Hi --out @old.jsonl");
        Assert.Equal("old", File.ReadAllText(_w.In("old.jsonl")));
        _w.Ok("embed --synthetic --text Hi --out @old.jsonl --force");
        Assert.Single(ReadVectors("old.jsonl"));
    }

    private const string VerifyVectors = "verify-vectors " + Trust + " ";

    // Five texts in a folder of their own, with their vectors and the receipt, and the options that name the model and the texts.
    private string SealedVectors(string dir, string options = "")
    {
        VectorModel();
        Directory.CreateDirectory(_w.In(dir));
        File.WriteAllLines(_w.In(dir + "/t.jsonl"), new[] { "word", "a longer text\nwith two lines", "", new string('7', 60), "the last" }.Select((t, i) => JsonSerializer.Serialize(new { id = $"t{i}", text = t })));
        string output = _w.Ok($"embed {Vectors} --texts @{dir}/t.jsonl {options} --out @{dir}/v.jsonl --key @keys/signing-key.json --receipt @{dir}/r.json");
        Assert.Contains($"Wrote {_w.In(dir + "/r.json")}, sealed by ", output);
        return $"{Vectors} --texts @{dir}/t.jsonl";
    }

    [Theory]
    [InlineData("")]
    [InlineData("--max-tokens 10")]
    [InlineData("--activations 8")]
    public void Vectors_with_a_receipt_verify_in_every_mode(string options)
    {
        string dir = "sealed" + options.Replace("-", "").Replace(" ", ""), model = SealedVectors(dir, options), files = $"--vectors @{dir}/v.jsonl @{dir}/r.json";
        // The receipt changes nothing in the vectors.
        _w.Ok($"embed {model} {options} --out @{dir}/plain.jsonl");
        Assert.Equal(File.ReadAllBytes(_w.In(dir + "/plain.jsonl")), File.ReadAllBytes(_w.In(dir + "/v.jsonl")));

        Assert.Contains("All 5 vector(s) are the ones in the receipt. Every one was recomputed.", _w.Ok($"{VerifyVectors}{model} {files}"));
        Assert.Contains("Every one was recomputed.", _w.Ok($"{VerifyVectors}{model} --path Scalar --threads 3 --replay full {files}"));
        string spot = _w.Ok($"{VerifyVectors}{model} --replay spot --spot-texts 2 --spot-seed 5 --verbose {files}");
        Assert.Contains("Recomputed 2 of them.", spot);
        Assert.Contains("ok   replay: 2 of 5 vectors recomputed", spot);
        Assert.Contains("Every one was recomputed.", _w.Ok($"{VerifyVectors}{model} --replay spot {files}")); // 20 by default
        Assert.Contains("None was recomputed, and the texts were not checked.", _w.Ok($"{VerifyVectors}--replay none {files}"));
        string none = _w.Ok($"{VerifyVectors}--replay none --texts @{dir}/t.jsonl {files}");
        Assert.Contains("None was recomputed.", none);
        Assert.DoesNotContain("not checked", none);
    }

    [Fact]
    public void A_single_text_and_the_built_in_model_can_have_a_receipt()
    {
        _w.Ok("embed --synthetic --text Hi --out @one.jsonl --key @keys/signing-key.json --receipt @one.json");
        _w.Ok($"{VerifyVectors}--synthetic --text Hi --vectors @one.jsonl @one.json");
        Fails(1, "texts: text 1 differs from the receipt's", $"{VerifyVectors}--synthetic --text Ho --vectors @one.jsonl @one.json");
    }

    [Fact]
    public void Files_that_are_not_the_receipts_fail_with_exit_code_1()
    {
        string model = SealedVectors("changed");
        string[] vectors = File.ReadAllLines(_w.In("changed/v.jsonl")), texts = File.ReadAllLines(_w.In("changed/t.jsonl"));
        string Write(string name, IEnumerable<string> lines) { File.WriteAllLines(_w.In("changed/" + name), lines); return "@changed/" + name; }
        void Wrong(string message, string vectorFile, string options) => Fails(1, message, $"{VerifyVectors}{options} --vectors {vectorFile} @changed/r.json");

        string number = Write("number.jsonl", vectors.Select((l, i) => i == 3 ? Regex.Replace(l, @"(\d)\]", m => $"{(m.Groups[1].Value[0] - '0' + 1) % 10}]") : l));
        foreach (string mode in new[] { model, model + " --replay spot --spot-texts 1", "--replay none" })
        {
            Wrong("vectors: vector 4 differs from the receipt's", number, mode);
            Wrong("there are 4 vectors; the receipt has 5", Write("short.jsonl", vectors[..4]), mode);
            Wrong("there are more vectors than the 5", Write("long.jsonl", [.. vectors, vectors[0]]), mode);
            Wrong("vector 1 has another id", Write("order.jsonl", vectors.Reverse()), mode);
        }
        Write("t2.jsonl", texts.Select(t => t.Replace("the last", "the least")));
        Wrong("texts: text 5 differs from the receipt's", "@changed/v.jsonl", $"{Vectors} --texts @changed/t2.jsonl");
        Wrong("texts: text 5 differs from the receipt's", "@changed/v.jsonl", "--replay none --texts @changed/t2.jsonl");
        Fails(1, "trusted key", $"verify-vectors --trust @other/public-key.json --replay none --vectors @changed/v.jsonl @changed/r.json");

        // Another model, and the same one with another tokenizer.
        Wrong("model files: the checkpoint or tokenizer given differs", "@changed/v.jsonl", "--synthetic --texts @changed/t.jsonl");
        Wrong("model files: the checkpoint or tokenizer given differs", "@changed/v.jsonl", model.Replace("@q-tokenizer.json", "@tokenizer.json"));
        // The right files with another config, which decides the settings.
        File.WriteAllText(_w.In("changed/config.json"), SyntheticQwen3.Config.Replace("\"rope_theta\": 1000000", "\"rope_theta\": 10000"));
        Wrong("model settings", "@changed/v.jsonl", model.Replace("@q-config.json", "@changed/config.json"));

        // Receipts that are damaged, of another kind, or too large.
        string receipt = File.ReadAllText(_w.In("changed/r.json"));
        File.WriteAllText(_w.In("changed/r2.json"), receipt.Replace("\"id\": \"t0\"", "\"id\": \"t9\""));
        Fails(1, "read: The stored receipt_sha256 differs", $"{VerifyVectors}--replay none --vectors @changed/v.jsonl @changed/r2.json");
        Fails(1, "FAIL", $"{VerifyVectors}--replay none --vectors @changed/v.jsonl @file.receipt.json");
        Fails(1, "FAIL", $"verify {Trust} --replay none @changed/r.json");
        Fails(2, "nothere.jsonl", $"{VerifyVectors}--replay none --vectors @nothere.jsonl @changed/r.json");
        Fails(2, "nothere.json", $"{VerifyVectors}--replay none --vectors @changed/v.jsonl @nothere.json");
        using (FileStream f = File.Create(_w.In("changed/big.json"))) f.SetLength((128 << 20) + 1);
        Fails(1, "too large: at most 134217728 bytes", $"{VerifyVectors}--replay none --vectors @changed/v.jsonl @changed/big.json");
    }

    [Fact]
    public void A_signer_who_lies_about_a_vector_is_caught_by_a_replay_only()
    {
        string model = SealedVectors("lie");
        ReceiptSigningKey key = ReceiptFile.ReadSigningKey(File.ReadAllText(_w.In("keys/signing-key.json")));
        VectorReceipt honest = VectorReceiptFile.Read(File.ReadAllText(_w.In("lie/r.json"))).Receipt;
        (string id, int tokens, int[] vector) = ReadVectors("lie/v.jsonl")[1];
        vector[0]++;
        string[] lines = File.ReadAllLines(_w.In("lie/v.jsonl"));
        lines[1] = JsonSerializer.Serialize(new { id, tokens, vector });
        File.WriteAllLines(_w.In("lie/v.jsonl"), lines);
        void Seal(Func<VectorEntry, VectorEntry> change, int maxTokens = 0) => File.WriteAllText(_w.In("lie/r.json"), VectorReceiptFile.Write(key.Seal(
            honest with { MaxTokens = maxTokens, Texts = [.. honest.Texts.Select((e, i) => i == 1 ? change(e with { VectorSha256 = VectorReceiptFormat.NumbersSha256(vector) }) : e)] })));
        const string files = "--vectors @lie/v.jsonl @lie/r.json";
        Seal(e => e);
        _w.Ok($"{VerifyVectors}--replay none --texts @lie/t.jsonl {files}");
        Fails(1, "replay: 1 of 5 recomputed vector(s) differ from the receipt's; the first is vector 2", $"{VerifyVectors}{model} {files}");
        Seal(e => e with { TokensSha256 = new byte[32] });
        Fails(1, "tokens: text 2 gives other tokens than the receipt's", $"{VerifyVectors}{model} {files}");
        // A limit that the text of 61 tokens wasn't cut to can't even be sealed; one that cut nothing away can, and changes nothing.
        Seal(e => e, maxTokens: 61);
        Fails(1, "the first is vector 2", $"{VerifyVectors}{model} {files}");
    }

    [Theory]
    [InlineData("{\"id\":\"text\",\"tokens\":4,\"vector\":[1],\"text\":\"Hi\"}", "line 1: it must be a JSON object with \"id\", \"tokens\" and \"vector\"")]
    [InlineData("{\"id\":\"text\",\"vector\":[1]}", "line 1: it must be")]
    [InlineData("{\"id\":\"text\",\"tokens\":4,\"vectors\":[1]}", "line 1: it must be")]
    [InlineData("{\"id\":\"text\",\"tokens\":4,\"vector\":[1.5]}", "line 1: it must be")]
    [InlineData("{\"id\":\"text\",\"tokens\":4,\"vector\":[2147483648]}", "line 1: it must be")]
    [InlineData("{\"id\":\"text\",\"tokens\":4,\"vector\":[\"1\"]}", "line 1: it must be")]
    [InlineData("{\"id\":\"text\",\"tokens\":\"4\",\"vector\":[1]}", "line 1: it must be")]
    [InlineData("{\"id\":7,\"tokens\":4,\"vector\":[1]}", "line 1: it must be")]
    [InlineData("\n[]", "line 2: it must be")]
    [InlineData("{\"id\":\"text\",\"tokens\":4,\"vector\":[1],\"vector\":[2]}", "line 1: this is not a JSON object on one line")]
    [InlineData("{\"id\":\"text\",\"tokens\":4,", "line 1: this is not a JSON object on one line")]
    [InlineData("{\"id\":\"\\ud800\",\"tokens\":4,\"vector\":[1]}", "line 1: a string isn't valid Unicode")]
    [InlineData("", "there are 0 vectors; the receipt has 1")]
    public void A_broken_file_of_vectors_fails(string content, string message)
    {
        string name = Path.GetRandomFileName();
        _w.Ok($"embed --synthetic --text Hi --out @{name}.jsonl --key @keys/signing-key.json --receipt @{name}.json");
        File.WriteAllText(_w.In(name), content);
        Fails(1, message, $"{VerifyVectors}--replay none --vectors @{name} @{name}.json");
    }

    [Fact]
    public void Vectors_may_be_spaced_differently_but_not_hold_a_line_without_end()
    {
        const string check = VerifyVectors + "--replay none --vectors @spaced.jsonl @spaced.json";
        _w.Ok("embed --synthetic --text Hi --out @spaced.jsonl --key @keys/signing-key.json --receipt @spaced.json");
        string line = File.ReadAllText(_w.In("spaced.jsonl")).TrimEnd();
        // A byte order mark, Windows line ends, empty lines, other spacing and no line end at the end.
        File.WriteAllText(_w.In("spaced.jsonl"), "\uFEFF\r\n \r\n" + line.Replace(",", " , ") + "\r\n\r\n\t");
        _w.Ok(check);
        File.WriteAllText(_w.In("spaced.jsonl"), "\uFEFF" + line);
        _w.Ok(check);
        using (FileStream f = File.Create(_w.In("spaced.jsonl"))) f.SetLength((16 << 20) + 1);
        Fails(1, "line 1: it is too long", check);
    }

    [Fact]
    public void A_receipt_for_vectors_can_have_a_timestamp()
    {
        const string check = VerifyVectors + "--replay none --vectors @dated.jsonl --timestamps @dated.json.ots --blocks @dated.txt @dated.json";
        _w.Ok("embed --synthetic --text Hi --out @dated.jsonl --key @keys/signing-key.json --receipt @dated.json");
        // A block made here, at the lowest difficulty, with the receipt's hash where its transactions' would be.
        byte[] hash = System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(_w.In("dated.json"))), header = new byte[BitcoinHeader.Size];
        hash.CopyTo(header, 36);
        BitConverter.GetBytes(1798675200).CopyTo(header, 68); // 2026-12-31 00:00 UTC
        BitConverter.GetBytes(0x207fffff).CopyTo(header, 72);
        while (!new BitcoinHeader(header).HasWork(0)) header[76]++;
        var root = new OtsNode(hash);
        root.Add(OtsAttestation.Bitcoin(1000));
        File.WriteAllBytes(_w.In("dated.json.ots"), new OtsProof(root).ToArray());
        File.WriteAllText(_w.In("dated.txt"), $"1000 {Convert.ToHexStringLower(header)}\n");
        Assert.Contains("it existed by 2026-12-31 00:00 UTC", _w.Ok(check.Replace("--blocks", "--min-difficulty 0 --blocks")));
        Fails(1, "The vectors passed, but 1 timestamp check(s) FAILED", check);
    }

    [Fact]
    public void Neither_file_of_vectors_and_receipt_is_overwritten_without_force()
    {
        const string embed = "embed --synthetic --text Hi --key @keys/signing-key.json ";
        File.WriteAllText(_w.In("kept.json"), "old");
        Fails(2, "kept.json already exists", embed + "--out @new.jsonl --receipt @kept.json");
        Fails(2, "kept.json already exists", embed + "--out @kept.json --receipt @new.jsonl");
        Fails(2, "--out and --receipt name the same file", embed + "--out @new.jsonl --receipt @keys/../new.jsonl");
        Fails(2, "--out and --receipt name the same file", embed + "--out @kept.json --receipt @kept.json --force");
        Fails(2, "missing.json", embed.Replace("signing-key", "missing") + "--out @new.jsonl --receipt @new.json");
        Assert.Equal("old", File.ReadAllText(_w.In("kept.json")));
        Assert.False(File.Exists(_w.In("new.jsonl")));
        _w.Ok(embed + "--out @new.jsonl --receipt @kept.json --force");
        _w.Ok(VerifyVectors + "--synthetic --text Hi --vectors @new.jsonl @kept.json");
    }

    /// <summary>Each command that writes a file, without the file.</summary>
    public static TheoryData<string> Writers => new(
        "rotate --old-key @keys/signing-key.json --new-key @other/signing-key.json --out ",
        $"revoke --key @keys/signing-key.json --revoke {new string('a', 64)} --out ",
        "link --key @keys/signing-key.json --previous @file.receipt.json --next @tiled.receipt.json --out ",
        $"record --key @keys/signing-key.json {Files} --tokens 1,5 --steps 2 --out ",
        $"record --key @keys/signing-key.json {Tiles} --tokens 1,5 --steps 2 --out ",
        "tiles --out @again --synthetic --tile-bytes 1024 --key @keys/signing-key.json --manifest ");

    [Theory]
    [MemberData(nameof(Writers))]
    public void An_existing_file_is_overwritten_only_with_force(string command)
    {
        string dir = Directory.CreateDirectory(_w.In(Path.GetRandomFileName())).FullName, file = Path.Combine(dir, "x.json");
        command = command.Replace("@again", Path.Combine(dir, "tiles"));
        _w.Ok(command + file);
        File.WriteAllText(file, "old");
        string[] before = Directory.GetFileSystemEntries(dir, "*", SearchOption.AllDirectories);

        Fails(2, $"{file} already exists; add --force to overwrite it.", command + file);
        // It is refused before anything is read or written: the keys named here don't exist.
        Fails(2, "already exists", command.Replace("signing-key.json", "missing.json").Replace(Path.Combine(dir, "tiles"), Path.Combine(dir, "never")) + file);
        Assert.Equal("old", File.ReadAllText(file));
        Assert.Equal(before.Order(), Directory.GetFileSystemEntries(dir, "*", SearchOption.AllDirectories).Order());

        _w.Ok($"{command}{file} --force");
        Assert.Contains("\"format\"", File.ReadAllText(file));
        Assert.Equal(before.Order(), Directory.GetFileSystemEntries(dir, "*", SearchOption.AllDirectories).Order()); // no .part file is left
        _w.Ok($"{command}{Path.Combine(dir, "y.json")} --force"); // nothing to overwrite
        Fails(2, "is a directory", $"{command}{dir} --force");
    }

    [Fact]
    public void Force_keeps_a_symbolic_link_and_the_files_permissions()
    {
        if (OperatingSystem.IsWindows()) return; // links need a privilege there
        const string rotate = "rotate --old-key @keys/signing-key.json --new-key @other/signing-key.json --out ";
        string file = _w.In("private.json"), link = _w.In("to-private.json"), dangling = _w.In("to-nothing.json");
        File.WriteAllText(file, "old");
        File.SetUnixFileMode(file, UnixFileMode.UserRead | UnixFileMode.UserWrite);
        File.CreateSymbolicLink(link, file);
        File.CreateSymbolicLink(dangling, _w.In("nothing.json"));
        Fails(2, "already exists", rotate + link);
        Fails(2, "already exists", rotate + dangling);
        Assert.Equal("old", File.ReadAllText(file));
        _w.Ok($"{rotate}{link} --force");
        Assert.Equal(file, new FileInfo(link).LinkTarget);
        Assert.Contains("\"format\"", File.ReadAllText(file));
        Assert.Equal(UnixFileMode.UserRead | UnixFileMode.UserWrite, File.GetUnixFileMode(file));
        _w.Ok($"{rotate}{dangling} --force");
        Assert.True(File.Exists(_w.In("nothing.json")));
    }

    // tests/tool-test.sh has the case of a link in the current directory, which these tests can't change.
    [Fact]
    public void Force_writes_where_a_relative_symbolic_link_leads()
    {
        if (OperatingSystem.IsWindows()) return; // links need a privilege there
        const string rotate = "rotate --old-key @keys/signing-key.json --new-key @other/signing-key.json --force --out ";
        // near/door is a link to far/away/room, so near/door/out.json -> ../real.json means far/away/real.json, not near/real.json.
        string root = Directory.CreateDirectory(_w.In("links")).FullName, room = Path.Combine(root, "far", "away", "room");
        Directory.CreateDirectory(room);
        string near = Directory.CreateDirectory(Path.Combine(root, "near")).FullName, door = Path.Combine(near, "door");
        string real = Path.Combine(root, "far", "away", "real.json"), wrong = Path.Combine(near, "real.json");
        Directory.CreateSymbolicLink(door, "../far/away/room");
        File.CreateSymbolicLink(Path.Combine(room, "out.json"), "second.json");
        File.CreateSymbolicLink(Path.Combine(room, "second.json"), "../real.json");
        foreach (string old in new[] { "old", "" })
        {
            File.WriteAllText(real, old);
            File.WriteAllText(wrong, "precious");
            _w.Ok(rotate + Path.Combine(door, "out.json"));
            Assert.Contains("\"format\"", File.ReadAllText(real));
            Assert.Equal("precious", File.ReadAllText(wrong));
        }
        Assert.Equal("second.json", new FileInfo(Path.Combine(room, "out.json")).LinkTarget);
        Assert.Equal("../real.json", new FileInfo(Path.Combine(room, "second.json")).LinkTarget);

        string loop = Path.Combine(root, "loop.json");
        File.CreateSymbolicLink(loop, "loop.json");
        Fails(2, "too many symbolic links", rotate + loop);
    }

    [Fact]
    public void A_directory_of_tiles_can_be_used_again()
    {
        _w.Ok("tiles --out @reused --synthetic --tile-bytes 1024");
        _w.Ok("tiles --out @reused --synthetic --tile-bytes 1024 --key @keys/signing-key.json --manifest @reused.json");
        _w.Ok("verify-manifest --trust @keys/public-key.json --tiles @reused @reused.json");
    }

    [Fact]
    public void An_encrypted_key_needs_its_password()
    {
        const string variable = "DOTPROOF_TOOL_TEST_PASSWORD";
        string record = $"record --key @locked/signing-key.json {Files} --tokens 1 --steps 1 --out @locked.receipt.json --force";
        Environment.SetEnvironmentVariable(variable, "correct horse");
        _w.Ok($"keygen --out @locked --password-env {variable}");
        _w.Ok($"{record} --password-env {variable}");
        Fails(2, "encrypted", record);
        Environment.SetEnvironmentVariable(variable, "wrong");
        Fails(2, "error:", $"{record} --password-env {variable}");
        Environment.SetEnvironmentVariable(variable, null);
        Fails(2, "not set or is empty", $"{record} --password-env {variable}");
    }

    [Fact]
    public void Plan_says_whether_a_run_fits()
    {
        _w.Ok("plan --manifest @manifest.json --prompt-tokens 3 --steps 12 --memory 1g");
        Fails(1, "Does not fit", "plan --manifest @manifest.json --prompt-tokens 3 --steps 12 --memory 1k");
        Fails(1, "Does not fit", $"record --key @keys/signing-key.json {Tiles} --memory 1k --tokens 1 --out @never.receipt.json");
        Assert.False(File.Exists(_w.In("never.receipt.json")));
    }

    [Theory]
    // One model, no more and no less.
    [InlineData("No model is given.", "verify " + Trust + " @file.receipt.json")]
    [InlineData("--model and --synthetic can't be used together", "verify " + Trust + " --synthetic " + Files + " @file.receipt.json")]
    [InlineData("--model and --manifest can't be used together", "verify " + Trust + " " + Files + " " + Tiles + " @file.receipt.json")]
    [InlineData("--tokenizer is required", "verify " + Trust + " --model @model.bin @file.receipt.json")]
    [InlineData("--tiles is required", "verify " + Trust + " --manifest @manifest.json @file.receipt.json")]
    [InlineData("--config needs --model", "verify " + Trust + " --synthetic --config @config.json @file.receipt.json")]
    [InlineData("--tokenizer needs --model", "verify " + Trust + " " + Tiles + " --tokenizer @tok.bin @file.receipt.json")]
    // Options that would have no effect.
    [InlineData("--memory needs --manifest", "verify " + Trust + " " + Files + " --memory 1g @file.receipt.json")]
    [InlineData("--tiles needs --manifest", "verify " + Trust + " " + Files + " --tiles @tiles @file.receipt.json")]
    [InlineData("--model needs a replay", "verify " + Trust + " --replay none " + Files + " @file.receipt.json")]
    [InlineData("--threads needs a replay", "verify " + Trust + " --replay none --threads 2 @file.receipt.json")]
    [InlineData("--at needs --replay steps", "verify " + Trust + " " + Files + " --at 0 @file.receipt.json")]
    [InlineData("--spot-macs needs --replay spot", "verify " + Trust + " " + Files + " --spot-macs 9 @file.receipt.json")]
    [InlineData("--blocks needs --timestamps", "verify " + Trust + " --replay none --blocks @b.txt @file.receipt.json")]
    [InlineData("--timestamps needs --blocks", "verify " + Trust + " --replay none --timestamps @x.ots @file.receipt.json")]
    [InlineData("--trust needs --manifest", "record --key @keys/signing-key.json --out @x.json --synthetic --tokens 1 " + Trust)]
    [InlineData("--rotations needs --manifest", "record --key @keys/signing-key.json --out @x.json --synthetic --tokens 1 --rotations @r.json")]
    [InlineData("--tokenizer needs --model or --manifest", "record --key @keys/signing-key.json --out @x.json --synthetic --tokens 1 --tokenizer @tok.bin")]
    [InlineData("--activations can't be used with --manifest", "record --key @keys/signing-key.json --out @x.json " + Tiles + " --tokens 1 --activations 16")]
    [InlineData("--prompt and --tokens can't be used together", "record --key @keys/signing-key.json --out @x.json --synthetic --tokens 1 --prompt Hi")]
    [InlineData("--stop-tokens and --no-stop-at-bos can't be used together", "record --key @keys/signing-key.json --out @x.json --synthetic --tokens 1 --stop-tokens 2 --no-stop-at-bos")]
    [InlineData("--seed needs --temperature-q16", "record --key @keys/signing-key.json --out @x.json --synthetic --tokens 1 --seed 7")]
    [InlineData("--temperature-q16 above 0 needs --seed", "record --key @keys/signing-key.json --out @x.json --synthetic --tokens 1 --temperature-q16 65536")]
    [InlineData("--manifest needs --key", "tiles --out @t2 --synthetic --manifest @m2.json")]
    [InlineData("--key needs --manifest", "tiles --out @t2 --synthetic --key @keys/signing-key.json")]
    [InlineData("--config needs --model", "tiles --out @t2 --synthetic --config @config.json")]
    [InlineData("--tokenizer is required", "tiles --out @t2 --model @model.safetensors --config @config.json")]
    [InlineData("--activations is 8 or 16", "tiles --out @t2 --synthetic --activations 4")]
    [InlineData("--force needs --manifest", "tiles --out @t2 --synthetic --force")]
    [InlineData("No model is given. Choose one with --model or --synthetic.", "embed --text Hi --out @x.json")]
    [InlineData("--config is required", "embed --model @model.bin --tokenizer @tok.bin --text Hi --out @x.json")]
    [InlineData("--tokenizer needs --model", "embed --synthetic --tokenizer @tok.bin --text Hi --out @x.json")]
    [InlineData("A text is needed", "embed --synthetic --out @x.json")]
    [InlineData("--texts and --text can't be used together", "embed --synthetic --text Hi --texts @t.jsonl --out @x.json")]
    [InlineData("--max-tokens is from 1", "embed --synthetic --text Hi --max-tokens 0 --out @x.json")]
    [InlineData("--key needs --receipt", "embed --synthetic --text Hi --out @x.json --key @keys/signing-key.json")]
    [InlineData("--password-env needs --receipt", "embed --synthetic --text Hi --out @x.json --password-env X")]
    [InlineData("--key is required", "embed --synthetic --text Hi --out @x.json --receipt @y.json")]
    [InlineData("takes one receipt file", "verify-vectors " + Trust + " --replay none --vectors @v.jsonl")]
    [InlineData("takes one receipt file", "verify-vectors " + Trust + " --replay none --vectors @v.jsonl @r.json @r2.json")]
    [InlineData("--trust is required", "verify-vectors --replay none --vectors @v.jsonl @r.json")]
    [InlineData("--vectors is required", "verify-vectors " + Trust + " --replay none @r.json")]
    [InlineData("or check only the signatures and the files with --replay none", "verify-vectors " + Trust + " --text Hi --vectors @v.jsonl @r.json")]
    [InlineData("A replay needs the texts", "verify-vectors " + Trust + " --synthetic --vectors @v.jsonl @r.json")]
    [InlineData("--config is required", "verify-vectors " + Trust + " " + Files + " --text Hi --vectors @v.jsonl @r.json")]
    [InlineData("--texts and --text can't be used together", "verify-vectors " + Trust + " --replay none --text Hi --texts @t.jsonl --vectors @v.jsonl @r.json")]
    [InlineData("--synthetic needs a replay", "verify-vectors " + Trust + " --replay none --synthetic --vectors @v.jsonl @r.json")]
    [InlineData("--threads needs a replay", "verify-vectors " + Trust + " --replay none --threads 2 --vectors @v.jsonl @r.json")]
    [InlineData("--spot-texts needs --replay spot", "verify-vectors " + Trust + " --synthetic --text Hi --spot-texts 3 --vectors @v.jsonl @r.json")]
    [InlineData("--spot-texts is from 1", "verify-vectors " + Trust + " --synthetic --text Hi --replay spot --spot-texts 0 --vectors @v.jsonl @r.json")]
    [InlineData("--replay is full, spot or none", "verify-vectors " + Trust + " --replay steps --vectors @v.jsonl @r.json")]
    [InlineData("--timestamps needs --blocks", "verify-vectors " + Trust + " --replay none --timestamps @x.ots --vectors @v.jsonl @r.json")]
    [InlineData("Unknown option --activations for verify-vectors", "verify-vectors " + Trust + " --activations 8 --vectors @v.jsonl @r.json")]
    [InlineData("Unknown option --manifest for embed", "embed --text Hi --out @x.json " + Tiles)]
    [InlineData("Unknown option --force for keygen", "keygen --out @keys --force")]
    [InlineData("Unknown option --force for stamp", "stamp --force @file.receipt.json")]
    [InlineData("Unknown option --force for upgrade", "upgrade --force @file.receipt.json")]
    [InlineData("Unknown option --force for verify", "verify " + Trust + " --replay none --force @file.receipt.json")]
    [InlineData("--tile-cache needs --tiles", "verify-manifest " + Trust + " --tile-cache 1m @manifest.json")]
    [InlineData("--download-dir needs --tiles", "verify-manifest " + Trust + " --download-dir @d @manifest.json")]
    [InlineData("--download-dir needs --tiles with an https address", "verify-manifest " + Trust + " --tiles @tiles --download-dir @d @manifest.json")]
    [InlineData("--download-dir needs --manifest", "record --key @keys/signing-key.json --out @x.json --synthetic --tokens 1 --download-dir @d")]
    [InlineData("--download-dir needs a replay", "verify " + Trust + " --replay none --download-dir @d @file.receipt.json")]
    [InlineData("is not a directory or an https address", "verify-manifest " + Trust + " --tiles http://example.org/tiles @manifest.json")]
    [InlineData("is not a directory or an https address", "verify-manifest " + Trust + " --tiles file:///tiles @manifest.json")]
    [InlineData("--tokens and --prompt-tokens can't be used together", "plan --manifest @manifest.json --memory 1g --tokens 1 --prompt-tokens 2")]
    // Values that make no sense.
    [InlineData("--replay is full, spot, steps or none", "verify " + Trust + " --replay some @file.receipt.json")]
    [InlineData("--threads is from 1", "verify " + Trust + " " + Files + " --threads 0 @file.receipt.json")]
    [InlineData("--at takes whole numbers", "verify " + Trust + " " + Files + " --replay steps --at first @file.receipt.json")]
    [InlineData("--memory is a number of bytes", "verify " + Trust + " " + Tiles + " --memory lots @file.receipt.json")]
    [InlineData("Path Fast is not supported here", "verify " + Trust + " " + Files + " --path Fast @file.receipt.json")]
    [InlineData("--steps is a whole number", "record --key @keys/signing-key.json --out @x.json --synthetic --tokens 1 --steps many")]
    // Files that aren't there or aren't what they should be.
    [InlineData("Download both from https://huggingface.co/", "verify " + Trust + " --model-dir @nowhere @file.receipt.json")]
    [InlineData("nothere.json", "verify " + Trust + " --replay none @nothere.json")]
    [InlineData("config.json: ", "verify --trust @config.json --replay none @file.receipt.json")]
    [InlineData("already has a key", "keygen --out @keys")]
    public void A_command_that_makes_no_sense_has_exit_code_2(string message, string line)
    {
        Fails(2, message, line);
        Assert.False(File.Exists(_w.In("x.json")));
    }
}
