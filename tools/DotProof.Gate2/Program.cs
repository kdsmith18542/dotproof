using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using DotProof.Kernels;
using DotProof.Model;
using DotProof.Model.Conformance;
using DotProof.Tools;

// Gate 2 runner: one small model end to end. First checks the built-in synthetic model against its pinned hashes
// on every CPU path, then runs every Gate 2 case of the real model on every path this machine supports, checks
// that all paths, threaded runs and one-token-at-a-time prompts give the same tokens and logits, and prints how
// close the integer model stays to the float model.
//
//   --model-dir DIR    where stories260K.bin and tok512.bin are (default: models); both are checked by SHA-256
//   --fetch            download whichever of the two is missing from Hugging Face first, then check it
//   --fetch-only       with --fetch: stop after downloading (used before the WebAssembly run, which can't download)
//   --golden           print the golden JSON (tests/DotProof.Kernels.Tests/gate2-golden.json) and stop
//   --check FILE       fail if any case differs from FILE
//   --require A,B      fail if any of these paths is not supported here
//   --compare-float N  compare the first N greedy steps of each prompt with the double-precision float model
//   --model F --tokenizer T   run any legacy llama2.c model and tokenizer instead (no SHA check, no golden file)
//   --prompt TEXT --steps N   with --model: the prompt and number of tokens (greedy)
//   --model F --config C      load a Hugging Face Llama (F is a .safetensors file, C its config.json) and print its shape,
//                             settings and hashes; add --tokenizer T (its tokenizer.json), --prompt TEXT, --steps N
//                             and --compare-float N to run it on text (greedy)
//   --activations 8|16        with --model: bits each activation is rounded to (default: 16 with --config, otherwise 8)
CommandLine options;
try
{
    options = CommandLine.Parse("", args, args.Contains("--model")
        ? new CommandSpec(["--model", "--config", "--tokenizer", "--prompt", "--steps", "--compare-float", "--activations"], [])
        : new CommandSpec(["--model-dir", "--check", "--require", "--compare-float"], ["--fetch", "--fetch-only", "--golden"]));
    options.ActivationBits(8); // a wrong value is an error before anything runs
}
catch (ArgumentException e)
{
    Console.Error.WriteLine($"error: {e.Message}");
    return 2;
}
if (options.Value("--model") is string anyModel)
{
    if (options.Value("--config") is string configFile)
    {
        string? tokenizerFile = options.Value("--tokenizer");
        if (tokenizerFile is null && new[] { "--prompt", "--steps", "--compare-float" }.FirstOrDefault(o => options.Value(o) is not null) is string extra)
        {
            Console.Error.WriteLine($"error: with --config, {extra} needs --tokenizer.");
            return 2;
        }
        return RunHuggingFace(anyModel, configFile, options.ActivationBits(HuggingFaceLlama.DefaultActivationBits), tokenizerFile, options.Value("--prompt") ?? "", int.Parse(options.Value("--steps") ?? "64"), int.Parse(options.Value("--compare-float") ?? "0"));
    }
    return RunAny(anyModel, options.ActivationBits(8), options.Value("--tokenizer") ?? throw new ArgumentException("--model needs --tokenizer."),
        options.Value("--prompt") ?? "", int.Parse(options.Value("--steps") ?? "64"), int.Parse(options.Value("--compare-float") ?? "0"));
}

string dir = options.Value("--model-dir") ?? "models";
if (options.Has("--fetch")) await Fetch(dir);
if (options.Has("--fetch-only")) return 0;
Gate2.Loaded loaded = Gate2.Load(dir);

if (options.Has("--golden"))
{
    var golden = new Gate2Golden(Gate2.ModelSha256, Gate2.TokenizerSha256, loaded.Model.Sha256(),
        Gate2.Cases.ToDictionary(c => c.Name, c => ToGolden(Gate2.Run(c, loaded.Model, loaded.Tokenizer, IsaPath.Scalar))));
    Console.WriteLine(JsonSerializer.Serialize(golden, Gate2Json.Default.Gate2Golden));
    return 0;
}

Console.WriteLine($"{RuntimeInformation.OSDescription} | {RuntimeInformation.ProcessArchitecture} | .NET {Environment.Version}");
int failures = 0;
IsaPath[] supported = Int8MatMul.SupportedPaths().ToArray();
Console.WriteLine($"Paths: {string.Join(", ", supported)}");

Console.WriteLine();
Console.WriteLine("== synthetic model (built in, pinned hashes)");
bool synthQuant = SyntheticCheck.Model.Sha256() == SyntheticCheck.QuantizedSha256;
if (!synthQuant) failures++;
Console.WriteLine($"  {"quantized weights",-44} {(synthQuant ? "same as pinned" : "DIFFERENT from pinned")}");
foreach (string dtype in new[] { "F32", "BF16" })
{
    foreach ((string files, QuantizedModel m) in new[] { ("safetensors", SyntheticSafetensors.Load(dtype)), ("safetensors in shards", SyntheticSafetensors.LoadSharded(dtype)) })
    {
        bool ok = m.Sha256() == SyntheticSafetensors.QuantizedSha256(dtype);
        if (!ok) failures++;
        Console.WriteLine($"  {$"quantized weights, {dtype} {files}",-44} {(ok ? "same as pinned" : "DIFFERENT from pinned")}");
    }
}
bool splitQuant = SyntheticSplitCheck.Model.Sha256() == SyntheticSplitCheck.QuantizedSha256;
if (!splitQuant) failures++;
Console.WriteLine($"  {"quantized weights, 16-bit activations",-44} {(splitQuant ? "same as pinned" : "DIFFERENT from pinned")}");
foreach (IsaPath p in supported)
{
    foreach ((string label, GenerationResult r, string expected) in new[]
    {
        ($"{p}, greedy", SyntheticCheck.Greedy(p), SyntheticCheck.GreedyLogitsSha256),
        ($"{p}, greedy, prompt one token at a time", SyntheticCheck.Greedy(p, batchedPrefill: false), SyntheticCheck.GreedyLogitsSha256),
        ($"{p}, sampled", SyntheticCheck.Sampled(p), SyntheticCheck.SampledLogitsSha256),
        ($"{p}, 16-bit activations", SyntheticSplitCheck.Greedy(p), SyntheticSplitCheck.GreedyLogitsSha256),
        ($"{p}, 16-bit activations, one token at a time", SyntheticSplitCheck.Greedy(p, batchedPrefill: false), SyntheticSplitCheck.GreedyLogitsSha256),
    })
    {
        bool ok = r.LogitsSha256 == expected;
        if (!ok) failures++;
        Console.WriteLine($"  {label,-44} {(ok ? "same as pinned" : "DIFFERENT from pinned")}");
    }
}

Console.WriteLine();
ModelConfig cfg = loaded.Model.Config;
Console.WriteLine($"Model: {Gate2.ModelFile}, dim {cfg.Dim}, hidden {cfg.HiddenDim}, {cfg.Layers} layers, {cfg.Heads} heads ({cfg.KvHeads} KV), vocab {cfg.VocabSize}, context {cfg.SeqLen}");
string quantSha = loaded.Model.Sha256();
Console.WriteLine($"Quantized weights SHA-256: {quantSha}");
if (options.Value("--require") is string req)
{
    foreach (string p in req.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
    {
        if (!Enum.TryParse(p, out IsaPath path)) { Console.WriteLine($"Unknown path {p}"); failures++; }
        else if (!supported.Contains(path)) { Console.WriteLine($"REQUIRED PATH MISSING: {path}"); failures++; }
    }
}

Gate2Golden? goldenFile = null;
if (options.Value("--check") is string checkFile)
{
    goldenFile = JsonSerializer.Deserialize(File.ReadAllText(checkFile), Gate2Json.Default.Gate2Golden)!;
    if (goldenFile.QuantizedSha256 != quantSha) { Console.WriteLine($"Quantized weights DIFFERENT from golden ({goldenFile.QuantizedSha256})"); failures++; }
    foreach (string name in goldenFile.Cases.Keys.Except(Gate2.Cases.Select(c => c.Name)))
    {
        Console.WriteLine($"{name}: MISSING from this build");
        failures++;
    }
}

foreach (Gate2Case c in Gate2.Cases)
{
    Console.WriteLine();
    Console.WriteLine($"== {c.Name}");
    var sw = Stopwatch.StartNew();
    Gate2Outcome reference = Gate2.Run(c, loaded.Model, loaded.Tokenizer, IsaPath.Scalar);
    double ms = sw.Elapsed.TotalMilliseconds;
    int generated = reference.Tokens.Length - loaded.Tokenizer.Encode(c.Prompt).Length;
    Console.WriteLine($"{reference.Tokens.Length} tokens ({generated} generated), logits {reference.LogitsSha256[..16]}, Scalar {ms:F0} ms");
    Console.WriteLine(Indent(reference.Text));

    var runs = new List<(string Label, Func<Gate2Outcome> Run)>();
    foreach (IsaPath p in supported.Where(p => p != IsaPath.Scalar))
        runs.Add((p.ToString(), () => Gate2.Run(c, loaded.Model, loaded.Tokenizer, p)));
    foreach (IsaPath p in supported)
        runs.Add(($"{p}, prompt one token at a time", () => Gate2.Run(c, loaded.Model, loaded.Tokenizer, p, batchedPrefill: false)));
    runs.Add(($"{supported[^1]}, {Environment.ProcessorCount} threads", () => Gate2.Run(c, loaded.Model, loaded.Tokenizer, supported[^1], Environment.ProcessorCount)));
    foreach ((string label, Func<Gate2Outcome> run) in runs)
    {
        Gate2Outcome o = run();
        bool same = o.Tokens.AsSpan().SequenceEqual(reference.Tokens) && o.LogitsSha256 == reference.LogitsSha256 && o.Text == reference.Text;
        if (!same) failures++;
        Console.WriteLine($"  {label,-44} {(same ? "same as Scalar" : "DIFFERENT from Scalar")}");
    }

    if (goldenFile is not null)
    {
        string verdict;
        if (!goldenFile.Cases.TryGetValue(c.Name, out Gate2GoldenCase? g)) verdict = "NOT IN GOLDEN FILE";
        else if (g.Tokens != string.Join(' ', reference.Tokens)) verdict = "DIFFERENT tokens from golden";
        else if (g.LogitsSha256 != reference.LogitsSha256) verdict = "DIFFERENT logits from golden";
        else if (g.Text != reference.Text) verdict = "DIFFERENT text from golden";
        else verdict = "same as golden";
        if (verdict != "same as golden") failures++;
        Console.WriteLine($"  {"golden file",-44} {verdict}");
    }
}

if (options.Value("--compare-float") is string cf)
{
    Console.WriteLine();
    int steps = int.Parse(cf);
    foreach (string prompt in Gate2.Cases.Select(c => c.Prompt).Distinct())
        CompareFloat(_ => new FloatReference(loaded.Checkpoint), loaded.Model, prompt, loaded.Tokenizer.Encode(prompt), StopTokens.Llama2C, steps);
}

if (goldenFile is not null && failures > 0)
{
    // So a deliberate change can be reviewed and the golden file updated from the log.
    var current = new Gate2Golden(Gate2.ModelSha256, Gate2.TokenizerSha256, quantSha,
        Gate2.Cases.ToDictionary(c => c.Name, c => ToGolden(Gate2.Run(c, loaded.Model, loaded.Tokenizer, IsaPath.Scalar))));
    Console.WriteLine("\nGolden JSON for this build (Scalar path):");
    Console.WriteLine(JsonSerializer.Serialize(current, Gate2Json.Default.Gate2Golden));
}

Console.WriteLine(failures == 0 ? "\nPASS" : $"\nFAIL: {failures} problem(s).");
return failures == 0 ? 0 : 1;

static Gate2GoldenCase ToGolden(Gate2Outcome o) => new(string.Join(' ', o.Tokens), o.LogitsSha256, o.Text);

static string Indent(string text) => "  | " + text.Replace("\n", "\n  | ");

static async Task Fetch(string dir)
{
    Directory.CreateDirectory(dir);
    using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(2) };
    foreach ((string file, string sha) in new[] { (Gate2.ModelFile, Gate2.ModelSha256), (Gate2.TokenizerFile, Gate2.TokenizerSha256) })
    {
        string target = Path.Combine(dir, file);
        if (File.Exists(target)) continue;
        for (int attempt = 1; ; attempt++)
        {
            try
            {
                byte[] bytes = await http.GetByteArrayAsync(Gate2.BaseUrl + file);
                string actual = Convert.ToHexStringLower(SHA256.HashData(bytes));
                if (actual != sha) throw new InvalidDataException($"Downloaded {file} has SHA-256 {actual}, expected {sha}.");
                await File.WriteAllBytesAsync(target, bytes);
                Console.WriteLine($"Downloaded {file} ({bytes.Length:N0} bytes), SHA-256 matches.");
                break;
            }
            catch (Exception e) when (attempt < 4 && e is HttpRequestException or TaskCanceledException)
            {
                Console.WriteLine($"Download of {file} failed ({e.Message}); retrying.");
                await Task.Delay(TimeSpan.FromSeconds(5 * attempt));
            }
        }
    }
}

// Runs the prompt greedily through both models and reports where their tokens first part and how far the logits drift.
// floatWith gives the float model with room for that many positions.
static void CompareFloat(Func<int, FloatReference> floatWith, QuantizedModel model, string prompt, int[] tokens, IReadOnlyList<int> stopTokens, int steps)
{
    int positions = Math.Min(tokens.Length + steps, model.Config.SeqLen);
    var intModel = new Transformer(model, Int8MatMul.SupportedPaths().Last(), maxPositions: positions);
    FloatReference floatModel = floatWith(positions);
    var intLogits = new int[model.Config.VocabSize];
    double[] fl = [];
    for (int p = 0; p < tokens.Length; p++)
    {
        intModel.Forward(tokens.AsSpan(p, 1), p, intLogits);
        fl = floatModel.Forward(tokens[p], p);
    }
    // Both models are fed the float model's greedy tokens, so the logits stay comparable after a disagreement.
    int agree = 0, firstDiff = -1, n = 0;
    double maxErr = 0, sumErr = 0, maxLogit = 0;
    int pos = tokens.Length;
    for (int s = 0; s < steps && pos < positions; s++, pos++)
    {
        int fTok = ArgMax(fl), iTok = Sampler.ArgMax(intLogits);
        if (fTok == iTok) agree++; else if (firstDiff < 0) firstDiff = s;
        for (int i = 0; i < fl.Length; i++)
        {
            double e = Math.Abs(intLogits[i] / 65536.0 - fl[i]);
            maxErr = Math.Max(maxErr, e);
            sumErr += e;
            maxLogit = Math.Max(maxLogit, Math.Abs(fl[i]));
            n++;
        }
        if (stopTokens.Contains(fTok)) { s++; break; }
        intModel.Forward([fTok], pos, intLogits);
        fl = floatModel.Forward(fTok, pos);
    }
    Console.WriteLine($"float vs integer, prompt \"{prompt}\": greedy token agrees on {agree} of the steps run (first difference at step {(firstDiff < 0 ? "none" : firstDiff.ToString())}); " +
        $"logit error max {maxErr:F3}, mean {sumErr / Math.Max(n, 1):F4}, largest |logit| {maxLogit:F1}");
}

static int ArgMax(double[] v)
{
    int b = 0;
    for (int i = 1; i < v.Length; i++) if (v[i] > v[b]) b = i;
    return b;
}

static int RunHuggingFace(string modelFile, string configFile, int activationBits, string? tokenizerFile, string prompt, int steps, int compare)
{
    try
    {
        HuggingFaceLlama llama = HuggingFaceLlama.ParseConfig(File.ReadAllBytes(configFile), activationBits);
        ModelConfig c = llama.Config;
        Console.WriteLine($"dim {c.Dim}, hidden {c.HiddenDim}, {c.Layers} layers, {c.Heads} heads ({c.KvHeads} KV), vocab {c.VocabSize}, context {c.SeqLen}, {(c.SharedClassifier ? "shared" : "separate")} classifier");
        Console.WriteLine($"{c.Settings.Arithmetic}: rotary base {c.Settings.RopeBase}, {c.Settings.RopeLayout} pairs, norm epsilon {c.Settings.NormEpsilonQ32} / 2^32, {c.Settings.ActivationBits}-bit activations; stop tokens {(llama.StopTokens.Count == 0 ? "none" : string.Join(',', llama.StopTokens))}");
        using ISafetensors file = ISafetensors.Open(modelFile);
        Console.WriteLine($"Weights: {file.Length:N0} bytes, {file.Tensors.Count} tensors, SHA-256 {Convert.ToHexStringLower(file.Sha256())}");
        var sw = Stopwatch.StartNew();
        var model = QuantizedModel.FromSafetensors(file, c);
        Console.WriteLine($"Quantized in {sw.Elapsed.TotalSeconds:F1} s, SHA-256 {model.Sha256()}");
        if (tokenizerFile is null) return 0;

        var tok = HuggingFaceTokenizer.Parse(File.ReadAllBytes(tokenizerFile), c.VocabSize);
        int[] promptTokens = tok.Encode(prompt);
        if (promptTokens.Length == 0) throw new ArgumentException("The prompt is empty, and this tokenizer adds no start token.");
        (GenerationResult result, int failures) = RunPaths(model, promptTokens, steps, llama.StopTokens);
        Console.WriteLine($"text: {tok.Decode(result.Tokens, atStart: false)}");
        if (compare > 0) CompareFloat(n => FloatReference.FromSafetensors(file, c, n, Environment.ProcessorCount), model, prompt, promptTokens, llama.StopTokens, compare);
        return failures == 0 ? 0 : 1;
    }
    catch (Exception e) when (e is InvalidDataException or ArgumentException)
    {
        Console.Error.WriteLine($"error: {e.Message}");
        return 1;
    }
}

// Runs a prompt greedily on every path, with the prompt as one batch and one token at a time; all must give the same bits.
static (GenerationResult Result, int Failures) RunPaths(QuantizedModel model, int[] prompt, int steps, IReadOnlyList<int> stopTokens)
{
    Console.WriteLine($"prompt tokens: {string.Join(' ', prompt)}");
    var failures = 0;
    GenerationResult? first = null;
    foreach (IsaPath p in Int8MatMul.SupportedPaths())
    {
        foreach (bool batched in new[] { true, false })
        {
            GenerationResult r = Generator.Run(new Transformer(model, p), prompt, steps, new Sampler(), stopTokens, batched);
            first ??= r;
            bool same = r.Tokens.AsSpan().SequenceEqual(first.Tokens) && r.LogitsSha256 == first.LogitsSha256;
            if (!same) failures++;
            Console.WriteLine($"{p,-12} batched={batched,-5} logits {r.LogitsSha256[..16]} {(same ? "same" : "DIFFERENT")}");
        }
    }
    Console.WriteLine($"tokens: {string.Join(' ', first!.Tokens)}");
    return (first, failures);
}

static int RunAny(string modelFile, int activationBits, string tokFile, string prompt, int steps, int compare)
{
    var ck = Llama2Checkpoint.Parse(File.ReadAllBytes(modelFile));
    var model = QuantizedModel.FromCheckpoint(ck).WithActivationBits(activationBits);
    var tok = Tokenizer.Parse(File.ReadAllBytes(tokFile), ck.Config.VocabSize);
    int[] prompt0 = tok.Encode(prompt);
    (GenerationResult first, int failures) = RunPaths(model, prompt0, steps, StopTokens.Llama2C);
    Console.WriteLine($"text: {tok.Decode(prompt0[^1], first.Tokens.Where(t => t != Tokenizer.Bos))}");
    if (compare > 0) CompareFloat(_ => new FloatReference(ck), model, prompt, prompt0, StopTokens.Llama2C, compare);
    return failures == 0 ? 0 : 1;
}

/// <summary>The golden file: the pinned inputs and, per case, the tokens and logits hash every path must produce.</summary>
internal sealed record Gate2Golden(
    [property: JsonPropertyName("model_sha256")] string ModelSha256,
    [property: JsonPropertyName("tokenizer_sha256")] string TokenizerSha256,
    [property: JsonPropertyName("quantized_sha256")] string QuantizedSha256,
    [property: JsonPropertyName("cases")] Dictionary<string, Gate2GoldenCase> Cases);

internal sealed record Gate2GoldenCase(
    [property: JsonPropertyName("tokens")] string Tokens, // space-separated token ids, prompt first
    [property: JsonPropertyName("logits_sha256")] string LogitsSha256,
    [property: JsonPropertyName("text")] string Text);

// Source-generated, so the trimmed WebAssembly build can read and write the golden file.
[JsonSourceGenerationOptions(WriteIndented = true)]
[JsonSerializable(typeof(Gate2Golden))]
internal sealed partial class Gate2Json : JsonSerializerContext;
