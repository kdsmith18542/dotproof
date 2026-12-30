using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Serialization;
using DotProof.Kernels;
using DotProof.Model;
using DotProof.Receipts;
using DotProof.Tools;

// SmolLM2-135M runner: a general-purpose model end to end. Runs one greedy case on every CPU path this machine
// supports, checks that every path, a threaded run and a one-token-at-a-time prompt give the same receipt, seals that
// receipt and verifies it by full replay, and reports how much accuracy the integer model loses against the float one.
//
//   --model-dir DIR    where config.json, tokenizer.json and model.safetensors are (default: models/smollm2-135m);
//                      all three are checked by SHA-256
//   --fetch            download whichever of them is missing from Hugging Face first (270 MB), then check it
//   --fetch-only       with --fetch: stop after downloading
//   --check FILE       fail if the results differ from FILE (tests/DotProof.Kernels.Tests/smollm2-golden.json)
//   --golden           print that file's JSON and stop
//   --require A,B      fail if any of these paths is not supported here
//   --receipt-out DIR  write the sealed receipt and this run's public key to DIR
//   --accuracy FILE    compare with the float model on the texts in FILE, which are separated by lines holding only ===
//   --weights-only     with --accuracy: also run the rounded weights in floating point, to show how much of the loss is
//                      theirs and how much comes from rounding the activations
CommandLine options;
try
{
    options = CommandLine.Parse("", args, new CommandSpec(["--model-dir", "--check", "--require", "--receipt-out", "--accuracy"], ["--fetch", "--fetch-only", "--golden", "--weights-only"]));
}
catch (ArgumentException e)
{
    Console.Error.WriteLine($"error: {e.Message}");
    return 2;
}

string dir = options.Value("--model-dir") ?? Path.Combine("models", "smollm2-135m");
if (options.Has("--fetch")) await SmolLM2.Fetch(dir, Console.WriteLine);
if (options.Has("--fetch-only")) return 0;

int threads = Environment.ProcessorCount;
var clock = Stopwatch.StartNew();
using SmolLM2.Loaded loaded = SmolLM2.Load(dir);
double loadSeconds = clock.Elapsed.TotalSeconds;
var model = new ReceiptModel(loaded.Model, Convert.FromHexString(SmolLM2.ModelSha256), Convert.FromHexString(SmolLM2.TokenizerSha256));
int[] prompt = loaded.Tokenizer.Encode(SmolLM2.Prompt);
ReceiptChain Record(IsaPath path, int maxThreads = 1, int prefillChunk = 0) =>
    Recorder.Record(model, prompt, SmolLM2.Steps, 0, 0, loaded.Llama.StopTokens, path, maxThreads, prefillChunk);
SmolLM2Golden Result(ReceiptChain chain)
{
    int[] tokens = [.. chain.Steps.Select(s => s.Token)];
    return new(SmolLM2.Revision, SmolLM2.ModelSha256, SmolLM2.TokenizerSha256, Convert.ToHexStringLower(model.QuantizedSha256), string.Join(' ', prompt),
        string.Join(' ', tokens), Convert.ToHexStringLower(chain.HeadHash()), SmolLM2.Prompt + loaded.Tokenizer.Decode(tokens));
}
static string Json(SmolLM2Golden g) => JsonSerializer.Serialize(g, new JsonSerializerOptions { WriteIndented = true });

if (Environment.GetEnvironmentVariable("DUMP_IDS") is string dump)
{
    var ids = new Dictionary<string, int[]?>();
    foreach (string t in JsonSerializer.Deserialize<string[]>(File.ReadAllText(dump))!)
    {
        try { ids[t] = loaded.Tokenizer.Encode(t); }
        catch (InvalidDataException) { ids[t] = null; }
        catch (ArgumentException) { ids[t] = null; }
    }
    File.WriteAllText(dump + ".ids", JsonSerializer.Serialize(ids));
    return 0;
}
if (options.Has("--golden"))
{
    Console.WriteLine(Json(Result(Record(IsaPath.Scalar))));
    return 0;
}

Console.WriteLine($"{RuntimeInformation.OSDescription} | {RuntimeInformation.ProcessArchitecture} | .NET {Environment.Version} | {threads} CPUs");
IsaPath[] supported = [.. Int8MatMul.SupportedPaths()];
Console.WriteLine($"Paths: {string.Join(", ", supported)}");
int failures = 0;
void Check(string label, bool ok, string good, string bad)
{
    if (!ok) failures++;
    Console.WriteLine($"  {(ok ? "ok  " : "FAIL")} {label}: {(ok ? good : bad)}");
}
foreach (string p in (options.Value("--require") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
    Check(p, Enum.TryParse(p, out IsaPath path) && supported.Contains(path), "supported here", "REQUIRED PATH MISSING");
Console.WriteLine($"Checked, read and quantized SmolLM2-135M in {loadSeconds:F1} s");

clock.Restart();
ReceiptChain chain = Record(IsaPath.Scalar);
SmolLM2Golden result = Result(chain);
Console.WriteLine($"\n== greedy, {prompt.Length} prompt tokens and {chain.Steps.Count} generated, stopped at {ReceiptFile.ReasonName(chain.End.Reason)}");
Console.WriteLine("  | " + result.Text.Replace("\n", "\n  | "));
Console.WriteLine($"  Scalar, 1 thread: {chain.Steps.Count / clock.Elapsed.TotalSeconds:F1} tokens/s");
var runs = supported.Where(p => p != IsaPath.Scalar).Select(p => (Label: $"{p}, 1 thread", Run: (Func<ReceiptChain>)(() => Record(p)))).ToList();
runs.Add(($"{supported[^1]}, {threads} threads", () => Record(supported[^1], threads)));
runs.Add(($"{supported[^1]}, prompt one token at a time", () => Record(supported[^1], prefillChunk: 1)));
foreach ((string label, Func<ReceiptChain> run) in runs)
{
    clock.Restart();
    ReceiptChain other = run();
    double rate = other.Steps.Count / clock.Elapsed.TotalSeconds;
    Check(label, other.HeadHash().AsSpan().SequenceEqual(chain.HeadHash()), $"same receipt as Scalar, {rate:F1} tokens/s", "DIFFERENT from Scalar");
}

if (options.Value("--check") is string checkFile)
{
    SmolLM2Golden golden = JsonSerializer.Deserialize<SmolLM2Golden>(File.ReadAllText(checkFile)) ?? throw new InvalidDataException($"{checkFile} is empty.");
    Check("golden file", golden == result, "same", "DIFFERENT; this build gives\n" + Json(result));
}

// A key made fresh here and thrown away. A real signer keeps its key; see the Gate 3 runner's keygen.
var key = ReceiptSigningKey.Generate();
SealedReceipt receipt = ReceiptFile.Read(ReceiptFile.Write(key.Seal(chain)));
clock.Restart();
VerifyResult verified = Verifier.Verify(receipt, new VerifyOptions([key.PublicKey], model, ReplayMode.Full, null, supported[^1], threads));
Check("sealed receipt, full replay", verified.Passed, $"verified in {clock.Elapsed.TotalSeconds:F1} s", verified.FirstFailure?.Detail ?? "");
if (options.Value("--receipt-out") is string outDir)
{
    Directory.CreateDirectory(outDir);
    File.WriteAllText(Path.Combine(outDir, "public-key.json"), ReceiptFile.WritePublicKey(key.PublicKey));
    File.WriteAllText(Path.Combine(outDir, "smollm2-135m.receipt.json"), ReceiptFile.Write(receipt));
    Console.WriteLine($"Receipt and public key written to {outDir}");
}

if (options.Value("--accuracy") is string textFile)
{
    int[][] texts = [.. File.ReadAllText(textFile).ReplaceLineEndings("\n").Split("\n===\n").Select(t => loaded.Tokenizer.Encode(t.Trim('\n')))];
    int longest = texts.Max(t => t.Length);
    clock.Restart();
    // The caches are overwritten from position 0 for each text.
    var original = FloatReference.FromSafetensors(loaded.Weights, loaded.Model.Config, longest, threads);
    FloatReference? weightsOnly = options.Has("--weights-only") ? FloatReference.FromQuantized(loaded.Model, longest, threads) : null;
    Console.WriteLine($"\n== accuracy against the float model, {texts.Length} texts (a report, not a check)");
    var total = new Accuracy(0, 0, 0, 0, 0, 0, 0, 0);
    void Report(string name, Accuracy a)
    {
        double n = a.Predictions;
        Console.WriteLine($"  {name}: {n} predictions, same top token {100 * a.SameTop / n:F1}%, loss {a.FloatLoss / n:F4} float -> {a.IntegerLoss / n:F4} integer, next token right {a.FloatRight} -> {a.IntegerRight}");
        if (weightsOnly is not null) Console.WriteLine($"    only the weights rounded: same top token {100 * a.WeightsOnlySameTop / n:F1}%, loss {a.WeightsOnlyLoss / n:F4}");
    }
    for (int i = 0; i < texts.Length; i++)
    {
        Accuracy a = Accuracy.Measure(loaded.Model, original, weightsOnly, texts[i], supported[^1], threads);
        total += a;
        Report($"text {i + 1}", a);
    }
    Report("all", total);
    Console.WriteLine($"  perplexity {Math.Exp(total.FloatLoss / total.Predictions):F2} float -> {Math.Exp(total.IntegerLoss / total.Predictions):F2} integer; took {clock.Elapsed.TotalSeconds:F0} s");
}

Console.WriteLine(failures == 0 ? "\nPASS" : $"\nFAIL: {failures} problem(s).");
return failures == 0 ? 0 : 1;

/// <summary>The golden file: the pinned inputs, and the tokens and receipt head every machine must produce.</summary>
internal sealed record SmolLM2Golden(
    [property: JsonPropertyName("revision")] string Revision,
    [property: JsonPropertyName("model_sha256")] string ModelSha256,
    [property: JsonPropertyName("tokenizer_sha256")] string TokenizerSha256,
    [property: JsonPropertyName("quantized_sha256")] string QuantizedSha256,
    [property: JsonPropertyName("prompt_tokens")] string PromptTokens, // space-separated token ids
    [property: JsonPropertyName("tokens")] string Tokens,
    [property: JsonPropertyName("head_sha256")] string HeadSha256, // covers every step's logits
    [property: JsonPropertyName("text")] string Text);
