using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using DotProof.Kernels;
using DotProof.Model;
using DotProof.Tools;

// Embedding runner: turns texts into exact vectors with Qwen3-Embedding-0.6B. README.md says what it is used to test.
//
//   --model-dir DIR   where config.json, tokenizer.json and model.safetensors are; all three are checked by SHA-256,
//                     except model.safetensors on WebAssembly
//   --tokens-only     don't load the weights; write only the token ids
//   --texts FILE      JSON lines with "id" and "text"
//   --out FILE        write JSON lines with the id, the token ids and the vector, little-endian int32 in Base64
//   --shard I/N       only the texts whose line number, from 0, leaves remainder I when divided by N
//   --all-paths       run every CPU path this machine supports and check that they agree; otherwise only the fastest
//   --require A,B     fail if any of these paths is not supported here
//   --speed FILE      time the first 20 texts of FILE that have at least 250 tokens, each cut to 250; fail at 60 seconds or more
//   --threads N       texts run at once, one thread each (default: the machine's CPUs)
const int MaxTokens = 2048, SpeedTexts = 20, SpeedTokens = 250, SpeedLimit = 60;
const string ConfigSha256 = "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9";
const string TokenizerSha256 = "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a";
const string ModelSha256 = "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd";

CommandLine options;
try
{
    options = CommandLine.Parse("", args, new CommandSpec(["--model-dir", "--texts", "--out", "--shard", "--require", "--speed", "--threads"], ["--tokens-only", "--all-paths"]));
}
catch (ArgumentException e)
{
    Console.Error.WriteLine($"error: {e.Message}");
    return 2;
}

string dir = options.Value("--model-dir") ?? Path.Combine("models", "qwen3-embedding-0.6b");
int threads = options.Value("--threads") is string t ? int.Parse(t) : Environment.ProcessorCount;
IsaPath[] supported = [.. Int8MatMul.SupportedPaths()];
Console.WriteLine($"{RuntimeInformation.OSDescription} | {RuntimeInformation.ProcessArchitecture} | .NET {Environment.Version} | {threads} threads | {string.Join(", ", supported)}");
foreach (string p in options.List("--require"))
{
    if (Enum.TryParse(p, out IsaPath path) && supported.Contains(path)) continue;
    Console.Error.WriteLine($"error: {p} is not supported here.");
    return 1;
}

HuggingFaceLlama llama = HuggingFaceLlama.ParseConfig(Gate2.ReadPinned(Path.Combine(dir, "config.json"), ConfigSha256));
var tokenizer = HuggingFaceTokenizer.Parse(Gate2.ReadPinned(Path.Combine(dir, "tokenizer.json"), TokenizerSha256), llama.Config.VocabSize);

QuantizedModel? model = null;
if (!options.Has("--tokens-only"))
{
    var clock = Stopwatch.StartNew();
    using SafetensorsFile file = SafetensorsFile.Open(Path.Combine(dir, "model.safetensors"));
    // .NET's SHA-256 on WebAssembly runs out of memory on a file this large, so there whoever starts the runner must check it.
    bool hash = !OperatingSystem.IsBrowser();
    string actual = hash ? Convert.ToHexStringLower(file.Sha256()) : ModelSha256;
    if (actual != ModelSha256) throw new InvalidDataException($"model.safetensors has SHA-256 {actual}, expected {ModelSha256}.");
    model = QuantizedModel.FromSafetensors(file, llama.Config);
    Console.WriteLine($"{(hash ? "Checked, read" : "Read, without checking,")} and quantized the model in {clock.Elapsed.TotalSeconds:F1} s; {llama.Config.Settings.Arithmetic}{(hash ? $", SHA-256 {model.Sha256()}" : "")}");
}

if (options.Value("--texts") is string textFile)
{
    (int shard, int shards) = options.Value("--shard") is string s ? (int.Parse(s.Split('/')[0]), int.Parse(s.Split('/')[1])) : (0, 1);
    List<Item> items = [.. Read(textFile, tokenizer).Where((_, i) => i % shards == shard)];
    int[][] vectors = [];
    if (model is not null)
    {
        foreach (IsaPath path in options.Has("--all-paths") ? supported : supported[^1..])
        {
            var clock = Stopwatch.StartNew();
            int[][] now = Run(model, items, path, threads);
            int tokens = items.Sum(i => i.Tokens.Length);
            Console.WriteLine($"{path}: {items.Count} texts, {tokens} tokens in {clock.Elapsed.TotalSeconds:F1} s, {tokens / clock.Elapsed.TotalSeconds:F1} tokens/s");
            if (vectors.Length > 0 && !now.Zip(vectors).All(p => p.First.SequenceEqual(p.Second)))
            {
                Console.Error.WriteLine($"FAIL: {path} gives different vectors.");
                return 1;
            }
            vectors = now;
        }
    }
    if (options.Value("--out") is string outFile)
    {
        using StreamWriter to = File.CreateText(outFile);
        for (int i = 0; i < items.Count; i++)
        {
            string vector = "";
            if (vectors.Length > 0)
            {
                var bytes = new byte[4 * vectors[i].Length];
                for (int j = 0; j < vectors[i].Length; j++) System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(4 * j), vectors[i][j]);
                vector = Convert.ToBase64String(bytes);
                if (items.Count <= 20) Console.WriteLine($"  {items[i].Id}: {items[i].Tokens.Length} tokens, vector SHA-256 {Convert.ToHexStringLower(SHA256.HashData(bytes))}");
            }
            to.WriteLine($"{{\"id\":\"{JsonEncodedText.Encode(items[i].Id)}\",\"tokens\":[{string.Join(',', items[i].Tokens)}],\"vector\":\"{vector}\"}}");
        }
    }
}

if (model is not null && options.Value("--speed") is string speedFile)
{
    // The last token stays, because the model reads the vector there.
    List<Item> items = [.. Read(speedFile, tokenizer).Where(i => i.Tokens.Length >= SpeedTokens).Take(SpeedTexts)
        .Select(i => new Item(i.Id, [.. i.Tokens[..(SpeedTokens - 1)], i.Tokens[^1]]))];
    if (items.Count != SpeedTexts) throw new InvalidDataException("Too few long texts.");
    Run(model, items[..1], supported[^1], 1); // warm up
    var clock = Stopwatch.StartNew();
    Run(model, items, supported[^1], threads);
    double seconds = clock.Elapsed.TotalSeconds;
    Console.WriteLine($"{(seconds < SpeedLimit ? "PASS" : "FAIL")} speed, {supported[^1]}, {threads} threads: {SpeedTexts} passages of {SpeedTokens} tokens in {seconds:F1} s, {SpeedTexts * SpeedTokens / seconds:F0} tokens/s; the limit is {SpeedLimit} s");
    if (seconds >= SpeedLimit) return 1;
}
return 0;

static List<Item> Read(string file, HuggingFaceTokenizer tokenizer)
{
    var items = new List<Item>();
    foreach (string line in File.ReadLines(file))
    {
        using JsonDocument doc = JsonDocument.Parse(line);
        int[] tokens = tokenizer.Encode(doc.RootElement.GetProperty("text").GetString()!);
        // As Hugging Face truncates: the text is cut, and the token that ends it stays.
        if (tokens.Length > MaxTokens) tokens = [.. tokens[..(MaxTokens - 1)], tokens[^1]];
        items.Add(new Item(doc.RootElement.GetProperty("id").GetString()!, tokens));
    }
    return items;
}

// One text per thread, which wastes less time than sharing each text out. Without threads (WebAssembly) it is a plain loop.
static int[][] Run(QuantizedModel model, List<Item> items, IsaPath path, int threads)
{
    var vectors = new int[items.Count][];
    int longest = items.Max(i => i.Tokens.Length);
    threads = Math.Min(threads, items.Count);
    if (threads == 1 || OperatingSystem.IsBrowser())
    {
        var one = new Embedder(model, longest, path);
        for (int i = 0; i < items.Count; i++) vectors[i] = one.Embed(items[i].Tokens);
        return vectors;
    }
    var left = new ConcurrentQueue<int>(Enumerable.Range(0, items.Count).OrderByDescending(i => items[i].Tokens.Length));
    Task.WaitAll([.. Enumerable.Range(0, threads).Select(_ => Task.Factory.StartNew(() =>
    {
        var embedder = new Embedder(model, longest, path);
        while (left.TryDequeue(out int i)) vectors[i] = embedder.Embed(items[i].Tokens);
    }, TaskCreationOptions.LongRunning))]);
    return vectors;
}

internal sealed record Item(string Id, int[] Tokens);
