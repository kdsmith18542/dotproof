using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using DotProof.Kernels;
using DotProof.Model;
using DotProof.Receipts;

namespace DotProof.Tools;

internal sealed partial class Commands
{
    private int Embed()
    {
        string output = Output("--out", "the file to write the vectors to");
        CheckModelChoice(["--model", "--synthetic"]);
        OnlyWith("--model", Given("--model"), "--tokenizer");
        // Nothing else says that a llama2.c model, which --model alone would be, isn't one that makes vectors.
        if (Given("--model")) Need("--config", "the model's config.json");
        NotTogether("--texts", "--text");
        if (!Given("--texts") && !Given("--text")) throw new ArgumentException("A text is needed: --texts FILE or --text TEXT.");
        int most = (int)Number("--max-tokens", 0, 1), threads = Threads();
        IsaPath path = CpuPath();
        _options.ActivationBits(8); // refuses a wrong value before anything is read
        List<(string Id, string Text)> texts = _options.Value("--text") is string one ? [("text", one)] : ReadTexts(Need("--texts"));

        FileModel source = OpenFileModel();
        ReceiptModel model = source.Chosen(_options);
        ModelConfig config = model.Model.Config;
        if (most > config.SeqLen) throw new ArgumentException($"--max-tokens is at most {config.SeqLen} for this model, not {most}.");
        int ending = source.Text.EndTokens;
        if (Given("--max-tokens") && most <= ending) throw new ArgumentException($"--max-tokens must be more than {ending}, because this model's tokenizer ends every text with {ending} token(s).");
        if (ending == 0) _out.WriteLine("Warning: this tokenizer adds no token at the end of a text. Models made for search vectors usually need one, so check that this is such a model.");

        int cut = 0;
        int[][] tokens = [.. texts.Select(t =>
        {
            int[] ids;
            try { ids = source.Text.Encode(t.Text); }
            catch (ArgumentException e) { throw new InvalidDataException($"Text {t.Id}: {e.Message.Replace($" (Parameter '{e.ParamName}')", "")}", e); }
            if (ids.Length == 0) throw new InvalidDataException($"Text {t.Id} is empty, and this model's tokenizer adds no token to it.");
            if (most > 0 && ids.Length > most)
            {
                // As Hugging Face truncates: the text is cut, and the tokens that end it stay.
                cut++;
                return [.. ids[..(most - ending)], .. ids[^ending..]];
            }
            return ids.Length <= config.SeqLen ? ids
                : throw new InvalidDataException($"Text {t.Id} has {ids.Length} tokens; this model takes at most {config.SeqLen}. Shorten it, or cut long texts with --max-tokens N.");
        })];
        _out.WriteLine($"{texts.Count} text(s), {tokens.Sum(t => (long)t.Length)} tokens{(cut > 0 ? $", {cut} text(s) cut to {most}" : "")}; running on {path} with {threads} thread(s)");

        int[][] vectors = Vectors(model.Model, tokens, path, threads);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        WriteOutput(output, to =>
        {
            for (int i = 0; i < vectors.Length; i++)
            {
                byte[] line = Encoding.UTF8.GetBytes($"{{\"id\":\"{JsonEncodedText.Encode(texts[i].Id)}\",\"tokens\":{tokens[i].Length},\"vector\":[{string.Join(',', vectors[i])}]}}\n");
                hash.AppendData(line);
                to.Write(line);
            }
        });
        _out.WriteLine($"{config.Settings.Arithmetic}, {config.Settings.ActivationBits}-bit activations, integer model {Convert.ToHexStringLower(model.QuantizedSha256)}");
        _out.WriteLine($"Wrote {output}: {vectors.Length} vector(s) of {config.Dim} numbers, SHA-256 {Convert.ToHexStringLower(hash.GetHashAndReset())}");
        return 0;
    }

    // One text per thread, which wastes less time than sharing each text out. Only when there are fewer texts than threads does each get several.
    private static int[][] Vectors(IModelWeights model, int[][] texts, IsaPath path, int threads)
    {
        var vectors = new int[texts.Length][];
        var left = new ConcurrentQueue<int>(Enumerable.Range(0, texts.Length).OrderByDescending(i => texts[i].Length));
        int workers = Math.Min(threads, texts.Length), each = threads / workers;
        void Work()
        {
            Embedder? embedder = null;
            while (left.TryDequeue(out int i))
            {
                // The longest texts come first, so none after this one needs more room.
                embedder ??= new Embedder(model, texts[i].Length, path, each);
                vectors[i] = embedder.Embed(texts[i]);
            }
        }
        if (workers == 1 || OperatingSystem.IsBrowser()) Work();
        else Task.WhenAll(Enumerable.Range(0, workers).Select(_ => Task.Factory.StartNew(Work, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default))).GetAwaiter().GetResult();
        return vectors;
    }

    // JSON lines, each an object with "id" and "text". Anything else in them is ignored.
    private static List<(string Id, string Text)> ReadTexts(string file)
    {
        ReadOnlyMemory<byte> rest = ReadBytes(file, MaxLargeFile);
        if (rest.Span.StartsWith("\uFEFF"u8)) rest = rest[3..];
        var texts = new List<(string, string)>();
        var ids = new HashSet<string>();
        for (int number = 1; !rest.IsEmpty; number++)
        {
            int end = rest.Span.IndexOf((byte)'\n');
            ReadOnlyMemory<byte> line = end < 0 ? rest : rest[..end];
            rest = end < 0 ? default : rest[(end + 1)..];
            if (line.Span.Trim(" \t\r"u8).IsEmpty) continue;
            InvalidDataException Wrong(string problem, Exception? e = null) => new($"{file}, line {number}: {problem}", e);
            try
            {
                using JsonDocument doc = JsonDocument.Parse(line, new JsonDocumentOptions { AllowDuplicateProperties = false });
                string Field(string name) => doc.RootElement.ValueKind == JsonValueKind.Object && doc.RootElement.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.String
                    ? v.GetString()! : throw Wrong($"it must be a JSON object with \"id\" and \"text\", both strings; \"{name}\" is missing or isn't one.");
                string id = Field("id");
                if (!ids.Add(id)) throw Wrong($"id {id} is used twice.");
                texts.Add((id, Field("text")));
            }
            catch (JsonException e) { throw Wrong("this is not a JSON object on one line.", e); }
            catch (InvalidOperationException e) { throw Wrong("a string isn't valid Unicode.", e); } // bad UTF-8, or half of a surrogate pair
        }
        return texts.Count > 0 ? texts : throw new InvalidDataException($"{file} has no texts.");
    }
}
