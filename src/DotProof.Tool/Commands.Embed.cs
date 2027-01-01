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
        OnlyWith("--receipt", Given("--receipt"), "--key", "--password-env");
        string? receipt = Given("--receipt") ? Output("--receipt", "the receipt file to write") : null;
        if (receipt is not null)
        {
            Need("--key", "the signing key");
            if (Path.GetFullPath(receipt) == Path.GetFullPath(output)) throw new ArgumentException("--out and --receipt name the same file.");
        }
        CheckVectorModel();
        if (!Given("--texts") && !Given("--text")) throw new ArgumentException("A text is needed: --texts FILE or --text TEXT.");
        int most = (int)Number("--max-tokens", 0, 1), threads = Threads();
        IsaPath path = CpuPath();
        _options.ActivationBits(8); // refuses a wrong value before anything is read
        ReceiptSigningKey? key = receipt is null ? null : SigningKey();
        List<(string Id, string Text)> texts = GivenTexts();
        // Refused now, because verify-vectors wouldn't read it: a text takes some 350 bytes in a receipt besides its id.
        if (receipt is not null && texts.Sum(t => 400L + JsonEncodedText.Encode(t.Id).EncodedUtf8Bytes.Length) + (16 << 10) > MaxLargeFile)
            throw new InvalidDataException("These are too many texts for one receipt. Split them into several files.");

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
            int[] ids = Encode(source.Text, t);
            if (ids.Length == 0) throw new InvalidDataException($"Text {t.Id} is empty, and this model's tokenizer adds no token to it.");
            if (most > 0 && ids.Length > most)
            {
                cut++;
                return Embedder.Cut(ids, most, ending);
            }
            return ids.Length <= config.SeqLen ? ids
                : throw new InvalidDataException($"Text {t.Id} has {ids.Length} tokens; this model takes at most {config.SeqLen}. Shorten it, or cut long texts with --max-tokens N.");
        })];
        _out.WriteLine($"{texts.Count} text(s), {tokens.Sum(t => (long)t.Length)} tokens{(cut > 0 ? $", {cut} text(s) cut to {most}" : "")}; running on {path} with {threads} thread(s)");

        int[][] vectors = new int[texts.Count][];
        Embedder.EmbedAll(model.Model, tokens, (i, vector) => vectors[i] = vector, path, threads);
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
        if (receipt is not null)
        {
            var statement = VectorReceipt.Of(model, most, [.. texts.Select((t, i) => new VectorText(t.Id, t.Text, tokens[i]))], vectors);
            WriteOutput(receipt, VectorReceiptFile.Write(key!.Seal(statement)));
            _out.WriteLine($"Wrote {receipt}, sealed by {key.PublicKey.KeyIdHex}");
        }
        return 0;
    }

    private int VerifyVectors()
    {
        if (_options.Files is not [string file]) throw new ArgumentException("verify-vectors takes one receipt file.");
        Need("--trust", "the public key you trust");
        string vectors = Need("--vectors", "the file of vectors to check");
        string replay = _options.Value("--replay") ?? "full";
        if (replay is not ("full" or "spot" or "none")) throw new ArgumentException($"--replay is full, spot or none, not {replay}.");
        OnlyWith("--replay spot", replay == "spot", "--spot-texts", "--spot-seed");
        if (replay == "none") OnlyWith("a replay, and --replay none runs no model", false, "--model", "--synthetic", "--tokenizer", "--config", "--path", "--threads");
        else CheckVectorModel(", or check only the signatures and the files with --replay none");
        NotTogether("--texts", "--text");
        bool withTexts = Given("--texts") || Given("--text");
        if (!withTexts && replay != "none") throw new ArgumentException("A replay needs the texts: --texts FILE or --text TEXT.");
        OnlyWith("--timestamps", Given("--timestamps"), "--blocks", "--min-difficulty");
        OnlyWith("--blocks", Given("--blocks"), "--timestamps");
        int most = (int)Number("--spot-texts", 20, 1), threads = Threads();
        ulong seed = Unsigned("--spot-seed", BitConverter.ToUInt64(RandomNumberGenerator.GetBytes(8)));
        ulong minDifficulty = Unsigned("--min-difficulty", TimestampVerifier.DefaultMinDifficulty);
        IsaPath path = CpuPath();

        ReceiptPublicKey root = TrustedKey();
        IReadOnlyList<ReceiptPublicKey> trusted = ResolveTrust(root);
        var stamps = _options.List("--timestamps").Select(f => (File: f, Proof: ReadProof(f))).ToList();
        var blocks = _options.Value("--blocks") is string b ? ReadFile(b, BitcoinHeader.ReadList, int.MaxValue) : new Dictionary<uint, BitcoinHeader>();
        List<VectorText>? texts = withTexts ? [.. GivenTexts().Select(t => new VectorText(t.Id, t.Text))] : null;
        _out.WriteLine($"Trusting key {root.KeyIdHex}; {(replay == "none" ? "no replay" : $"replay {replay} on {path}")}");

        // First what needs no model, because that is quick and a model can take long to load.
        byte[] content = [];
        SealedVectorReceipt? receipt = null;
        VerifyResult result;
        try
        {
            content = ReadBytes(file, MaxLargeFile);
            receipt = VectorReceiptFile.Read(Text(content));
            result = VectorVerifier.Verify(receipt, new VectorVerifyOptions(trusted, ReadVectors(vectors), texts, Replay: ReplayMode.None));
        }
        catch (Exception e) when (IsBadContent(e)) { result = Failed("read", e.Message); }
        int recomputed = 0;
        if (result.Passed && replay != "none") result = Recompute(receipt!, texts!);

        VerifyResult Recompute(SealedVectorReceipt sealedReceipt, List<VectorText> given)
        {
            VectorReceipt r = sealedReceipt.Receipt;
            FileModel source = OpenFileModel();
            ReceiptModel model = source.For(r.ModelSha256, r.Arithmetic);
            int[] chosen = replay == "spot" ? SpotCheck.Pick(r.Texts.Count, most, seed) : [.. Enumerable.Range(0, r.Texts.Count)];
            // Other files than the receipt's fail the check of the model, whatever tokens they would give.
            if (model.ModelSha256.AsSpan().SequenceEqual(r.ModelSha256) && model.TokenizerSha256.AsSpan().SequenceEqual(r.TokenizerSha256)
                && AddTokens() is string problem) return new([.. result.Checks, new VerifyCheck("tokens", false, problem)]);
            recomputed = chosen.Length;
            VerifyResult again = VectorVerifier.Verify(sealedReceipt, new VectorVerifyOptions(trusted, null, given, model, ReplayMode.Steps, chosen, path, threads));
            // Leaves out what passed before and passes again, never a failure.
            return new([.. result.Checks, .. again.Checks.Where(c => !c.Passed || result.Checks.All(before => before.Name != c.Name))]);

            string? AddTokens()
            {
                int ending = source.Text.EndTokens;
                if (r.MaxTokens > 0 && r.MaxTokens <= ending) return $"the receipt cuts texts to {r.MaxTokens} token(s), but this model's tokenizer ends every text with {ending}";
                foreach (int i in chosen)
                {
                    try { given[i] = given[i] with { Tokens = Embedder.Cut(source.Text.Encode(given[i].Text), r.MaxTokens, ending) }; }
                    catch (Exception e) when (e is InvalidDataException or ArgumentException) { return $"this model's tokenizer can't encode text {i + 1}"; }
                }
                return null;
            }
        }

        Report(file, result);
        int undated = stamps.Count > 0 ? CheckTimestamps([file], [content], stamps, blocks, minDifficulty) : 0;
        _out.WriteLine();
        if (!result.Passed || undated > 0)
        {
            _out.WriteLine($"{(result.Passed ? "The vectors passed" : "The check of the vectors FAILED")}{(undated > 0 ? $"{(result.Passed ? ", but" : ", and")} {undated} timestamp check(s) FAILED" : "")}.");
            return 1;
        }
        int count = receipt!.Receipt.Texts.Count;
        _out.WriteLine($"All {count} vector(s) are the ones in the receipt. " + (replay == "none"
            ? $"None was recomputed{(withTexts ? "" : ", and the texts were not checked")}."
            : recomputed == count ? "Every one was recomputed." : $"Recomputed {recomputed} of them."));
        return 0;
    }

    // Checks that the options name one model that makes vectors, before anything is read.
    private void CheckVectorModel(string otherwise = "")
    {
        CheckModelChoice(["--model", "--synthetic"], otherwise);
        OnlyWith("--model", Given("--model"), "--tokenizer");
        // Nothing else says that a llama2.c model, which --model alone would be, isn't one that makes vectors.
        if (Given("--model")) Need("--config", "the model's config.json");
        NotTogether("--texts", "--text");
    }

    private List<(string Id, string Text)> GivenTexts() => _options.Value("--text") is string one ? [("text", one)] : ReadTexts(Need("--texts"));

    private static int[] Encode(TextCodec tokenizer, (string Id, string Text) t)
    {
        try { return tokenizer.Encode(t.Text); }
        catch (ArgumentException e) { throw new InvalidDataException($"Text {t.Id}: {e.Message.Replace($" (Parameter '{e.ParamName}')", "")}", e); }
    }

    // The lines that embed writes, read one at a time because a file of many vectors can be larger than memory. They may be spaced
    // differently, but a field that the receipt doesn't cover is refused, so that nobody takes it for checked.
    private static IEnumerable<TextVector> ReadVectors(string file)
    {
        foreach ((int number, ReadOnlyMemory<byte> line) in Lines(file, MaxSmallFile))
            if (!line.Span.Trim(" \t\r"u8).IsEmpty) yield return ParseVector(line, $"{file}, line {number}");
    }

    private static TextVector ParseVector(ReadOnlyMemory<byte> line, string where)
    {
        try
        {
            using JsonDocument doc = JsonDocument.Parse(line, new JsonDocumentOptions { AllowDuplicateProperties = false });
            JsonElement o = doc.RootElement;
            if (o.ValueKind == JsonValueKind.Object && o.EnumerateObject().Count() == 3
                && o.TryGetProperty("id", out JsonElement id) && id.ValueKind == JsonValueKind.String
                && o.TryGetProperty("tokens", out JsonElement tokens) && tokens.ValueKind == JsonValueKind.Number && tokens.TryGetInt32(out int count)
                && o.TryGetProperty("vector", out JsonElement vector) && vector.ValueKind == JsonValueKind.Array)
            {
                int[] numbers = new int[vector.GetArrayLength()];
                int n = 0;
                foreach (JsonElement v in vector.EnumerateArray())
                {
                    if (v.ValueKind != JsonValueKind.Number || !v.TryGetInt32(out numbers[n])) break;
                    n++;
                }
                if (n == numbers.Length) return new TextVector(id.GetString()!, count, numbers);
            }
        }
        catch (JsonException e) { throw new InvalidDataException($"{where}: this is not a JSON object on one line.", e); }
        catch (InvalidOperationException e) { throw new InvalidDataException($"{where}: a string isn't valid Unicode.", e); }
        throw new InvalidDataException($"{where}: it must be a JSON object with \"id\", \"tokens\" and \"vector\", as embed writes it, and nothing else.");
    }

    // A file's lines and their numbers, without the byte order mark that some editors add.
    private static IEnumerable<(int Number, ReadOnlyMemory<byte> Line)> Lines(string file, int most)
    {
        using FileStream f = File.OpenRead(file);
        var line = new MemoryStream();
        byte[] buffer = new byte[1 << 16];
        int number = 1;
        ReadOnlyMemory<byte> Take()
        {
            ReadOnlyMemory<byte> bytes = line.ToArray();
            line.SetLength(0);
            return number == 1 && bytes.Span.StartsWith("\uFEFF"u8) ? bytes[3..] : bytes;
        }
        for (int n; (n = f.Read(buffer, 0, buffer.Length)) > 0;)
        {
            for (int at = 0; at < n;)
            {
                int end = Array.IndexOf(buffer, (byte)'\n', at, n - at), stop = end < 0 ? n : end;
                if (line.Length + stop - at > most) throw new InvalidDataException($"{file}, line {number}: it is too long, at most {most} bytes are read.");
                line.Write(buffer, at, stop - at);
                at = stop + 1;
                if (end < 0) break;
                yield return (number, Take());
                number++;
            }
        }
        if (line.Length > 0) yield return (number, Take());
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
                if (!ids.Add(id)) throw Wrong("its id is used twice.");
                texts.Add((id, Field("text")));
            }
            catch (JsonException e) { throw Wrong("this is not a JSON object on one line.", e); }
            catch (InvalidOperationException e) { throw Wrong("a string isn't valid Unicode.", e); } // bad UTF-8, or half of a surrogate pair
        }
        return texts.Count > 0 ? texts : throw new InvalidDataException($"{file} has no texts.");
    }
}
