using System.Security.Cryptography;
using DotProof.Model;
using DotProof.Model.Conformance;
using DotProof.Receipts;
using DotProof.Receipts.Conformance;

namespace DotProof.Tools;

internal sealed partial class Commands
{
    // Each of these names a model. A command that runs one takes exactly one of them.
    private static readonly string[] ModelChoices = ["--model-dir", "--model", "--synthetic", "--manifest"];

    private const string Stories260KPage = "https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K";

    /// <summary>A model read from its files, or a built-in one.</summary>
    /// <param name="Known">The models that receipts may name: one, or every built-in model for --synthetic. The first is the one to record with.</param>
    /// <param name="Text">The model's tokenizer.</param>
    /// <param name="StopTokens">The tokens the model itself stops at.</param>
    private sealed record FileModel(IReadOnlyList<ReceiptModel> Known, TextCodec Text, IReadOnlyList<int> StopTokens)
    {
        public static FileModel Llama2C(IReadOnlyList<ReceiptModel> known, Tokenizer tokenizer) => new(known, TextCodec.Of(tokenizer), Model.StopTokens.Llama2C);

        /// <summary>The model a receipt names, or the first one if it names none of them, in the arithmetic that the receipt names. An unknown name is refused when the receipt is checked.</summary>
        public ReceiptModel For(byte[] modelSha256, string arithmetic) =>
            (Known.FirstOrDefault(m => m.ModelSha256.AsSpan().SequenceEqual(modelSha256)) ?? Known[0]).WithActivationBits(ModelSettings.ActivationBitsOf(arithmetic));

        /// <summary>The model to record or tile: the first known one, with the --activations given or else its own kind's default.</summary>
        public ReceiptModel Chosen(CommandLine options) => Known[0].WithActivationBits(options.ActivationBits(Known[0].Model.Config.Settings.ActivationBits));
    }

    /// <summary>A tokenizer of either kind.</summary>
    /// <param name="Decode">Text of some tokens, given the token before them.</param>
    /// <param name="EndTokens">How many tokens Encode adds after a text.</param>
    private sealed record TextCodec(Func<string, int[]> Encode, Func<int, IEnumerable<int>, string> Decode, int EndTokens = 0)
    {
        public static TextCodec Of(Tokenizer t) => new(t.Encode, (previous, tokens) => t.Decode(previous, tokens.Where(x => x != Tokenizer.Bos)));

        public static TextCodec Of(HuggingFaceTokenizer t) => new(text => t.Encode(text), (_, tokens) => t.Decode(tokens, atStart: false), t.EndTokens.Count);

        /// <summary>
        /// Reads a llama2.c tokenizer or a tokenizer.json, whichever the file is. A llama2.c file starts with its longest token's
        /// length as an int32, which has a zero byte for any length below 2^24. JSON text has none.
        /// </summary>
        public static TextCodec Parse(byte[] file, int vocabSize) =>
            file.AsSpan(0, Math.Min(4, file.Length)).Contains((byte)0) ? Of(Tokenizer.Parse(file, vocabSize)) : Of(HuggingFaceTokenizer.Parse(file, vocabSize));
    }

    // Checks that the options name exactly one model and go together, before anything is read.
    private void CheckModelChoice(string[] choices, string otherwise = "")
    {
        string[] given = [.. choices.Where(Given)];
        if (given.Length == 0) throw new ArgumentException($"No model is given. Choose one with {string.Join(", ", choices[..^1])} or {choices[^1]}{otherwise}.");
        if (given.Length > 1) throw new ArgumentException($"{given[0]} and {given[1]} can't be used together: each names a model.");
        OnlyWith("--model", Given("--model"), "--config");
        if (Given("--model")) Need("--tokenizer", "the model's tokenizer file");
    }

    private FileModel OpenFileModel()
    {
        if (_options.Has("--synthetic")) return FileModel.Llama2C(Gate3Check.BuiltIn, SyntheticCheck.Tokenizer);
        if (_options.Value("--model-dir") is string dir)
        {
            Gate2.Loaded l;
            try { l = Gate2.Load(dir); }
            catch (Exception e) when (e is FileNotFoundException or DirectoryNotFoundException)
            {
                throw new IOException($"--model-dir {dir} needs {Gate2.ModelFile} and {Gate2.TokenizerFile}. Download both from {Stories260KPage}", e);
            }
            return FileModel.Llama2C([new ReceiptModel(l.Model, Convert.FromHexString(Gate2.ModelSha256), Convert.FromHexString(Gate2.TokenizerSha256))], l.Tokenizer);
        }
        string file = Need("--model");
        byte[] tokenizerFile = File.ReadAllBytes(Need("--tokenizer"));
        if (_options.Value("--config") is string configFile)
        {
            HuggingFaceLlama llama = HuggingFaceLlama.ParseConfig(File.ReadAllBytes(configFile));
            var tokenizer = HuggingFaceTokenizer.Parse(tokenizerFile, llama.Config.VocabSize);
            using ISafetensors weights = ISafetensors.Open(file);
            return new FileModel([ReceiptModel.FromHuggingFace(weights, llama.Config, tokenizerFile)], TextCodec.Of(tokenizer), llama.StopTokens);
        }
        ReceiptModel model = ReceiptModel.FromFiles(File.ReadAllBytes(file), tokenizerFile);
        return FileModel.Llama2C([model], Tokenizer.Parse(tokenizerFile, model.Model.Config.VocabSize));
    }

    // Reads --manifest and checks it against the trusted keys; the tiles in --tiles are checked as they are read.
    private (SealedManifest, ITileStore) OpenTiledModel(IReadOnlyList<ReceiptPublicKey> trusted)
    {
        string file = Need("--manifest");
        SealedManifest manifest = ReadFile(file, ManifestFile.Read, MaxLargeFile);
        VerifyResult v = ManifestVerifier.Verify(manifest, new ManifestVerifyOptions(trusted));
        if (!v.Passed) throw new CheckFailedException($"{file}: the manifest is not trusted, so nothing was run: {v.FirstFailure!.Name}: {v.FirstFailure.Detail}");
        return (manifest, OpenTiles());
    }

    // The tile directory, with the --tile-cache in front of it when given.
    private ITileStore OpenTiles()
    {
        string dir = Need("--tiles", "the directory that holds the tiles");
        if (!Directory.Exists(dir)) throw new DirectoryNotFoundException($"There is no directory {dir}.");
        var store = new DirectoryTileStore(dir);
        return Given("--tile-cache") ? new CachingTileStore(store, Bytes("--tile-cache")) : store;
    }

    private long MemoryBudget() => Given("--memory") ? Bytes("--memory") : long.MaxValue;

    private void PrintCache(ITileStore? store)
    {
        if (store is CachingTileStore c)
            _out.WriteLine($"Tile cache: {c.Hits} hits, {c.UnderlyingTilesRead} tiles ({c.UnderlyingBytesRead} bytes) read from the store, {c.CachedBytes} of {c.CapacityBytes} bytes cached");
    }

    // The tokenizer a manifest names, or null if none is given.
    private TextCodec? TiledTokenizer(ModelManifest m)
    {
        if (_options.Value("--tokenizer") is not string file) return null;
        byte[] bytes = File.ReadAllBytes(file);
        if (!SHA256.HashData(bytes).AsSpan().SequenceEqual(m.TokenizerSha256)) throw new InvalidDataException($"{file} is not the tokenizer the manifest names.");
        return TextCodec.Parse(bytes, m.Config.VocabSize);
    }
}
