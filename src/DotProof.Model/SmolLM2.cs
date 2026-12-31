using System.Security.Cryptography;

namespace DotProof.Model;

/// <summary>
/// SmolLM2-135M, the first general-purpose model DotProof runs: a 135M-parameter Llama from Hugging Face (Apache 2.0,
/// about 270 MB), pinned to one revision of its repository and by the SHA-256 of each file.
/// </summary>
public static class SmolLM2
{
    public const string Revision = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2";
    public const string BaseUrl = $"https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/{Revision}/";
    public const string ConfigFile = "config.json", ModelFile = "model.safetensors", TokenizerFile = "tokenizer.json";
    public const string ModelSha256 = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1";
    public const string ConfigSha256 = "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843";
    public const string TokenizerSha256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c";

    /// <summary>Every file to download, with the SHA-256 it must have.</summary>
    public static IReadOnlyList<(string File, string Sha256)> Files { get; } =
        [(ConfigFile, ConfigSha256), (TokenizerFile, TokenizerSha256), (ModelFile, ModelSha256)];

    /// <summary>The run the golden file pins: greedy, from this prompt, for at most this many tokens.</summary>
    public const string Prompt = "Gravity is";
    public const int Steps = 64;

    /// <summary>The model, ready to run. <paramref name="Weights"/> is the open file, for a <see cref="FloatReference"/>.</summary>
    public sealed record Loaded(HuggingFaceLlama Llama, QuantizedModel Model, HuggingFaceTokenizer Tokenizer, SafetensorsFile Weights) : IDisposable
    {
        public void Dispose() => Weights.Dispose();
    }

    /// <summary>Loads the model from <paramref name="dir"/>, failing if any file's SHA-256 differs from the pinned one.</summary>
    /// <param name="activationBits">16 or 8; see <see cref="ModelSettings.ActivationBits"/>.</param>
    public static Loaded Load(string dir, int activationBits = HuggingFaceLlama.DefaultActivationBits)
    {
        HuggingFaceLlama llama = HuggingFaceLlama.ParseConfig(Gate2.ReadPinned(Path.Combine(dir, ConfigFile), ConfigSha256), activationBits);
        var tokenizer = HuggingFaceTokenizer.Parse(Gate2.ReadPinned(Path.Combine(dir, TokenizerFile), TokenizerSha256), llama.Config.VocabSize);
        SafetensorsFile file = SafetensorsFile.Open(Path.Combine(dir, ModelFile));
        try
        {
            string actual = Convert.ToHexStringLower(file.Sha256());
            if (actual != ModelSha256) throw new InvalidDataException($"{ModelFile} has SHA-256 {actual}, expected {ModelSha256}.");
            return new Loaded(llama, QuantizedModel.FromSafetensors(file, llama.Config), tokenizer, file);
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }

    /// <summary>Downloads whichever files <paramref name="dir"/> doesn't have. A file is only given its name once its SHA-256 matches.</summary>
    public static async Task Fetch(string dir, Action<string> log)
    {
        Directory.CreateDirectory(dir);
        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(10) };
        var wrong = new List<string>();
        foreach ((string file, string sha) in Files)
        {
            string target = Path.Combine(dir, file), partial = target + ".partial";
            if (File.Exists(target)) continue;
            for (int attempt = 1; ; attempt++)
            {
                try
                {
                    using (Stream from = await http.GetStreamAsync(BaseUrl + file))
                    using (Stream to = File.Create(partial))
                        await from.CopyToAsync(to);
                    break;
                }
                catch (Exception e) when (attempt < 4 && (e is HttpRequestException or IOException or TaskCanceledException))
                {
                    log($"Download of {file} failed ({e.Message}); retrying.");
                    await Task.Delay(TimeSpan.FromSeconds(5 * attempt));
                }
            }
            string actual;
            using (Stream s = File.OpenRead(partial)) actual = Convert.ToHexStringLower(await SHA256.HashDataAsync(s));
            if (actual != sha)
            {
                File.Delete(partial);
                wrong.Add($"Downloaded {file} has SHA-256 {actual}, expected {sha}.");
                continue;
            }
            File.Move(partial, target);
            log($"Downloaded {file} ({new FileInfo(target).Length:N0} bytes), SHA-256 matches.");
        }
        if (wrong.Count > 0) throw new InvalidDataException(string.Join(' ', wrong));
    }
}
