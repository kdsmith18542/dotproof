// TEMPORARY: real-model speed, 8-bit (what main runs) against 16-bit, on one machine. Removed before review.
using System.Diagnostics;
using DotProof.Kernels;
using DotProof.Model;
using DotProof.Receipts;
using SmolLM2.Loaded l = SmolLM2.Load("models/smollm2-135m");
IsaPath fast = Int8MatMul.SupportedPaths().Last();
int[] text = [.. File.ReadAllText("tests/DotProof.Kernels.Tests/smollm2-accuracy.txt").ReplaceLineEndings("\n").Split("\n===\n").SelectMany(t => l.Tokenizer.Encode(t.Trim('\n')))];
Console.WriteLine($"SPEED {fast}, {Environment.ProcessorCount} CPUs, {text.Length} tokens");
var models = new[] { 8, 16 }.ToDictionary(b => b, b => new ReceiptModel(l.Model.WithActivationBits(b), new byte[32], new byte[32]));
IsaPath[] paths = args.Length > 0 ? [fast, .. args.Select(Enum.Parse<IsaPath>)] : [fast];
foreach (IsaPath path in paths)
    foreach (int th in path == fast ? new[] { 1, 4 } : [1])
        foreach (int ctx in path == fast ? new[] { 16, 512, 1700 } : [16])
        {
            var best = new Dictionary<int, double> { [8] = 0, [16] = 0 };
            for (int round = 0; round < 3; round++)
                foreach (int b in new[] { 8, 16 })
                {
                    var t = new Transformer(models[b].Model, path, th, ctx + 48);
                    var logits = new int[l.Model.Config.VocabSize];
                    for (int p = 0; p < ctx; p += 128) t.Forward(text.AsSpan(p, Math.Min(128, ctx - p)), p, default);
                    var sw = Stopwatch.StartNew();
                    for (int i = 0; i < 48; i++) t.Forward(text.AsSpan(ctx + i, 1), ctx + i, logits);
                    if (round > 0) best[b] = Math.Max(best[b], 48 / sw.Elapsed.TotalSeconds);
                }
            Console.WriteLine($"SPEED generate {path} {th} thread(s), {ctx} read: 8-bit {best[8]:F1}, 16-bit {best[16]:F1} tokens/s");
        }
var key = ReceiptSigningKey.Generate();
foreach (int n in new[] { 64, 512, 1700 })
{
    var sealedBy = models.ToDictionary(m => m.Key, m => key.Seal(Recorder.Record(m.Value, l.Tokenizer.Encode(SmolLM2.Prompt), n, 0, 0, [], fast, 4)));
    foreach (int th in new[] { 1, 4 })
    {
        var best = new Dictionary<int, double> { [8] = 1e9, [16] = 1e9 };
        for (int round = 0; round < (n > 1000 ? 1 : 2); round++)
            foreach (int b in new[] { 8, 16 })
            {
                var sw = Stopwatch.StartNew();
                VerifyResult v = Verifier.Verify(sealedBy[b], new VerifyOptions([key.PublicKey], models[b], ReplayMode.Full, null, fast, th));
                if (!v.Passed) throw new Exception(v.FirstFailure!.Detail);
                best[b] = Math.Min(best[b], sw.Elapsed.TotalSeconds);
            }
        Console.WriteLine($"SPEED full check {n} tokens, {th} thread(s): 8-bit {best[8]:F2} s, 16-bit {best[16]:F2} s");
    }
}
