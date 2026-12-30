using System.Diagnostics;
using DotProof.Kernels;
using DotProof.Model;
using DotProof.Receipts;
// Temporary: time a full verification of real SmolLM2-135M receipts. Built once against main and once against this branch.
string which = args[0], dir = args[1], work = args[2];
using SmolLM2.Loaded l = SmolLM2.Load(dir);
var model = new ReceiptModel(l.Model, Convert.FromHexString(SmolLM2.ModelSha256), Convert.FromHexString(SmolLM2.TokenizerSha256));
_ = model.QuantizedSha256;
IsaPath path = Int8MatMul.SupportedPaths().Last();
var key = new ReceiptSigningKey(new byte[32], new byte[32]);
int[] prompt = l.Tokenizer.Encode(SmolLM2.Prompt);
foreach (int steps in args[3].Split(',').Select(int.Parse))
{
    string file = Path.Combine(work, $"r{steps}.json");
    if (!File.Exists(file)) File.WriteAllText(file, ReceiptFile.Write(key.Seal(Recorder.Record(model, prompt, steps, 0, 0, [], path, 4))));
    SealedReceipt r = ReceiptFile.Read(File.ReadAllText(file));
    foreach (int threads in new[] { 1, 4 })
    {
        double best = double.MaxValue;
        for (int i = 0; i < (steps < 1000 ? 2 : 1); i++)
        {
            var w = Stopwatch.StartNew();
            VerifyResult v = Verifier.Verify(r, new VerifyOptions([key.PublicKey], model, ReplayMode.Full, null, path, threads));
            best = Math.Min(best, w.Elapsed.TotalSeconds);
            if (!v.Passed) { Console.WriteLine($"FAILED {v.FirstFailure}"); return 1; }
        }
        Console.WriteLine($"SPEED {which} {path} {threads} thread(s), {prompt.Length} + {steps} tokens: {best:F2} s, {steps / best:F1} tokens/s, head {Convert.ToHexStringLower(r.Chain.HeadHash())[..12]}");
    }
}
return 0;
