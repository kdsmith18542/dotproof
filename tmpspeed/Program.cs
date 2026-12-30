using System.Diagnostics; using System.Runtime.InteropServices; using System.Security.Cryptography; using DotProof.Kernels; using DotProof.Model;
// Temporary: decode and prompt speed of the real model at three context lengths. args: label textfile
using var l = SmolLM2.Load("models/smollm2-135m");
int[] text = l.Tokenizer.Encode(File.ReadAllText(args[1]).Replace("\n===\n", "\n"));
IsaPath path = Int8MatMul.SupportedPaths().Last();
int[] at = [16, 512, 1700]; const int gen = 32; const int batch = 128;
{ var w = new Transformer(l.Model, path, 1, 64); var o = new int[l.Model.Config.VocabSize]; w.Forward(text.AsSpan(0, 16), 0, o); for (int i = 16; i < 40; i++) w.Forward(text.AsSpan(i, 1), i, o); }
foreach (int threads in new[] { 1, Environment.ProcessorCount })
{
    var t = new Transformer(l.Model, path, threads, 1700 + gen); var logits = new int[l.Model.Config.VocabSize]; int pos = 0; using var h = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
    foreach (int n in at)
    {
        int start = pos; var sw = Stopwatch.StartNew();
        while (pos < n) { int m = Math.Min(batch, n - pos); t.Forward(text.AsSpan(pos, m), pos, default); pos += m; }
        double fill = (n - start) / sw.Elapsed.TotalSeconds; sw.Restart();
        for (int i = 0; i < gen; i++, pos++) { t.Forward(text.AsSpan(pos, 1), pos, logits); h.AppendData(MemoryMarshal.AsBytes(logits.AsSpan())); }
        Console.WriteLine($"SPEED {args[0],-6} {path} {threads} threads, after {n,4} tokens: {gen / sw.Elapsed.TotalSeconds,6:F1} tok/s; prompt {start}-{n}: {fill,6:F1} tok/s");
    }
    Console.WriteLine($"SPEED {args[0],-6} {path} {threads} threads logits {Convert.ToHexStringLower(h.GetHashAndReset())[..16]}");
}
