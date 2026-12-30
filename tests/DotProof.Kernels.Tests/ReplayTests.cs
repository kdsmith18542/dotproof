using DotProof.Model;
using DotProof.Model.Conformance;
using DotProof.Receipts;
using DotProof.Receipts.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>
/// Full replay in batches: the same logits as generating the tokens one at a time, and the same verdict, with the same
/// message, as a verifier that generates the whole run again.
/// </summary>
public class ReplayTests
{
    private static readonly ReceiptSigningKey Key = ReceiptSigningKey.Generate();

    // Batches that end inside the 10-token prompt, on its last token, just past it and far past it, and the default.
    private static readonly int[] Batches = [1, 3, 10, 11, 32, 1000, 0];

    [Fact]
    public void Replay_gives_the_logits_of_the_run_on_every_path_batch_and_thread_count()
    {
        int[] prompt = SyntheticCheck.Prompt;
        var expected = new List<int[]>();
        int[] generated = Generator.Run(new Transformer(SyntheticCheck.Model), prompt, SyntheticCheck.Steps, new Sampler(), stopAtBos: false,
            onLogits: (_, logits) => expected.Add(logits.ToArray())).Tokens;
        foreach (IsaPath path in Int8MatMul.SupportedPaths())
        {
            foreach (int batch in Batches)
            {
                foreach (int threads in new[] { 1, 4 })
                {
                    var t = new Transformer(SyntheticCheck.Model, path, threads, prompt.Length + generated.Length - 1);
                    int next = 0;
                    Generator.Replay(t, prompt, generated, batch, (i, logits) =>
                    {
                        Assert.Equal(next++, i);
                        Assert.True(logits.SequenceEqual(expected[i]), $"{path}, batches of {batch}, {threads} threads: step {i} differs");
                        return true;
                    });
                    Assert.Equal(expected.Count, next);
                }
            }
        }
    }

    [Fact]
    public void Replay_stops_when_told_and_a_single_step_needs_only_the_prompt()
    {
        var t = new Transformer(SyntheticCheck.Model, maxPositions: SyntheticCheck.Prompt.Length);
        int seen = 0;
        Generator.Replay(t, SyntheticCheck.Prompt, [7], 0, (_, _) => { seen++; return true; });
        Assert.Equal(1, seen);
        Generator.Replay(new Transformer(SyntheticCheck.Model), SyntheticCheck.Prompt, [7, 8, 9, 10], 0, (i, _) => { seen++; return i < 1; });
        Assert.Equal(3, seen);
        Assert.Throws<ArgumentException>(() => Generator.Replay(t, SyntheticCheck.Prompt, [], 0, (_, _) => true));
        Assert.Throws<ArgumentException>(() => Generator.Replay(t, [], [7], 0, (_, _) => true));
        Assert.Throws<ArgumentOutOfRangeException>(() => Generator.Replay(t, SyntheticCheck.Prompt, [7, 8], 0, (_, _) => true)); // one position too many
    }

    [Fact]
    public void Batch_logits_are_read_only_from_a_finished_batch()
    {
        var t = new Transformer(SyntheticCheck.Model);
        var logits = new int[SyntheticModel.Vocab];
        Assert.Throws<ArgumentOutOfRangeException>(() => t.BatchLogits(0, logits)); // nothing has run
        t.Forward([1, 5, 77], 0, []);
        t.BatchLogits(2, logits);
        Assert.Throws<ArgumentOutOfRangeException>(() => t.BatchLogits(3, logits));
        Assert.Throws<ArgumentOutOfRangeException>(() => t.BatchLogits(-1, logits));
        Assert.Throws<ArgumentException>(() => t.BatchLogits(0, new int[SyntheticModel.Vocab - 1]));
        Assert.Throws<ArgumentOutOfRangeException>(() => t.Forward([1, SyntheticModel.Vocab], 3, [])); // fails partway
        Assert.Throws<ArgumentOutOfRangeException>(() => t.BatchLogits(0, logits));
    }

    [Fact]
    public void A_false_step_anywhere_gets_the_same_answer_as_generating_the_run_again()
    {
        foreach ((ReceiptModel model, ReceiptChain honest) in new[]
        {
            (Gate3Check.Synthetic, Gate3Check.SyntheticGreedy(IsaPath.Scalar)),
            (Gate3Check.Synthetic, Gate3Check.SyntheticSampled(IsaPath.Scalar)),
            (Gate3Check.SyntheticSettings, Gate3Check.SettingsGreedy(IsaPath.Scalar)), // ends at a stop token
            (Gate3Check.SyntheticSettings, Gate3Check.SettingsSampled(IsaPath.Scalar)),
            (Gate3Check.SyntheticSplit, Gate3Check.SplitGreedy(IsaPath.Scalar)),
        })
        {
            IsaPath path = Int8MatMul.SupportedPaths().Last();
            int n = honest.Steps.Count, k = 0;
            ReceiptHeader h = honest.Header;
            ReceiptChain again = Recorder.Record(model, h.PromptTokens, h.MaxNewTokens, h.TemperatureQ16, h.Seed, h.StopTokens, path);
            Assert.Null(Difference(honest, again));
            foreach (int at in Enumerable.Range(0, n))
            {
                int token = (honest.Steps[at].Token + 1) % model.Model.Config.VocabSize;
                ReceiptStep[] logits = [.. honest.Steps], tokens = [.. honest.Steps];
                logits[at] = logits[at] with { LogitsSha256 = new byte[32] };
                tokens[at] = tokens[at] with { Token = token };
                if (at + 1 < n) tokens[at + 1] = tokens[at + 1] with { InputToken = token };
                foreach (ReceiptChain lie in new[] { honest with { Steps = logits }, honest with { Steps = tokens }, Gate3Check.Forge(model, honest, at, token) })
                {
                    if (Verifier.CheckStructure(lie) is not null) continue; // refused before any replay
                    int batch = Batches[k++ % Batches.Length];
                    string? expected = Difference(lie, again); // no lie changes the header, so this is the run for each
                    VerifyResult v = Verifier.Verify(Key.Seal(lie), new VerifyOptions([Key.PublicKey], model, ReplayMode.Full, Path: path, PrefillChunk: batch));
                    Assert.StartsWith($"step {at}:", expected);
                    Assert.False(v.Passed);
                    Assert.Equal("replay", v.FirstFailure!.Name);
                    Assert.Equal(expected, v.FirstFailure.Detail);
                }
            }
            Assert.True(k > n, $"only {k} false receipts reached the replay");
        }
    }

    [Fact]
    public void A_run_that_fills_the_context_verifies_and_its_false_versions_do_not()
    {
        ReceiptModel model = Gate3Check.Synthetic;
        ReceiptChain full = Recorder.Record(model, SyntheticCheck.Prompt, 1000, SyntheticCheck.SampledTemperatureQ16, SyntheticCheck.SampledSeed, stopAtBos: false);
        Assert.Equal(StopReason.ContextFull, full.End.Reason);
        Assert.Equal(SyntheticModel.SeqLen - SyntheticCheck.Prompt.Length + 1, full.Steps.Count);
        VerifyResult Verify(ReceiptChain c, int batch) =>
            Verifier.Verify(Key.Seal(c), new VerifyOptions([Key.PublicKey], model, ReplayMode.Full, PrefillChunk: batch));
        foreach (int batch in Batches)
        {
            Assert.True(Verify(full, batch).Passed);
            // Cut one step short, but still claiming a full context; and the last token, which no later step reads, changed.
            int n = full.Steps.Count;
            Assert.False(Verify(new ReceiptChain(full.Header, [.. full.Steps.Take(n - 1)], new ReceiptEnd(n - 1, StopReason.ContextFull)), batch).Passed);
            ReceiptStep last = full.Steps[^1];
            VerifyResult v = Verify(full with { Steps = [.. full.Steps.Take(n - 1), last with { Token = last.Token == 0 ? 1 : 0 }] }, batch);
            Assert.StartsWith($"step {n - 1}: the run picks token {last.Token}", v.FirstFailure!.Detail);
        }
    }

    // What a full replay reported before it ran in batches: it generated the whole run again from the header, one token
    // at a time, and compared. Null if the receipt is that run's.
    private static string? Difference(ReceiptChain chain, ReceiptChain again)
    {
        for (int i = 0; i < Math.Min(chain.Steps.Count, again.Steps.Count); i++)
        {
            ReceiptStep claimed = chain.Steps[i], actual = again.Steps[i];
            if (!claimed.LogitsSha256.AsSpan().SequenceEqual(actual.LogitsSha256)) return $"step {i}: the logits recomputed here differ from the receipt's";
            if (claimed.Token != actual.Token) return $"step {i}: the run picks token {actual.Token}; the receipt says {claimed.Token}";
        }
        return again.HeadHash().AsSpan().SequenceEqual(chain.HeadHash()) ? null : "the recomputed chain differs";
    }
}
