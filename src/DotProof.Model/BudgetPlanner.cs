namespace DotProof.Model;

/// <summary>A generation to plan for.</summary>
/// <param name="PromptTokens">Prompt length, including BOS.</param>
/// <param name="MaxNewTokens">Most tokens to generate (at least 1).</param>
/// <param name="Sampling">True if a temperature above 0 is used; the sampler then needs two vocabulary-sized buffers.</param>
/// <param name="MaxThreads">Threads the transformer may use; attention holds its own scores and probabilities for each (see <see cref="Transformer.AttentionThreads"/>).</param>
/// <param name="Replay">
/// True for a verifier's full replay of a receipt with <paramref name="MaxNewTokens"/> steps. Its generated tokens are
/// known, so they run in batches with the prompt (see <see cref="Generator.Replay"/>): the same multiply-adds in fewer forward passes.
/// </param>
public sealed record RunShape(int PromptTokens, int MaxNewTokens, bool Sampling = false, int MaxThreads = 1, bool Replay = false);

/// <summary>Limits a plan has to keep to.</summary>
/// <param name="MemoryBytes">Most bytes of weights and buffers to hold at once (see <see cref="MemoryUse"/> for what counts).</param>
/// <param name="MaxMacs">Most multiply-adds (int8 matrix multiplies plus attention) the whole run may do, or null for no limit.</param>
public sealed record Budget(long MemoryBytes, long? MaxMacs = null);

/// <summary>
/// Bytes DotProof holds for a run, part by part. These are the large arrays DotProof allocates itself; the .NET
/// runtime, the program, the tokenizer, the manifest and per-step receipt records come on top.
/// </summary>
public sealed record MemoryUse(
    long Embedding, long Classifier, long FinalNorm, long ResidentLayers, long LayerBuffer, long TileBuffer,
    long KeyValueCache, long Activations, long Scratch, long Logits, long Sampler)
{
    /// <summary>What <see cref="TiledWeights.WeightBytes"/> reports.</summary>
    public long Weights => Embedding + Classifier + FinalNorm + ResidentLayers + LayerBuffer + TileBuffer;

    /// <summary>What <see cref="Transformer.BufferBytes"/> reports after the run.</summary>
    public long Transformer => KeyValueCache + Activations + Scratch;

    public long Total => Weights + Transformer + Logits + Sampler;
}

/// <summary>
/// A plan for one run under a budget: how many layers to keep in memory, how many prompt tokens to run per batch and
/// how many key/value positions to hold, with what that costs. Every plan gives the same bits; plans differ only in
/// memory and in how much is read from the tile store.
/// </summary>
/// <param name="Fits">Whether the run fits the budget. If not, <paramref name="Reason"/> says why and the other numbers are for the smallest plan.</param>
/// <param name="MinimumBytes">The least memory any plan for this run needs (no resident layers, one prompt token per batch).</param>
/// <param name="PrefillChunk">Prompt tokens per batch; for a replay, tokens per batch, generated ones included.</param>
/// <param name="ForwardCalls">Forward passes the longest run makes: one per prompt batch and one per generated token after the first, or for a replay one per batch.</param>
/// <param name="RunBytesRead">Bytes read from the tile store to set up and run the longest run.</param>
/// <param name="RunTilesRead">Tiles read to set up and run the longest run.</param>
/// <param name="CheckBytesRead">Bytes read by one full check of the tiles (<see cref="TiledWeights.Sha256"/>), which recording and verifying a receipt do once.</param>
/// <param name="CheckTilesRead">Tiles read by that check.</param>
/// <param name="MatMulMacs">Multiply-adds in matrices. This, the other counts and their sums are <see cref="long.MaxValue"/> if they are larger than that, and then fit no limit.</param>
/// <param name="AttentionMacs">Multiply-adds in attention.</param>
/// <param name="MaxNewTokensWithinMacs">With a MAC limit: the most tokens that fit it (0 if not even one does); otherwise the longest run.</param>
public sealed record BudgetPlan(
    bool Fits, string Reason, int ResidentLayers, int PrefillChunk, int Positions, MemoryUse Memory, long MinimumBytes,
    long MatMulMacs, long AttentionMacs, long ForwardCalls, long RunBytesRead, long RunTilesRead, long CheckBytesRead, long CheckTilesRead,
    int MaxNewTokensWithinMacs)
{
    public long TotalMacs => BudgetPlanner.Saturate((Int128)MatMulMacs + AttentionMacs);
}

/// <summary>
/// Plans a run of a tiled model (<see cref="TiledWeights"/>) under a memory budget and, optionally, a compute budget,
/// and predicts exactly what the run will hold and read. Predictions are for the longest run: generation that stops
/// early at BOS does less.
/// </summary>
/// <remarks>
/// <para>
/// The planner keeps as many layers in memory as fit, because every layer not kept is read from the store again on
/// each forward pass (unless only one is streamed). With the layers settled, it runs as many prompt tokens per batch
/// as fit, since activation buffers grow with the batch. For a verifier's replay (<see cref="RunShape.Replay"/>) a batch
/// can take generated tokens too, up to <see cref="Generator.ReplayBatch"/>. The key/value cache holds only the positions the run can
/// reach (<see cref="Generator.PositionsNeeded"/>).
/// </para>
/// <para>
/// The memory numbers are exact for DotProof's own arrays: <see cref="TiledWeights.WeightBytes"/>,
/// <see cref="Transformer.BufferBytes"/>, the logits and the sampler's buffers add up to <see cref="MemoryUse.Total"/>,
/// which Gate 4 checks.
/// </para>
/// </remarks>
public static class BudgetPlanner
{
    public static BudgetPlan Plan(ModelManifest manifest, RunShape run, Budget budget)
    {
        ArgumentNullException.ThrowIfNull(manifest);
        return Plan(manifest.Config, manifest.TileBytes, run, budget);
    }

    public static BudgetPlan Plan(ModelConfig c, int tileBytes, RunShape run, Budget budget)
    {
        ArgumentNullException.ThrowIfNull(c);
        ArgumentNullException.ThrowIfNull(budget);
        if (c.Problem() is string problem) throw new ArgumentException($"The config can't be run: {problem}.", nameof(c));
        if (TileLayout.TileBytesProblem(tileBytes) is string tileProblem) throw new ArgumentException($"{tileProblem}, not {tileBytes}.", nameof(tileBytes));
        CheckShape(run);
        ArgumentOutOfRangeException.ThrowIfNegative(budget.MemoryBytes);

        int p = run.PromptTokens;
        long minimum = Memory(c, tileBytes, run, 0, 1).Total;
        if (p > c.SeqLen) return Describe(c, tileBytes, run, budget, 0, 1, false, TooLong(c, run), minimum);

        // Most resident layers first, then the largest prompt batch that still fits.
        for (int resident = c.Layers; resident >= 0; resident--)
        {
            if (Memory(c, tileBytes, run, resident, 1).Total > budget.MemoryBytes) continue;
            int lo = 1, hi = run.Replay ? Math.Min(BatchableTokens(c, run), Generator.ReplayBatch) : p;
            while (lo < hi)
            {
                int mid = lo + (hi - lo + 1) / 2;
                if (Memory(c, tileBytes, run, resident, mid).Total <= budget.MemoryBytes) lo = mid;
                else hi = mid - 1;
            }
            BudgetPlan plan = Describe(c, tileBytes, run, budget, resident, lo, true, "fits", minimum);
            if (budget.MaxMacs is long cap && !FitsMacs(plan.TotalMacs, cap))
                return plan with
                {
                    Fits = false,
                    Reason = plan.MaxNewTokensWithinMacs == 0
                        ? $"the prompt and one token take {Macs(c, p, 1).Total} multiply-adds; the limit is {cap}"
                        : $"{plan.TotalMacs} multiply-adds for {Steps(c, run)} tokens is over the limit of {cap}; {plan.MaxNewTokensWithinMacs} tokens fit",
                };
            return plan;
        }
        return Describe(c, tileBytes, run, budget, 0, 1, false, $"needs at least {minimum} bytes; the budget is {budget.MemoryBytes}", minimum);
    }

    /// <summary>
    /// The plan with exactly <paramref name="residentLayers"/> resident layers and prompt batches of
    /// <paramref name="prefillChunk"/> tokens, with its predicted memory, compute and store reads, whatever the budget.
    /// It fits unless the prompt is longer than the model's context.
    /// </summary>
    public static BudgetPlan PlanFor(ModelManifest manifest, RunShape run, int residentLayers, int prefillChunk)
    {
        ArgumentNullException.ThrowIfNull(manifest);
        CheckShape(run);
        ModelConfig c = manifest.Config;
        if (c.Problem() is string problem) throw new ArgumentException($"The config can't be run: {problem}.", nameof(manifest));
        if (TileLayout.TileBytesProblem(manifest.TileBytes) is string tileProblem) throw new ArgumentException($"{tileProblem}, not {manifest.TileBytes}.", nameof(manifest));
        ArgumentOutOfRangeException.ThrowIfNegative(residentLayers);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(residentLayers, c.Layers);
        ArgumentOutOfRangeException.ThrowIfLessThan(prefillChunk, 1);
        long minimum = Memory(c, manifest.TileBytes, run, 0, 1).Total;
        return Describe(c, manifest.TileBytes, run, new Budget(long.MaxValue), residentLayers, prefillChunk,
            run.PromptTokens <= c.SeqLen, run.PromptTokens <= c.SeqLen ? "as chosen" : TooLong(c, run), minimum);
    }

    private static void CheckShape(RunShape run)
    {
        ArgumentNullException.ThrowIfNull(run);
        ArgumentOutOfRangeException.ThrowIfLessThan(run.PromptTokens, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(run.MaxNewTokens, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(run.MaxThreads, 1);
    }

    private static string TooLong(ModelConfig c, RunShape run) => $"the prompt has {run.PromptTokens} tokens; the model's context is {c.SeqLen}";

    // Tokens known before the run starts, which are the ones that can share a batch.
    private static int BatchableTokens(ModelConfig c, RunShape run) =>
        run.Replay ? Generator.PositionsNeeded(run.PromptTokens, run.MaxNewTokens, c.SeqLen) : run.PromptTokens;

    /// <summary>Exactly what a run holds with this many resident layers and this batch size.</summary>
    public static MemoryUse Memory(ModelConfig c, int tileBytes, RunShape run, int residentLayers, int prefillChunk)
    {
        int positions = Generator.PositionsNeeded(run.PromptTokens, run.MaxNewTokens, c.SeqLen);
        long m = Math.Clamp(prefillChunk, 1, Math.Max(1, BatchableTokens(c, run))); // rows in the largest batch
        long dim = c.Dim, qd = c.QueryDim, kv = c.KvDim, hid = c.HiddenDim, vocab = c.VocabSize;
        long matrix = vocab * dim + 8 * vocab;
        long layer = TileLayout.LayerBytes(c);
        long widest = Math.Max(Math.Max(dim, qd), hid);
        int halves = c.Settings.ActivationBits / 8; // int8 rows the multiply takes per input row
        return new MemoryUse(
            Embedding: matrix,
            Classifier: c.SharedClassifier ? 0 : matrix,
            FinalNorm: 4 * dim,
            ResidentLayers: residentLayers * layer,
            LayerBuffer: residentLayers < c.Layers ? layer : 0,
            TileBuffer: TileLayout.LargestTile(c, tileBytes),
            KeyValueCache: 2L * 4 * c.Layers * positions * kv,
            Activations: 4 * m * (3 * dim + 2 * qd + 2 * kv + 2 * hid) + 2L * 4 * positions * Transformer.AttentionThreads(c, run.MaxThreads),
            // The multiply's scratch: int8 inputs (rows × widest input), one int64 per row, int32 outputs (rows × widest output, or the vocabulary for the classifier).
            Scratch: halves * m * widest + 8L * m + 4 * halves * Math.Max(m * widest, vocab),
            Logits: 4 * vocab,
            Sampler: run.Sampling ? 2 * 4 * vocab : 0);
    }

    /// <summary>The count, or <see cref="long.MaxValue"/> if it is larger. A count that wrapped around could pass a limit.</summary>
    internal static long Saturate(Int128 count) => count > long.MaxValue ? long.MaxValue : (long)count;

    /// <summary>Whether a number of multiply-adds is within a limit. One too large to count never is, even if there is no higher limit.</summary>
    internal static bool FitsMacs(long macs, long limit) => macs <= limit && macs < long.MaxValue;

    /// <summary>Multiply-adds for a run that processes a <paramref name="promptTokens"/>-token prompt and generates <paramref name="steps"/> tokens.</summary>
    public static (long MatMul, long Attention, long Total) Macs(ModelConfig c, int promptTokens, int steps)
    {
        long rows = (long)promptTokens + steps - 1; // the last token is sampled, never run
        return Forward(c, rows, logitsComputed: steps);
    }

    /// <summary>
    /// Multiply-adds to recompute receipt step <paramref name="step"/> on its own: one forward pass over its
    /// (<paramref name="promptTokens"/> + step)-token prefix, as <c>ReplayMode.Steps</c> does.
    /// </summary>
    public static long StepMacs(ModelConfig c, int promptTokens, int step) => Forward(c, (long)promptTokens + step, logitsComputed: 1).Total;

    private static (long MatMul, long Attention, long Total) Forward(ModelConfig c, long rows, long logitsComputed)
    {
        Int128 dim = c.Dim, qd = c.QueryDim, kv = c.KvDim, hid = c.HiddenDim;
        Int128 perRow = c.Layers * (2 * qd * dim + 2 * kv * dim + 3 * dim * hid);
        Int128 matMul = (rows * perRow + logitsComputed * c.VocabSize * dim) * (c.Settings.ActivationBits / 8);
        Int128 attention = c.Layers * 2 * qd * ((Int128)rows * (rows + 1) / 2); // row at position t attends to t + 1 positions
        return (Saturate(matMul), Saturate(attention), Saturate(matMul + attention));
    }

    /// <summary>Tokens the longest run generates: the limit, or fewer if the context fills first.</summary>
    public static int Steps(ModelConfig c, RunShape run) => (int)Math.Min(run.MaxNewTokens, (long)c.SeqLen - run.PromptTokens + 1);

    private static BudgetPlan Describe(ModelConfig c, int tileBytes, RunShape run, Budget budget, int resident, int chunk, bool fits, string reason, long minimum)
    {
        int p = run.PromptTokens;
        int steps = Math.Max(1, Steps(c, run));
        int known = BatchableTokens(c, run);
        chunk = Math.Clamp(chunk, 1, known);
        long calls = ((long)known + chunk - 1) / chunk + (run.Replay ? 0 : steps - 1);
        (long matMul, long attention, _) = Macs(c, p, steps);

        // Store reads: the always-resident tensors and resident layers once, then the streamed layers.
        var tensors = TileLayout.Tensors(c);
        long Bytes(int i) => TileLayout.TensorBytes(tensors[i].Kind, tensors[i].Rows, tensors[i].Cols);
        long Tiles(int i) => TileLayout.Count(tensors[i].Kind, tensors[i].Rows, tensors[i].Cols, tileBytes).Tiles;
        int[] fixedParts = c.SharedClassifier ? [0, tensors.Count - 2] : [0, tensors.Count - 2, tensors.Count - 1];
        long layerBytes = TileLayout.LayerBytes(c);
        long layerTiles = Enumerable.Range(TileLayout.FirstTensorOfLayer(c, 0), TileLayout.TensorsPerLayer(c)).Sum(Tiles);
        int streamed = c.Layers - resident;
        long loads = streamed == 0 ? 0 : streamed == 1 ? 1 : streamed * calls;
        long runBytes = Saturate(fixedParts.Sum(Bytes) + (Int128)(resident + loads) * layerBytes);
        long runTiles = Saturate(fixedParts.Sum(Tiles) + (Int128)(resident + loads) * layerTiles);
        long checkBytes = Enumerable.Range(0, tensors.Count).Sum(Bytes);
        long checkTiles = Enumerable.Range(0, tensors.Count).Sum(Tiles);

        int withinMacs = steps;
        if (budget.MaxMacs is long cap)
        {
            int lo = 0, hi = steps;
            while (lo < hi)
            {
                int mid = lo + (hi - lo + 1) / 2;
                if (FitsMacs(Macs(c, p, mid).Total, cap)) lo = mid;
                else hi = mid - 1;
            }
            withinMacs = lo;
        }

        return new BudgetPlan(fits, reason, resident, chunk, Generator.PositionsNeeded(p, run.MaxNewTokens, c.SeqLen),
            Memory(c, tileBytes, run, resident, chunk), minimum, matMul, attention, calls, runBytes, runTiles, checkBytes, checkTiles, withinMacs);
    }
}

/// <summary>Picks receipt steps for a verifier to recompute within a compute budget.</summary>
public static class SpotCheck
{
    /// <summary>
    /// Picks steps of a <paramref name="steps"/>-step receipt to recompute on their own (<c>ReplayMode.Steps</c>),
    /// in an order drawn from <paramref name="seed"/>, keeping each that still fits <paramref name="macBudget"/>.
    /// The seed should be the verifier's own randomness, so the signer can't know which steps will be checked.
    /// Returns the chosen steps in order and their total multiply-adds.
    /// </summary>
    public static (int[] Steps, long Macs) Pick(ModelConfig c, int promptTokens, int steps, long macBudget, ulong seed)
    {
        int[] order = Shuffle(steps, seed);
        var chosen = new List<int>();
        long used = 0;
        foreach (int s in order)
        {
            long cost = BudgetPlanner.StepMacs(c, promptTokens, s);
            if (!BudgetPlanner.FitsMacs(cost, macBudget - used)) continue; // the subtraction can't overflow, unlike used + cost
            used += cost;
            chosen.Add(s);
        }
        chosen.Sort();
        return ([.. chosen], used);
    }

    /// <summary>Picks at most <paramref name="most"/> of <paramref name="count"/> things to check, counted from 0 and in ascending order.</summary>
    public static int[] Pick(int count, int most, ulong seed)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(most);
        return [.. Shuffle(count, seed).Take(most).Order()];
    }

    private static int[] Shuffle(int count, ulong seed)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(count, 0);
        if (seed == 0) seed = 0x9E3779B97F4A7C15UL; // xorshift needs a nonzero state
        int[] order = [.. Enumerable.Range(0, count)];
        for (int i = order.Length - 1; i > 0; i--)
        {
            seed ^= seed >> 12; seed ^= seed << 25; seed ^= seed >> 27;
            int j = (int)((seed * 0x2545F4914F6CDD1DUL) % (ulong)(i + 1));
            (order[i], order[j]) = (order[j], order[i]);
        }
        return order;
    }
}
