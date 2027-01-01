using DotProof.Kernels;

namespace DotProof.Model;

/// <summary>
/// Runs integer model weights (<see cref="IModelWeights"/>; Llama 2 architecture, as in llama2.c) with integer arithmetic only.
/// </summary>
/// <remarks>
/// <para>
/// Activations are Q16.16 throughout. Each block does: RMSNorm, the q, k and v projections, an RMSNorm of each head's q and k
/// if the model has them (<see cref="ModelSettings.QkNorm"/>), RoPE on q and k
/// (ε, the rotary base and the pair layout come from <see cref="ModelConfig.Settings"/>), causal attention with grouped key/value heads, the output
/// projection and a residual add; then RMSNorm, SiLU(w1·x) × (w3·x), w2 and a second residual add. A final
/// RMSNorm and the classifier give the logits, in Q16.16.
/// </para>
/// <para>
/// Every weight matrix goes through <see cref="Int8MatMul"/> on the chosen <see cref="IsaPath"/> (see
/// <see cref="Linear"/>, which rounds its inputs to 8 or 16 bits as the settings say). Attention's two sums run on the same path (see <see cref="Attention"/>) and are exact: a score is
/// q·k / sqrt(head size), rounded half up to Q16.16; the softmax gives Q2.30 weights; the output is Σ p·v,
/// rounded half up to Q16.16. Heads don't depend on each other, so with more than one thread they are shared out.
/// Residual adds saturate at the int32 range.
/// </para>
/// <para>
/// Integer results don't depend on the order of additions, so every path, thread count and batch split gives the
/// same bits. <see cref="Forward"/> can take several consecutive tokens at once (a prompt); each row is computed
/// exactly as it would be alone.
/// </para>
/// <para>
/// Memory is fixed up front except for the activation buffers, which grow to the largest batch seen. The key/value
/// cache holds <see cref="MaxPositions"/> positions (the model's context length unless a smaller limit is given),
/// so a run that needs fewer positions can use less memory; the results are the same. Each thread that attention may use
/// has its own scores and probabilities (<see cref="AttentionThreads"/>).
/// </para>
/// </remarks>
public sealed class Transformer
{
    public IModelWeights Weights { get; }
    public ModelConfig Config => _c;
    public IsaPath Path { get; }
    public int MaxThreads { get; }

    /// <summary>How many positions the key/value cache holds; <see cref="Forward"/> can't go past it.</summary>
    public int MaxPositions { get; }

    /// <summary>Multiply-adds done by the int8 matrix multiplies so far: rows × in × out per multiply, twice that with 16-bit activations.</summary>
    public long MatMulMacs { get; private set; }

    /// <summary>Multiply-adds done by attention so far (q·k and p·v, head size each, per head and attended position).</summary>
    public long AttentionMacs { get; private set; }

    // Smallest amount of attention work (multiply-adds) worth handing to another thread.
    private const long MinAttentionWorkPerThread = 1L << 17;

    private readonly ModelConfig _c;
    private readonly RopeTable _rope;
    private readonly long _invSqrtHeadQ32;  // floor(2^32 / sqrt(head size))
    private readonly int[] _keyCache;       // [layers, kvHeads, maxPositions, headSize], so a head reads one unbroken run
    private readonly int[] _valueCache;
    private readonly Scratch _scratch = new();
    private int _rows;                      // rows of the last batch whose final activations are still in _x
    private int[] _x = [], _xn = [], _q = [], _k = [], _v = [], _att = [], _o = [], _h1 = [], _h3 = [], _scores = [], _probs = [];

    /// <param name="maxPositions">Positions the key/value cache holds, 1 to the context length; 0 means the context length.</param>
    public Transformer(IModelWeights weights, IsaPath path = IsaPath.Scalar, int maxThreads = 1, int maxPositions = 0)
    {
        ArgumentNullException.ThrowIfNull(weights);
        if (!Int8MatMul.IsSupported(path)) throw new PlatformNotSupportedException($"{path} is not supported on this machine.");
        ArgumentOutOfRangeException.ThrowIfLessThan(maxThreads, 1);
        (Weights, Path, MaxThreads, _c) = (weights, path, maxThreads, weights.Config);
        if (_c.Problem() is string problem) throw new ArgumentException($"Unsupported config: {problem}.", nameof(weights));
        ArgumentOutOfRangeException.ThrowIfNegative(maxPositions);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(maxPositions, _c.SeqLen);
        MaxPositions = maxPositions == 0 ? _c.SeqLen : maxPositions;
        _rope = new RopeTable(_c.HeadSize, _c.Settings.RopeBase, _c.Settings.RopeLayout);
        _invSqrtHeadQ32 = Attention.InverseSqrtQ32(_c.HeadSize);
        _keyCache = new int[(long)_c.Layers * MaxPositions * _c.KvDim];
        _valueCache = new int[_keyCache.Length];
    }

    /// <summary>
    /// Runs <paramref name="tokens"/> at positions <paramref name="position"/>, <paramref name="position"/> + 1, ...
    /// (every earlier position must already have run) and writes the last token's logits, Q16.16, to
    /// <paramref name="logits"/> (vocab size). An empty <paramref name="logits"/> skips the final norm and the
    /// classifier, for the parts of a prompt whose logits nobody reads; <see cref="BatchLogits"/> can still compute any
    /// of them until the next call.
    /// </summary>
    public void Forward(ReadOnlySpan<int> tokens, int position, Span<int> logits)
    {
        int m = tokens.Length, dim = _c.Dim, qDim = _c.QueryDim, kvDim = _c.KvDim, hid = _c.HiddenDim, hs = _c.HeadSize;
        if (m == 0) throw new ArgumentException("No tokens.", nameof(tokens));
        if (position < 0 || position + m > MaxPositions)
            throw new ArgumentOutOfRangeException(nameof(position), MaxPositions == _c.SeqLen ? "Past the model's context length." : $"Past the {MaxPositions} positions this transformer holds.");
        if (!logits.IsEmpty && logits.Length != _c.VocabSize) throw new ArgumentException("Logits length differs from the vocabulary.", nameof(logits));
        Ensure(m);
        _rows = 0; // nothing to read until this batch is done

        Span<int> x = _x.AsSpan(0, m * dim);
        QuantMatrix emb = Weights.Embedding;
        for (int r = 0; r < m; r++)
        {
            int t = tokens[r];
            if ((uint)t >= (uint)_c.VocabSize) throw new ArgumentOutOfRangeException(nameof(tokens), $"Token {t} is outside the vocabulary.");
            for (int i = 0; i < dim; i++)
            {
                // value = q × scale / 2^48; in Q16.16 that is q × scale / 2^32, rounded half up.
                x[r * dim + i] = FixedPoint.Saturate(FixedPoint.RoundShift((Int128)emb.Values[t * dim + i] * emb.Scales[t], ExactQuant.ScaleBits - FixedPoint.FracBits));
            }
        }

        Span<int> xn = _xn.AsSpan(0, m * dim);
        Span<int> q = _q.AsSpan(0, m * qDim), k = _k.AsSpan(0, m * kvDim), v = _v.AsSpan(0, m * kvDim);
        Span<int> att = _att.AsSpan(0, m * qDim), o = _o.AsSpan(0, m * dim);
        Span<int> h1 = _h1.AsSpan(0, m * hid), h3 = _h3.AsSpan(0, m * hid);

        for (int l = 0; l < _c.Layers; l++)
        {
            QuantLayer w = Weights.Layer(l);
            Norm(x, w.AttNorm, xn);
            Apply(w.Wq, xn, q, m);
            Apply(w.Wk, xn, k, m);
            Apply(w.Wv, xn, v, m);
            if (_c.Settings.QkNorm)
            {
                Norm(q, w.QNorm!, q);
                Norm(k, w.KNorm!, k);
            }

            long layerBase = (long)l * MaxPositions * kvDim;
            for (int r = 0; r < m; r++)
            {
                int pos = position + r;
                Rope.Apply(q.Slice(r * qDim, qDim), pos, _rope);
                Rope.Apply(k.Slice(r * kvDim, kvDim), pos, _rope);
                for (int h = 0; h < _c.KvHeads; h++)
                {
                    int slot = (int)(layerBase + ((long)h * MaxPositions + pos) * hs);
                    k.Slice(r * kvDim + h * hs, hs).CopyTo(_keyCache.AsSpan(slot, hs));
                    v.Slice(r * kvDim + h * hs, hs).CopyTo(_valueCache.AsSpan(slot, hs));
                }
            }

            Attend(layerBase, position, m);
            Apply(w.Wo, att, o, m);
            AddInPlace(x, o);

            Norm(x, w.FfnNorm, xn);
            Apply(w.W1, xn, h1, m);
            Apply(w.W3, xn, h3, m);
            for (int i = 0; i < h1.Length; i++)
            {
                h1[i] = FixedPoint.Saturate(FixedPoint.RoundShift((long)Silu.Apply(h1[i]) * h3[i], FixedPoint.FracBits));
            }
            Apply(w.W2, h1, o, m);
            AddInPlace(x, o);
        }

        _rows = m;
        if (!logits.IsEmpty) BatchLogits(m - 1, logits);
    }

    /// <summary>
    /// Writes to <paramref name="logits"/> (vocab size) the logits, Q16.16, of token <paramref name="row"/> of the last
    /// <see cref="Forward"/> batch: what <see cref="Forward"/> would have given had the batch ended there. A verifier
    /// reads a whole batch this way with room for one row of logits.
    /// </summary>
    public void BatchLogits(int row, Span<int> logits)
    {
        CheckRow(row);
        if (logits.Length != _c.VocabSize) throw new ArgumentException("Logits length differs from the vocabulary.", nameof(logits));
        Span<int> normed = _xn.AsSpan(0, _c.Dim);
        FinalNorm(row, normed);
        Apply(Weights.Classifier, normed, logits, 1);
    }

    /// <summary>
    /// Writes to <paramref name="hidden"/> (the model's width) what the classifier would read for token <paramref name="row"/>
    /// of the last <see cref="Forward"/> batch: its activations after the final norm, Q16.16. See <see cref="Embedder"/>.
    /// </summary>
    public void BatchHidden(int row, Span<int> hidden)
    {
        CheckRow(row);
        if (hidden.Length != _c.Dim) throw new ArgumentException("Length differs from the model's width.", nameof(hidden));
        FinalNorm(row, hidden);
    }

    private void CheckRow(int row)
    {
        if ((uint)row >= (uint)_rows) throw new ArgumentOutOfRangeException(nameof(row), $"The last batch has {_rows} token(s).");
    }

    private void FinalNorm(int row, Span<int> normed) =>
        RmsNorm.Apply(_x.AsSpan(row * _c.Dim, _c.Dim), Weights.FinalNorm, _c.Settings.NormEpsilonQ32, normed);

    /// <summary>
    /// Bytes of the buffers this transformer holds now: the key/value cache, the activation buffers and the matrix
    /// multiply's scratch. Weights are not included; <see cref="BudgetPlanner"/> predicts this number exactly.
    /// </summary>
    public long BufferBytes =>
        4L * (_keyCache.Length + _valueCache.Length + _x.Length + _xn.Length + _q.Length + _k.Length + _v.Length + _att.Length
            + _o.Length + _h1.Length + _h3.Length + _scores.Length + _probs.Length) + _scratch.Bytes;

    private void Apply(QuantMatrix w, ReadOnlySpan<int> x, Span<int> y, int rows)
    {
        bool split = _c.Settings.ActivationBits == 16;
        MatMulMacs += (split ? 2L : 1L) * rows * w.Rows * w.Cols;
        if (split) Linear.ApplySplit(Path, w, x, y, rows, MaxThreads, _scratch);
        else Linear.Apply(Path, w, x, y, rows, MaxThreads, _scratch);
    }

    // Normalizes each run of gains.Length values on its own: a whole row, or one head of it. x and y may be the same.
    private void Norm(ReadOnlySpan<int> x, int[] gains, Span<int> y)
    {
        int d = gains.Length;
        for (int i = 0; i < x.Length; i += d) RmsNorm.Apply(x.Slice(i, d), gains, _c.Settings.NormEpsilonQ32, y.Slice(i, d));
    }

    private static void AddInPlace(Span<int> x, ReadOnlySpan<int> y)
    {
        for (int i = 0; i < x.Length; i++) x[i] = FixedPoint.Saturate((long)x[i] + y[i]);
    }

    private void Ensure(int m)
    {
        if (_x.Length >= m * _c.Dim) return;
        int dim = _c.Dim, qDim = _c.QueryDim;
        _x = new int[m * dim]; _xn = new int[m * dim]; _q = new int[m * qDim]; _att = new int[m * qDim]; _o = new int[m * dim];
        _k = new int[m * _c.KvDim]; _v = new int[m * _c.KvDim];
        _h1 = new int[m * _c.HiddenDim]; _h3 = new int[m * _c.HiddenDim];
        int slots = AttentionThreads(_c, MaxThreads);
        if (_scores.Length < slots * MaxPositions) { _scores = new int[slots * MaxPositions]; _probs = new int[slots * MaxPositions]; }
    }

    /// <summary>
    /// Most threads one layer's attention uses: <paramref name="maxThreads"/>, but no more than the model has heads or 64.
    /// A transformer holds one set of scores and probabilities, two int32 per position, for each.
    /// </summary>
    public static int AttentionThreads(ModelConfig config, int maxThreads) => Math.Min(Math.Min(maxThreads, config.Heads), 64);

    // Causal attention for m rows, from _q and the key/value cache to _att. The work is cut into items, each one head
    // for a run of rows. An item writes only its own outputs, so neither the order nor the thread count changes a bit.
    private void Attend(long layerBase, int position, int m)
    {
        long attended = (long)m * position + (long)m * (m + 1) / 2; // causal: the row at position p attends to p + 1 positions
        long work = 2L * _c.Heads * _c.HeadSize * attended;
        AttentionMacs += work;
        int threads = (int)Math.Clamp(work / MinAttentionWorkPerThread, 1, AttentionThreads(_c, MaxThreads));
        if (threads == 1)
        {
            for (int h = 0; h < _c.Heads; h++) AttendHead(layerBase, position, h, 0, m, 0);
            return;
        }

        // Aim for several items per thread so uneven items still balance; a single row can only be split by head.
        int blocks = Math.Min(m, (4 * threads + _c.Heads - 1) / _c.Heads);
        int items = _c.Heads * blocks, next = 0;
        Parallel.For(0, threads, new ParallelOptions { MaxDegreeOfParallelism = threads }, slot =>
        {
            int item;
            while ((item = Interlocked.Increment(ref next) - 1) < items)
            {
                int b = item % blocks;
                AttendHead(layerBase, position, item / blocks, (int)((long)m * b / blocks), (int)((long)m * (b + 1) / blocks), slot);
            }
        });
    }

    // One head for rows [r0, r1), with the scores and probabilities of the given slot.
    private void AttendHead(long layerBase, int position, int h, int r0, int r1, int slot)
    {
        int qDim = _c.QueryDim, hs = _c.HeadSize;
        int first = (int)(layerBase + (long)(h / (_c.Heads / _c.KvHeads)) * MaxPositions * hs); // this head's keys and values, from position 0
        for (int r = r0; r < r1; r++)
        {
            int length = position + r + 1;
            Span<int> scores = _scores.AsSpan(slot * MaxPositions, length), probs = _probs.AsSpan(slot * MaxPositions, length);
            Attention.Scores(Path, _q.AsSpan(r * qDim + h * hs, hs), _keyCache.AsSpan(first, length * hs), _invSqrtHeadQ32, scores);
            Softmax.Apply(scores, probs);
            Attention.WeightedSum(Path, probs, _valueCache.AsSpan(first, length * hs), _att.AsSpan(r * qDim + h * hs, hs));
        }
    }
}
