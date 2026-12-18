using DotProof.Kernels;

namespace DotProof.Model;

/// <summary>
/// Runs a <see cref="QuantizedModel"/> (Llama 2 architecture, as in llama2.c) with integer arithmetic only.
/// </summary>
/// <remarks>
/// <para>
/// Activations are Q16.16 throughout. Each block does: RMSNorm (ε = 1e−5), the q, k and v projections, RoPE
/// (interleaved pairs, base 10000) on q and k, causal attention with grouped key/value heads, the output
/// projection and a residual add; then RMSNorm, SiLU(w1·x) × (w3·x), w2 and a second residual add. A final
/// RMSNorm and the classifier give the logits, in Q16.16.
/// </para>
/// <para>
/// Every weight matrix goes through <see cref="Int8MatMul"/> on the chosen <see cref="IsaPath"/> (see
/// <see cref="Linear"/>). Attention uses exact 128-bit sums of the Q16.16 values: a score is
/// q·k / sqrt(head size), rounded half up to Q16.16; the softmax gives Q2.30 weights; the output is Σ p·v,
/// rounded half up to Q16.16. Residual adds saturate at the int32 range.
/// </para>
/// <para>
/// Integer results don't depend on the order of additions, so every path, thread count and batch split gives the
/// same bits. <see cref="Forward"/> can take several consecutive tokens at once (a prompt); each row is computed
/// exactly as it would be alone.
/// </para>
/// </remarks>
public sealed class Transformer
{
    /// <summary>RMSNorm ε = 1e−5 in Q32.32 (round(1e−5 × 2^32)), as llama2.c uses.</summary>
    public const long EpsilonQ32 = 42950;

    /// <summary>RoPE base used by llama2.c and Llama 2.</summary>
    public const int RopeBase = 10_000;

    public QuantizedModel Model { get; }
    public IsaPath Path { get; }
    public int MaxThreads { get; }

    private readonly ModelConfig _c;
    private readonly RopeTable _rope;
    private readonly ulong _invSqrtHeadQ32; // floor(2^32 / sqrt(head size))
    private readonly int[] _keyCache;       // [layers, seqLen, kvDim]
    private readonly int[] _valueCache;
    private readonly Scratch _scratch = new();
    private int[] _x = [], _xn = [], _q = [], _k = [], _v = [], _att = [], _o = [], _h1 = [], _h3 = [], _scores = [], _probs = [];

    public Transformer(QuantizedModel model, IsaPath path = IsaPath.Scalar, int maxThreads = 1)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (!Int8MatMul.IsSupported(path)) throw new PlatformNotSupportedException($"{path} is not supported on this machine.");
        ArgumentOutOfRangeException.ThrowIfLessThan(maxThreads, 1);
        (Model, Path, MaxThreads, _c) = (model, path, maxThreads, model.Config);
        _rope = new RopeTable(_c.HeadSize, RopeBase, RopeLayout.Interleaved);
        _invSqrtHeadQ32 = RmsNorm.Sqrt((UInt128.One << 64) / (uint)_c.HeadSize);
        _keyCache = new int[(long)_c.Layers * _c.SeqLen * _c.KvDim];
        _valueCache = new int[_keyCache.Length];
    }

    /// <summary>
    /// Runs <paramref name="tokens"/> at positions <paramref name="position"/>, <paramref name="position"/> + 1, ...
    /// (every earlier position must already have run) and writes the last token's logits, Q16.16, to
    /// <paramref name="logits"/> (vocab size).
    /// </summary>
    public void Forward(ReadOnlySpan<int> tokens, int position, Span<int> logits)
    {
        int m = tokens.Length, dim = _c.Dim, kvDim = _c.KvDim, hid = _c.HiddenDim, hs = _c.HeadSize;
        if (m == 0) throw new ArgumentException("No tokens.", nameof(tokens));
        if (position < 0 || position + m > _c.SeqLen) throw new ArgumentOutOfRangeException(nameof(position), "Past the model's context length.");
        if (logits.Length != _c.VocabSize) throw new ArgumentException("Logits length differs from the vocabulary.", nameof(logits));
        Ensure(m);

        Span<int> x = _x.AsSpan(0, m * dim);
        QuantMatrix emb = Model.Embedding;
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
        Span<int> q = _q.AsSpan(0, m * dim), k = _k.AsSpan(0, m * kvDim), v = _v.AsSpan(0, m * kvDim);
        Span<int> att = _att.AsSpan(0, m * dim), o = _o.AsSpan(0, m * dim);
        Span<int> h1 = _h1.AsSpan(0, m * hid), h3 = _h3.AsSpan(0, m * hid);
        int kvPerHead = _c.Heads / _c.KvHeads;

        for (int l = 0; l < _c.Layers; l++)
        {
            QuantLayer w = Model.Layers[l];
            Norm(x, w.AttNorm, xn, m);
            Linear.Apply(Path, w.Wq, xn, q, m, MaxThreads, _scratch);
            Linear.Apply(Path, w.Wk, xn, k, m, MaxThreads, _scratch);
            Linear.Apply(Path, w.Wv, xn, v, m, MaxThreads, _scratch);

            long layerBase = (long)l * _c.SeqLen * kvDim;
            for (int r = 0; r < m; r++)
            {
                int pos = position + r;
                Rope.Apply(q.Slice(r * dim, dim), pos, _rope);
                Rope.Apply(k.Slice(r * kvDim, kvDim), pos, _rope);
                k.Slice(r * kvDim, kvDim).CopyTo(_keyCache.AsSpan((int)(layerBase + (long)pos * kvDim), kvDim));
                v.Slice(r * kvDim, kvDim).CopyTo(_valueCache.AsSpan((int)(layerBase + (long)pos * kvDim), kvDim));
            }

            for (int r = 0; r < m; r++)
            {
                int length = position + r + 1; // causal: positions 0..pos
                Span<int> scores = _scores.AsSpan(0, length), probs = _probs.AsSpan(0, length);
                for (int h = 0; h < _c.Heads; h++)
                {
                    ReadOnlySpan<int> qh = q.Slice(r * dim + h * hs, hs);
                    int kvOffset = (h / kvPerHead) * hs;
                    for (int t = 0; t < length; t++)
                    {
                        ReadOnlySpan<int> kt = _keyCache.AsSpan((int)(layerBase + (long)t * kvDim + kvOffset), hs);
                        Int128 dot = 0;
                        for (int i = 0; i < hs; i++) dot += (long)qh[i] * kt[i]; // each < 2^62
                        // dot is Q32; score = dot / sqrt(hs) in Q16.16 = dot × floor(2^32/sqrt(hs)) / 2^48.
                        scores[t] = FixedPoint.Saturate(FixedPoint.RoundShift(dot * _invSqrtHeadQ32, 48));
                    }
                    Softmax.Apply(scores, probs);
                    Span<int> outHead = att.Slice(r * dim + h * hs, hs);
                    for (int i = 0; i < hs; i++)
                    {
                        Int128 sum = 0;
                        for (int t = 0; t < length; t++)
                            sum += (long)probs[t] * _valueCache[(int)(layerBase + (long)t * kvDim + kvOffset + i)]; // < 2^61 each
                        outHead[i] = FixedPoint.Saturate(FixedPoint.RoundShift(sum, FixedPoint.ProbFracBits));
                    }
                }
            }

            Linear.Apply(Path, w.Wo, att, o, m, MaxThreads, _scratch);
            AddInPlace(x, o);

            Norm(x, w.FfnNorm, xn, m);
            Linear.Apply(Path, w.W1, xn, h1, m, MaxThreads, _scratch);
            Linear.Apply(Path, w.W3, xn, h3, m, MaxThreads, _scratch);
            for (int i = 0; i < h1.Length; i++)
            {
                h1[i] = FixedPoint.Saturate(FixedPoint.RoundShift((long)Silu.Apply(h1[i]) * h3[i], FixedPoint.FracBits));
            }
            Linear.Apply(Path, w.W2, h1, o, m, MaxThreads, _scratch);
            AddInPlace(x, o);
        }

        Span<int> last = xn[..dim];
        RmsNorm.Apply(x.Slice((m - 1) * dim, dim), Model.FinalNorm, EpsilonQ32, last);
        Linear.Apply(Path, Model.Classifier, last, logits, 1, MaxThreads, _scratch);
    }

    private void Norm(ReadOnlySpan<int> x, int[] gains, Span<int> y, int rows)
    {
        int d = _c.Dim;
        for (int r = 0; r < rows; r++) RmsNorm.Apply(x.Slice(r * d, d), gains, EpsilonQ32, y.Slice(r * d, d));
    }

    private static void AddInPlace(Span<int> x, ReadOnlySpan<int> y)
    {
        for (int i = 0; i < x.Length; i++) x[i] = FixedPoint.Saturate((long)x[i] + y[i]);
    }

    private void Ensure(int m)
    {
        if (_x.Length >= m * _c.Dim) return;
        int dim = _c.Dim;
        _x = new int[m * dim]; _xn = new int[m * dim]; _q = new int[m * dim]; _att = new int[m * dim]; _o = new int[m * dim];
        _k = new int[m * _c.KvDim]; _v = new int[m * _c.KvDim];
        _h1 = new int[m * _c.HiddenDim]; _h3 = new int[m * _c.HiddenDim];
        if (_scores.Length < _c.SeqLen) { _scores = new int[_c.SeqLen]; _probs = new int[_c.SeqLen]; }
    }
}
