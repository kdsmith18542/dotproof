using System.Numerics;

namespace DotProof.Model;

/// <summary>
/// The original float model, run in double precision as llama2.c's run.c does, one token at a time.
/// </summary>
/// <remarks>
/// This is only a yardstick for how close the integer pipeline stays to the float weights. Its output depends on the
/// machine's floating-point behaviour, so nothing checks it bit for bit and no golden hash covers it.
/// </remarks>
public sealed class FloatReference
{
    private sealed record Layer(float[] RmsAtt, float[] Wq, float[] Wk, float[] Wv, float[] Wo, float[] RmsFfn, float[] W1, float[] W2, float[] W3)
    {
        public float[]? QNorm { get; init; }
        public float[]? KNorm { get; init; }
    }

    private readonly ModelConfig _c;
    private readonly float[] _emb, _rmsFinal, _cls;
    private readonly Layer[] _layers;
    private readonly double[] _keyCache, _valueCache;
    private readonly double _epsilon, _ropeBase;
    private readonly bool _interleaved;
    private readonly int _maxPositions, _maxThreads;

    /// <param name="settings">The model's settings, which a llama2.c file doesn't record; null means llama2.c's own.</param>
    public FloatReference(Llama2Checkpoint ck, ModelSettings? settings = null)
        : this(ck.Config with { Settings = settings ?? ModelSettings.Llama2C }, Values(ck.TokenEmbedding), [.. Enumerable.Range(0, ck.Config.Layers).Select(l => FromCheckpoint(ck, l))],
            Values(ck.RmsFinal), ck.Config.SharedClassifier ? null : Values(ck.Classifier), 0, 1)
    {
    }

    private FloatReference(ModelConfig config, float[] embedding, Layer[] layers, float[] rmsFinal, float[]? classifier, int maxPositions, int maxThreads)
    {
        ModelSettings s = config.Settings;
        if (s.Problem() is string problem) throw new ArgumentException($"Unsupported settings: {problem}.", nameof(config));
        ArgumentOutOfRangeException.ThrowIfNegative(maxPositions);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(maxPositions, config.SeqLen);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxThreads, 1);
        (_c, _emb, _layers, _rmsFinal, _cls) = (config, embedding, layers, rmsFinal, classifier ?? embedding);
        (_epsilon, _ropeBase, _interleaved) = (s.NormEpsilonQ32 / 4294967296.0, s.RopeBase, s.RopeLayout == Kernels.RopeLayout.Interleaved);
        (_maxPositions, _maxThreads) = (maxPositions == 0 ? config.SeqLen : maxPositions, maxThreads);
        _keyCache = new double[(long)_c.Layers * _maxPositions * _c.KvDim];
        _valueCache = new double[_keyCache.Length];
    }

    /// <summary>A Hugging Face Llama's float weights, all in memory as float32.</summary>
    /// <param name="maxPositions">Positions the key/value cache holds, 1 to the context length; 0 means the context length.</param>
    public static FloatReference FromSafetensors(ISafetensors file, ModelConfig config, int maxPositions = 0, int maxThreads = 1)
    {
        ArgumentNullException.ThrowIfNull(file);
        ArgumentNullException.ThrowIfNull(config);
        file = HuggingFaceLlama.WithModelPrefix(file);
        if (HuggingFaceLlama.Problem(file, config) is string problem) throw new InvalidDataException($"The file doesn't match the config: {problem}.");
        using IEnumerator<(string Name, long[] Shape)> names = HuggingFaceLlama.Tensors(config).GetEnumerator();
        float[] Next()
        {
            if (!names.MoveNext()) throw new InvalidOperationException("Ran out of tensors.");
            SafetensorsTensor t = file.Tensors[names.Current.Name];
            var bits = new uint[t.Shape.Aggregate(1L, (a, b) => a * b)];
            file.ReadFloatBits(t, 0, bits);
            return Values(bits);
        }
        float[] embedding = Next();
        var layers = new Layer[config.Layers];
        for (int l = 0; l < layers.Length; l++)
        {
            float[][] att = [Next(), Next(), Next(), Next(), Next()];
            (float[]? qNorm, float[]? kNorm) = config.Settings.QkNorm ? (Next(), Next()) : (null, null);
            layers[l] = new Layer(att[0], att[1], att[2], att[3], att[4], Next(), Next(), Next(), Next()) { QNorm = qNorm, KNorm = kNorm };
        }
        return new FloatReference(config, embedding, layers, Next(), config.SharedClassifier ? null : Next(), maxPositions, maxThreads);
    }

    /// <summary>
    /// The integer model's int8 weights, scaled back to float and run in floating point. Against the float model this
    /// shows what rounding the weights costs, and against the integer model what rounding the activations costs.
    /// </summary>
    public static FloatReference FromQuantized(QuantizedModel model, int maxPositions = 0, int maxThreads = 1)
    {
        ArgumentNullException.ThrowIfNull(model);
        static float[] M(QuantMatrix m)
        {
            var v = new float[m.Values.Length];
            for (int i = 0; i < v.Length; i++) v[i] = (float)Math.ScaleB((double)m.Values[i] * m.Scales[i / m.Cols], -ExactQuant.ScaleBits);
            return v;
        }
        static float[] G(int[] gains) => Array.ConvertAll(gains, g => g / 65536f);
        return new FloatReference(model.Config, M(model.Embedding), [.. model.Layers.Select(l => new Layer(G(l.AttNorm), M(l.Wq), M(l.Wk), M(l.Wv), M(l.Wo), G(l.FfnNorm), M(l.W1), M(l.W2), M(l.W3))
            {
                QNorm = l.QNorm is null ? null : G(l.QNorm),
                KNorm = l.KNorm is null ? null : G(l.KNorm),
            })],
            G(model.FinalNorm), model.Config.SharedClassifier ? null : M(model.Classifier), maxPositions, maxThreads);
    }

    private static float[] Values(ReadOnlySpan<uint> bits) => System.Runtime.InteropServices.MemoryMarshal.Cast<uint, float>(bits).ToArray();

    private static Layer FromCheckpoint(Llama2Checkpoint ck, int l)
    {
        ModelConfig c = ck.Config;
        float[] Slice(uint[] all, int size) => Values(all.AsSpan(l * size, size));
        int dim = c.Dim, kv = c.KvDim, hid = c.HiddenDim;
        return new Layer(Slice(ck.RmsAtt, dim), Slice(ck.Wq, dim * dim), Slice(ck.Wk, kv * dim), Slice(ck.Wv, kv * dim), Slice(ck.Wo, dim * dim),
            Slice(ck.RmsFfn, dim), Slice(ck.W1, hid * dim), Slice(ck.W2, dim * hid), Slice(ck.W3, hid * dim));
    }

    /// <summary>Runs one token at <paramref name="pos"/> (every earlier position must already have run) and returns its logits.</summary>
    public double[] Forward(int token, int pos)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(pos, _maxPositions);
        int dim = _c.Dim, qDim = _c.QueryDim, kvDim = _c.KvDim, hid = _c.HiddenDim, hs = _c.HeadSize, kvMul = _c.Heads / _c.KvHeads;
        var x = new double[dim];
        for (int i = 0; i < dim; i++) x[i] = _emb[token * dim + i];
        var xb = new double[dim];
        var q = new double[qDim];
        var mixed = new double[qDim];
        var k = new double[kvDim];
        var v = new double[kvDim];
        var att = new double[pos + 1];
        var hb = new double[hid];
        var hb2 = new double[hid];
        for (int l = 0; l < _c.Layers; l++)
        {
            Layer w = _layers[l];
            RmsNorm(xb, x, w.RmsAtt);
            MatMul(q, xb, w.Wq, dim, qDim);
            MatMul(k, xb, w.Wk, dim, kvDim);
            MatMul(v, xb, w.Wv, dim, kvDim);
            if (w.QNorm is not null) HeadNorms(q, w.QNorm);
            if (w.KNorm is not null) HeadNorms(k, w.KNorm);
            for (int i = 0; i < qDim; i += 2)
            {
                int headDim = i % hs;
                double freq = 1.0 / Math.Pow(_ropeBase, headDim / (double)hs);
                double val = pos * freq, fcr = Math.Cos(val), fci = Math.Sin(val);
                // The pair's two elements: next to each other, or half a head apart.
                int a = _interleaved ? i : i - headDim + headDim / 2, b = _interleaved ? i + 1 : a + hs / 2;
                Rotate(q, a, b, fcr, fci);
                if (i < kvDim) Rotate(k, a, b, fcr, fci);
            }
            long lo = (long)l * _maxPositions * kvDim;
            Array.Copy(k, 0, _keyCache, lo + (long)pos * kvDim, kvDim);
            Array.Copy(v, 0, _valueCache, lo + (long)pos * kvDim, kvDim);

            Array.Clear(mixed);
            for (int h = 0; h < _c.Heads; h++)
            {
                int kvOff = (h / kvMul) * hs;
                double max = double.NegativeInfinity;
                for (int t = 0; t <= pos; t++)
                {
                    double s = 0;
                    for (int i = 0; i < hs; i++) s += q[h * hs + i] * _keyCache[lo + (long)t * kvDim + kvOff + i];
                    att[t] = s / Math.Sqrt(hs);
                    max = Math.Max(max, att[t]);
                }
                double sum = 0;
                for (int t = 0; t <= pos; t++) sum += att[t] = Math.Exp(att[t] - max);
                for (int t = 0; t <= pos; t++)
                {
                    double a = att[t] / sum;
                    for (int i = 0; i < hs; i++) mixed[h * hs + i] += a * _valueCache[lo + (long)t * kvDim + kvOff + i];
                }
            }
            var xb2 = new double[dim];
            MatMul(xb2, mixed, w.Wo, qDim, dim);
            for (int i = 0; i < dim; i++) x[i] += xb2[i];

            RmsNorm(xb, x, w.RmsFfn);
            MatMul(hb, xb, w.W1, dim, hid);
            MatMul(hb2, xb, w.W3, dim, hid);
            for (int i = 0; i < hid; i++) hb[i] = hb[i] / (1 + Math.Exp(-hb[i])) * hb2[i];
            MatMul(xb2, hb, w.W2, hid, dim);
            for (int i = 0; i < dim; i++) x[i] += xb2[i];
        }
        RmsNorm(x, x, _rmsFinal);
        var logits = new double[_c.VocabSize];
        MatMul(logits, x, _cls, dim, _c.VocabSize);
        return logits;
    }

    private static void Rotate(double[] x, int a, int b, double c, double s)
    {
        double v0 = x[a], v1 = x[b];
        x[a] = v0 * c - v1 * s;
        x[b] = v0 * s + v1 * c;
    }

    private void RmsNorm(double[] o, double[] x, float[] w)
    {
        double ss = 0;
        foreach (double v in x) ss += v * v;
        double scale = 1.0 / Math.Sqrt(ss / x.Length + _epsilon);
        for (int i = 0; i < x.Length; i++) o[i] = w[i] * (scale * x[i]);
    }

    // Each head is normalized on its own with the same gains.
    private void HeadNorms(double[] x, float[] w)
    {
        for (int first = 0; first < x.Length; first += w.Length)
        {
            double[] head = x[first..(first + w.Length)];
            RmsNorm(head, head, w);
            head.CopyTo(x, first);
        }
    }

    // out[i] = Σ_j W[i, j] · x[j], W is d × n. Each row is summed whole by one thread.
    private void MatMul(double[] o, double[] x, float[] w, int n, int d)
    {
        if (_maxThreads > 1 && (long)n * d >= 1 << 16) Parallel.For(0, d, new ParallelOptions { MaxDegreeOfParallelism = _maxThreads }, i => o[i] = Dot(w.AsSpan(i * n, n), x));
        else for (int i = 0; i < d; i++) o[i] = Dot(w.AsSpan(i * n, n), x);
    }

    private static double Dot(ReadOnlySpan<float> w, ReadOnlySpan<double> x)
    {
        double s = 0;
        int j = 0;
        if (Vector.IsHardwareAccelerated)
        {
            int f = Vector<float>.Count, h = Vector<double>.Count;
            Vector<double> s0 = default, s1 = default;
            for (; j <= w.Length - f; j += f)
            {
                Vector.Widen(new Vector<float>(w[j..]), out Vector<double> lo, out Vector<double> hi);
                s0 += lo * new Vector<double>(x[j..]);
                s1 += hi * new Vector<double>(x[(j + h)..]);
            }
            s = Vector.Sum(s0 + s1);
        }
        for (; j < w.Length; j++) s += w[j] * x[j];
        return s;
    }
}
