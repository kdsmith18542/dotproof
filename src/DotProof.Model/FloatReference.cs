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
    private readonly ModelConfig _c;
    private readonly double[] _emb, _rmsAtt, _wq, _wk, _wv, _wo, _rmsFfn, _w1, _w2, _w3, _rmsFinal, _cls;
    private readonly double[] _keyCache, _valueCache;
    private const double Epsilon = 1e-5;

    public FloatReference(Llama2Checkpoint ck)
    {
        _c = ck.Config;
        static double[] D(uint[] bits) => Array.ConvertAll(bits, b => (double)BitConverter.UInt32BitsToSingle(b));
        (_emb, _rmsAtt, _wq, _wk, _wv, _wo) = (D(ck.TokenEmbedding), D(ck.RmsAtt), D(ck.Wq), D(ck.Wk), D(ck.Wv), D(ck.Wo));
        (_rmsFfn, _w1, _w2, _w3, _rmsFinal, _cls) = (D(ck.RmsFfn), D(ck.W1), D(ck.W2), D(ck.W3), D(ck.RmsFinal), D(ck.Classifier));
        _keyCache = new double[(long)_c.Layers * _c.SeqLen * _c.KvDim];
        _valueCache = new double[_keyCache.Length];
    }

    /// <summary>Runs one token at <paramref name="pos"/> (every earlier position must already have run) and returns its logits.</summary>
    public double[] Forward(int token, int pos)
    {
        int dim = _c.Dim, kvDim = _c.KvDim, hid = _c.HiddenDim, hs = _c.HeadSize, kvMul = _c.Heads / _c.KvHeads;
        var x = new double[dim];
        Array.Copy(_emb, token * dim, x, 0, dim);
        var xb = new double[dim];
        var q = new double[dim];
        var k = new double[kvDim];
        var v = new double[kvDim];
        var att = new double[pos + 1];
        var hb = new double[hid];
        var hb2 = new double[hid];
        for (int l = 0; l < _c.Layers; l++)
        {
            RmsNorm(xb, x, _rmsAtt, l * dim);
            MatMul(q, xb, _wq, l * dim * dim, dim, dim);
            MatMul(k, xb, _wk, l * kvDim * dim, dim, kvDim);
            MatMul(v, xb, _wv, l * kvDim * dim, dim, kvDim);
            for (int i = 0; i < dim; i += 2)
            {
                int headDim = i % hs;
                double freq = 1.0 / Math.Pow(10000.0, headDim / (double)hs);
                double val = pos * freq, fcr = Math.Cos(val), fci = Math.Sin(val);
                Rotate(q, i, fcr, fci);
                if (i < kvDim) Rotate(k, i, fcr, fci);
            }
            long lo = (long)l * _c.SeqLen * kvDim;
            Array.Copy(k, 0, _keyCache, lo + (long)pos * kvDim, kvDim);
            Array.Copy(v, 0, _valueCache, lo + (long)pos * kvDim, kvDim);

            Array.Clear(xb);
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
                    for (int i = 0; i < hs; i++) xb[h * hs + i] += a * _valueCache[lo + (long)t * kvDim + kvOff + i];
                }
            }
            var xb2 = new double[dim];
            MatMul(xb2, xb, _wo, l * dim * dim, dim, dim);
            for (int i = 0; i < dim; i++) x[i] += xb2[i];

            RmsNorm(xb, x, _rmsFfn, l * dim);
            MatMul(hb, xb, _w1, l * dim * hid, dim, hid);
            MatMul(hb2, xb, _w3, l * dim * hid, dim, hid);
            for (int i = 0; i < hid; i++) hb[i] = hb[i] / (1 + Math.Exp(-hb[i])) * hb2[i];
            MatMul(xb2, hb, _w2, l * dim * hid, hid, dim);
            for (int i = 0; i < dim; i++) x[i] += xb2[i];
        }
        RmsNorm(x, x, _rmsFinal, 0);
        var logits = new double[_c.VocabSize];
        MatMul(logits, x, _cls, 0, dim, _c.VocabSize);
        return logits;
    }

    private static void Rotate(double[] a, int i, double c, double s)
    {
        double v0 = a[i], v1 = a[i + 1];
        a[i] = v0 * c - v1 * s;
        a[i + 1] = v0 * s + v1 * c;
    }

    private static void RmsNorm(double[] o, double[] x, double[] w, int offset)
    {
        double ss = 0;
        foreach (double v in x) ss += v * v;
        double scale = 1.0 / Math.Sqrt(ss / x.Length + Epsilon);
        for (int i = 0; i < x.Length; i++) o[i] = w[offset + i] * (scale * x[i]);
    }

    // out[i] = Σ_j W[i, j] · x[j], W is d × n stored at offset.
    private static void MatMul(double[] o, double[] x, double[] w, int offset, int n, int d)
    {
        for (int i = 0; i < d; i++)
        {
            double s = 0;
            int row = offset + i * n;
            for (int j = 0; j < n; j++) s += w[row + j] * x[j];
            o[i] = s;
        }
    }
}
