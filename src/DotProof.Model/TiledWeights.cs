namespace DotProof.Model;

/// <summary>
/// Model weights read from a tile store, with a fixed amount of memory: the embedding, the final gains, the
/// classifier and the first <see cref="ResidentLayers"/> layers stay in memory, and every other layer is read into one
/// shared layer buffer when the transformer reaches it. Every tile is checked against the manifest's id as it is read.
/// </summary>
/// <remarks>
/// The manifest says which tiles to read; it should come from a signed manifest that a trusted key sealed. The store
/// is not trusted. <see cref="Sha256"/> reads every tile once and recomputes the integer model's hash, which is how a
/// receipt verifier ties the tiles to the hash in a receipt. With two or more layers streamed, each forward pass
/// reads those layers again; with one, it stays in the buffer.
/// </remarks>
public sealed class TiledWeights : IModelWeights
{
    private readonly ModelManifest _manifest;
    private readonly TileReader _reader;
    private readonly QuantLayer[] _resident;
    private readonly QuantLayer? _slot;
    private int _slotLayer = -1;

    public ModelConfig Config { get; }
    public QuantMatrix Embedding { get; }
    public int[] FinalNorm { get; }
    public QuantMatrix Classifier { get; }

    /// <summary>Layers kept in memory: 0 to this − 1.</summary>
    public int ResidentLayers { get; }

    /// <summary>How many times a streamed layer was read into the layer buffer.</summary>
    public long LayerLoads { get; private set; }

    public long TilesRead => _reader.TilesRead;
    public long BytesRead => _reader.BytesRead;

    /// <param name="residentLayers">Layers to keep in memory, 0 to all of them.</param>
    public TiledWeights(ModelManifest manifest, ITileStore store, int residentLayers)
    {
        ArgumentNullException.ThrowIfNull(manifest);
        ArgumentNullException.ThrowIfNull(store);
        if (manifest.CheckLayout() is string problem) throw new InvalidDataException($"The manifest's layout is wrong: {problem}.");
        Config = manifest.Config;
        ArgumentOutOfRangeException.ThrowIfNegative(residentLayers);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(residentLayers, Config.Layers);
        (_manifest, ResidentLayers) = (manifest, residentLayers);
        _reader = manifest.Reader(store);

        Embedding = NewMatrix(manifest.Tensors[0]);
        Load(0, Embedding);
        FinalNorm = new int[Config.Dim];
        Load(manifest.Tensors.Count - 2, FinalNorm);
        if (Config.SharedClassifier) Classifier = Embedding; // its tiles are the embedding's (checked by CheckLayout)
        else
        {
            Classifier = NewMatrix(manifest.Tensors[^1]);
            Load(manifest.Tensors.Count - 1, Classifier);
        }
        _resident = new QuantLayer[residentLayers];
        for (int l = 0; l < residentLayers; l++)
        {
            _resident[l] = NewLayer();
            LoadLayer(l, _resident[l]);
        }
        if (residentLayers < Config.Layers) _slot = NewLayer();
    }

    public QuantLayer Layer(int index)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(index);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, Config.Layers);
        if (index < ResidentLayers) return _resident[index];
        if (_slotLayer != index)
        {
            _slotLayer = -1; // a failed read leaves no half-loaded layer behind
            LoadLayer(index, _slot!);
            _slotLayer = index;
            LayerLoads++;
        }
        return _slot!;
    }

    /// <summary>
    /// Bytes of the weights held in memory: the embedding, final gains and classifier (none extra when shared), the
    /// resident layers, the layer buffer if any layer is streamed, and the tile read buffer.
    /// </summary>
    public long WeightBytes
    {
        get
        {
            long Matrix(QuantMatrix m) => m.Values.Length + 8L * m.Scales.Length;
            long Layer(QuantLayer l) => 4L * (l.AttNorm.Length + l.FfnNorm.Length + (l.QNorm?.Length ?? 0) + (l.KNorm?.Length ?? 0))
                + Matrix(l.Wq) + Matrix(l.Wk) + Matrix(l.Wv) + Matrix(l.Wo) + Matrix(l.W1) + Matrix(l.W2) + Matrix(l.W3);
            return Matrix(Embedding) + (ReferenceEquals(Classifier, Embedding) ? 0 : Matrix(Classifier)) + 4L * FinalNorm.Length
                + _resident.Sum(Layer) + (_slot is null ? 0 : Layer(_slot)) + _reader.BufferBytes;
        }
    }

    /// <summary>
    /// Reads every tile once, checking each against its id, and returns the SHA-256 of the integer model they make
    /// (<see cref="QuantizedModel.Sha256"/>), computed from the tiles, never taken from the manifest.
    /// </summary>
    public string Sha256() => _manifest.HashTiles(_reader);

    private QuantLayer NewLayer()
    {
        int b = TileLayout.FirstTensorOfLayer(Config, 0), f = b + TileLayout.TensorsPerLayer(Config) - 4; // f: the FFN's four tensors
        bool qk = Config.Settings.QkNorm;
        IReadOnlyList<TensorTiles> t = _manifest.Tensors;
        return new QuantLayer(new int[Config.Dim], NewMatrix(t[b + 1]), NewMatrix(t[b + 2]), NewMatrix(t[b + 3]), NewMatrix(t[b + 4]),
            new int[Config.Dim], NewMatrix(t[f + 1]), NewMatrix(t[f + 2]), NewMatrix(t[f + 3]))
        {
            QNorm = qk ? new int[Config.HeadSize] : null,
            KNorm = qk ? new int[Config.HeadSize] : null,
        };
    }

    private void LoadLayer(int layer, QuantLayer into)
    {
        int b = TileLayout.FirstTensorOfLayer(Config, layer), f = b + TileLayout.TensorsPerLayer(Config) - 4;
        Load(b, into.AttNorm);
        Load(b + 1, into.Wq); Load(b + 2, into.Wk); Load(b + 3, into.Wv); Load(b + 4, into.Wo);
        if (into.QNorm is int[] q && into.KNorm is int[] k)
        {
            Load(b + 5, q);
            Load(b + 6, k);
        }
        Load(f, into.FfnNorm);
        Load(f + 1, into.W1); Load(f + 2, into.W2); Load(f + 3, into.W3);
    }

    private static QuantMatrix NewMatrix(TensorTiles t) => new(t.Rows, t.Cols, new sbyte[(long)t.Rows * t.Cols], new long[t.Rows]);

    private void Load(int tensor, QuantMatrix into)
    {
        TensorTiles t = _manifest.Tensors[tensor];
        TileSpan[] spans = TileLayout.Spans(t.Kind, t.Rows, t.Cols, _manifest.TileBytes);
        for (int i = 0; i < spans.Length; i++) TileLayout.Decode(_reader.Read(t.Tiles[i], spans[i].Bytes, t.Name), spans[i], into);
    }

    private void Load(int tensor, int[] into)
    {
        TensorTiles t = _manifest.Tensors[tensor];
        TileSpan[] spans = TileLayout.Spans(t.Kind, t.Rows, t.Cols, _manifest.TileBytes);
        for (int i = 0; i < spans.Length; i++) TileLayout.Decode(_reader.Read(t.Tiles[i], spans[i].Bytes, t.Name), spans[i], into);
    }
}
