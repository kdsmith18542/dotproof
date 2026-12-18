namespace DotProof.Model;

/// <summary>
/// The integer weights a <see cref="Transformer"/> runs on. <see cref="QuantizedModel"/> keeps them all in memory;
/// <see cref="TiledWeights"/> reads them from a tile store and can keep only some layers in memory.
/// </summary>
/// <remarks>
/// The transformer asks for layers in order, 0 to <see cref="ModelConfig.Layers"/> − 1, once per forward pass, and
/// uses a layer only until it asks for the next one, so an implementation may reuse one buffer for every layer it
/// doesn't keep. Whatever an implementation keeps, the values it returns are the same, so results are bit-identical.
/// </remarks>
public interface IModelWeights
{
    ModelConfig Config { get; }

    /// <summary>Token embedding [vocab, dim].</summary>
    QuantMatrix Embedding { get; }

    /// <summary>Final RMSNorm gains, Q16.16.</summary>
    int[] FinalNorm { get; }

    /// <summary>Output projection [vocab, dim]; the same object as <see cref="Embedding"/> when the model shares them.</summary>
    QuantMatrix Classifier { get; }

    /// <summary>Layer <paramref name="index"/>. Valid until the next call.</summary>
    QuantLayer Layer(int index);

    /// <summary>SHA-256 of every integer the model runs on, as <see cref="QuantizedModel.Sha256"/> defines it.</summary>
    string Sha256();
}
