using DotProof.Kernels;

namespace DotProof.Model;

/// <summary>
/// Turns a text's tokens into one vector, for models trained to do that, such as Qwen3-Embedding: the last token's activations
/// after the final norm, in Q16.16. The same weights, settings and tokens give the same integers on every machine.
/// </summary>
/// <remarks>
/// The vector is not scaled to length 1, because that would need another rounding; cosine similarity doesn't care. The tokens
/// must end the way the model was trained, which for Qwen3-Embedding is the token its tokenizer adds. Not safe to use from several
/// threads at once; several embedders can share the same weights.
/// </remarks>
public sealed class Embedder
{
    // Long texts run in pieces of this many tokens, which bounds the activation buffers. It doesn't change the result.
    private const int Batch = 128;

    private readonly Transformer _transformer;

    /// <param name="maxTokens">The longest text accepted, 1 to the model's context length; the buffers grow with it.</param>
    public Embedder(IModelWeights weights, int maxTokens, IsaPath path = IsaPath.Scalar, int maxThreads = 1)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(maxTokens, 1);
        _transformer = new Transformer(weights, path, maxThreads, maxTokens);
    }

    /// <summary>The text's vector, as long as the model is wide.</summary>
    public int[] Embed(ReadOnlySpan<int> tokens)
    {
        if (tokens.IsEmpty) throw new ArgumentException("No tokens.", nameof(tokens));
        if (tokens.Length > _transformer.MaxPositions) throw new ArgumentException($"{tokens.Length} tokens; this embedder takes at most {_transformer.MaxPositions}.", nameof(tokens));
        int last = 0;
        for (int p = 0; p < tokens.Length; p += Batch)
        {
            int n = Math.Min(Batch, tokens.Length - p);
            _transformer.Forward(tokens.Slice(p, n), p, []);
            last = n - 1;
        }
        var vector = new int[_transformer.Config.Dim];
        _transformer.BatchHidden(last, vector);
        return vector;
    }
}
