using System.Collections.Concurrent;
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

    /// <summary>Makes the vectors of many texts, each on a thread of its own, which is faster than sharing each text out.</summary>
    /// <param name="done">Gets each text's index and vector, in any order and from several threads at once.</param>
    public static void EmbedAll(IModelWeights weights, IReadOnlyList<int[]> texts, Action<int, int[]> done, IsaPath path = IsaPath.Scalar, int maxThreads = 1)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(texts);
        ArgumentNullException.ThrowIfNull(done);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxThreads, 1);
        if (texts.Count == 0) return;
        var left = new ConcurrentQueue<int>(Enumerable.Range(0, texts.Count).OrderByDescending(i => texts[i].Length));
        // Only weights that are all in memory can be shared. When there are fewer texts than threads, each text gets several.
        int workers = weights is QuantizedModel && !OperatingSystem.IsBrowser() ? Math.Min(maxThreads, texts.Count) : 1, each = maxThreads / workers;
        void Work()
        {
            Embedder? embedder = null;
            while (left.TryDequeue(out int i))
            {
                // The longest texts come first, so none after this one needs more room.
                embedder ??= new Embedder(weights, Math.Max(1, texts[i].Length), path, each);
                done(i, embedder.Embed(texts[i]));
            }
        }
        if (workers == 1) Work();
        else Task.WhenAll(Enumerable.Range(0, workers).Select(_ => Task.Factory.StartNew(Work, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default))).GetAwaiter().GetResult();
    }

    /// <summary>
    /// Cuts a text's tokens to <paramref name="maxTokens"/>, as Hugging Face truncates: the text is cut, and the tokens that end it stay.
    /// </summary>
    /// <param name="maxTokens">The limit, more than <paramref name="endTokens"/>, or 0 for none.</param>
    /// <param name="endTokens">How many tokens the tokenizer adds after a text.</param>
    public static int[] Cut(int[] tokens, int maxTokens, int endTokens)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        ArgumentOutOfRangeException.ThrowIfNegative(endTokens);
        if (maxTokens != 0) ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(maxTokens, endTokens);
        return maxTokens == 0 || tokens.Length <= maxTokens ? tokens : [.. tokens[..(maxTokens - endTokens)], .. tokens[^endTokens..]];
    }
}
