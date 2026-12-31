using System.Security.Cryptography;
using DotProof.Kernels;

namespace DotProof.Model;

/// <summary>What one generation run produced.</summary>
/// <param name="PromptTokens">The encoded prompt, starting with BOS.</param>
/// <param name="Tokens">The generated tokens, in order (including a final stop token if the model produced one).</param>
/// <param name="LogitsSha256">SHA-256 of every logits vector the run produced, each as little-endian int32, in order.</param>
public sealed record GenerationResult(int[] PromptTokens, int[] Tokens, string LogitsSha256);

/// <summary>
/// Picks the next token with integer arithmetic only: greedy (temperature 0) or sampling from a seeded generator.
/// </summary>
/// <remarks>
/// Greedy takes the largest logit, the lowest token id on a tie. Sampling divides the Q16.16 logits by the
/// temperature (Q16.16, rounded half up), takes the fixed-point softmax (Q2.30), draws a 30-bit number r from
/// llama2.c's xorshift generator (its 32-bit output shifted right by 2) and returns the first token whose running
/// sum of probabilities exceeds r (the last token with a nonzero probability if rounding leaves the sum short).
/// </remarks>
public sealed class Sampler
{
    /// <summary>Temperature in Q16.16; 0 means greedy.</summary>
    public int TemperatureQ16 { get; }
    private ulong _state;
    private int[] _scaled = [], _probs = [];

    public Sampler(int temperatureQ16 = 0, ulong seed = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(temperatureQ16);
        if (temperatureQ16 > 0 && seed == 0) throw new ArgumentException("Sampling needs a nonzero seed.", nameof(seed));
        (TemperatureQ16, _state) = (temperatureQ16, seed);
    }

    public int Next(ReadOnlySpan<int> logits)
    {
        if (TemperatureQ16 == 0) return ArgMax(logits);
        if (_scaled.Length < logits.Length) { _scaled = new int[logits.Length]; _probs = new int[logits.Length]; }
        Span<int> scaled = _scaled.AsSpan(0, logits.Length), probs = _probs.AsSpan(0, logits.Length);
        for (int i = 0; i < logits.Length; i++)
        {
            long num = ((long)logits[i] << FixedPoint.FracBits) + (TemperatureQ16 >> 1);
            scaled[i] = FixedPoint.Saturate(FloorDiv(num, TemperatureQ16));
        }
        Softmax.Apply(scaled, probs);
        int r = (int)(NextU32() >> 2);
        long cumulative = 0;
        int lastNonZero = 0;
        for (int i = 0; i < probs.Length; i++)
        {
            if (probs[i] == 0) continue;
            lastNonZero = i;
            cumulative += probs[i];
            if (r < cumulative) return i;
        }
        return lastNonZero;
    }

    /// <summary>
    /// Moves the generator on by <paramref name="draws"/> draws, as if <see cref="Next"/> had sampled that many
    /// tokens. Greedy sampling draws nothing, so this does nothing then. Used to check one sampled step on its own.
    /// </summary>
    public void Advance(int draws)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(draws);
        if (TemperatureQ16 == 0) return;
        for (int i = 0; i < draws; i++) NextU32();
    }

    /// <summary>Index of the largest value; the lowest index on a tie.</summary>
    public static int ArgMax(ReadOnlySpan<int> values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++) if (values[i] > values[best]) best = i;
        return best;
    }

    // llama2.c's random_u32 (xorshift64*).
    private uint NextU32()
    {
        _state ^= _state >> 12;
        _state ^= _state << 25;
        _state ^= _state >> 27;
        return (uint)((_state * 0x2545F4914F6CDD1DUL) >> 32);
    }

    private static long FloorDiv(long a, long b) => a / b - ((a % b != 0) && ((a < 0) != (b < 0)) ? 1 : 0);
}

/// <summary>Runs a prompt and generates tokens, as llama2.c's generate does.</summary>
public static class Generator
{
    /// <summary>
    /// Key/value positions a run can use: the prompt and every generated token but the last, up to the context length.
    /// A <see cref="Transformer"/> with this many positions runs the whole generation.
    /// </summary>
    public static int PositionsNeeded(int promptTokens, int maxNewTokens, int seqLen) =>
        (int)Math.Min(seqLen, Math.Max(promptTokens, (long)promptTokens + maxNewTokens - 1));

    /// <summary>
    /// Runs as the overload that takes stop tokens does, stopping at BOS (as llama2.c does) or, if
    /// <paramref name="stopAtBos"/> is false, at no token. A model with other settings than llama2.c's may use token 1
    /// for something else, so it has to name its stop tokens.
    /// </summary>
    public static GenerationResult Run(Transformer model, int[] promptTokens, int maxNewTokens, Sampler sampler, bool stopAtBos = true,
        bool batchedPrefill = true, Action<int, ReadOnlySpan<int>>? onLogits = null, int prefillChunk = 0) =>
        Run(model, promptTokens, maxNewTokens, sampler, StopsFor(model.Config, stopAtBos), batchedPrefill, onLogits, prefillChunk);

    /// <summary>The stop tokens <paramref name="stopAtBos"/> means for a llama2.c model; throws for a model with other settings.</summary>
    public static IReadOnlyList<int> StopsFor(ModelConfig config, bool stopAtBos)
    {
        if (!stopAtBos) return [];
        // What a token means is the float model's business, so the activation bits don't matter here.
        if (config.Settings with { ActivationBits = 8 } != ModelSettings.Llama2C) throw new ArgumentException("This model doesn't have llama2.c's settings, so name its stop tokens.", nameof(stopAtBos));
        return StopTokens.Llama2C;
    }

    /// <summary>
    /// Runs the prompt as one batch, then generates up to <paramref name="maxNewTokens"/> tokens one at a time.
    /// Stops early when the model produces one of <paramref name="stopTokens"/>, and at the model's context length.
    /// </summary>
    /// <param name="maxNewTokens">At least 1, as in a receipt.</param>
    /// <param name="batchedPrefill">
    /// True runs the prompt as one batch; false runs it one token at a time. Both give the same bits, which Gate 2 checks.
    /// </param>
    /// <param name="prefillChunk">
    /// With <paramref name="batchedPrefill"/>, the most prompt tokens to run in one batch; 0 means the whole prompt.
    /// Smaller batches need smaller activation buffers (see <see cref="BudgetPlanner"/>) and give the same bits.
    /// </param>
    public static GenerationResult Run(Transformer model, int[] promptTokens, int maxNewTokens, Sampler sampler, IReadOnlyList<int> stopTokens,
        bool batchedPrefill = true, Action<int, ReadOnlySpan<int>>? onLogits = null, int prefillChunk = 0)
    {
        ArgumentNullException.ThrowIfNull(stopTokens);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxNewTokens, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(prefillChunk);
        if (promptTokens.Length == 0) throw new ArgumentException("The prompt needs at least one token.", nameof(promptTokens));
        int seqLen = model.Config.SeqLen;
        var logits = new int[model.Config.VocabSize];
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var generated = new List<int>();

        int chunk = !batchedPrefill ? 1 : prefillChunk == 0 ? promptTokens.Length : Math.Min(prefillChunk, promptTokens.Length);
        for (int p = 0; p < promptTokens.Length; p += chunk)
        {
            int n = Math.Min(chunk, promptTokens.Length - p);
            // Only the last prompt token's logits are used, so earlier batches skip the classifier.
            model.Forward(promptTokens.AsSpan(p, n), p, p + n == promptTokens.Length ? logits : Span<int>.Empty);
        }
        int pos = promptTokens.Length;
        while (true)
        {
            QuantizedModel.AppendInts(hash, logits);
            onLogits?.Invoke(generated.Count, logits);
            int next = sampler.Next(logits);
            generated.Add(next);
            if (stopTokens.Contains(next) || generated.Count >= maxNewTokens || pos >= seqLen) break;
            model.Forward([next], pos, logits);
            pos++;
        }
        return new GenerationResult(promptTokens, [.. generated], Convert.ToHexStringLower(hash.GetHashAndReset()));
    }

    /// <summary>Tokens per batch <see cref="Replay"/> uses when nothing else sets it. Larger batches are hardly faster and hold more activations.</summary>
    public const int ReplayBatch = 128;

    /// <summary>
    /// Runs a prompt and tokens that are already known, in batches, and passes the logits each generated token was
    /// picked from to <paramref name="onLogits"/> in order: step i's are those after the prompt and the first i
    /// generated tokens, the same bits <see cref="Run"/> gives when it generates the same tokens. The last generated
    /// token is never run, as in <see cref="Run"/>, and nothing here checks that the model would pick these tokens.
    /// </summary>
    /// <param name="generated">The generated tokens, at least one. With the prompt, all but the last must fit in the transformer's positions.</param>
    /// <param name="batch">Most tokens per forward pass, the prompt's included; 0 means <see cref="ReplayBatch"/>. Doesn't change the bits.</param>
    /// <param name="onLogits">Called with the step and its logits, which are valid only during the call; returning false ends the replay.</param>
    public static void Replay(Transformer model, IReadOnlyList<int> promptTokens, IReadOnlyList<int> generated, int batch, Func<int, ReadOnlySpan<int>, bool> onLogits)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(onLogits);
        ArgumentOutOfRangeException.ThrowIfNegative(batch);
        if (promptTokens.Count == 0) throw new ArgumentException("The prompt needs at least one token.", nameof(promptTokens));
        if (generated.Count == 0) throw new ArgumentException("There is no generated token.", nameof(generated));
        int[] tokens = [.. promptTokens, .. generated.Take(generated.Count - 1)];
        int first = promptTokens.Count - 1; // the position step 0's logits come from
        if (batch == 0) batch = ReplayBatch;
        var logits = new int[model.Config.VocabSize];
        for (int p = 0, n; p < tokens.Length; p += n)
        {
            n = Math.Min(batch, tokens.Length - p);
            model.Forward(tokens.AsSpan(p, n), p, Span<int>.Empty);
            for (int row = Math.Max(0, first - p); row < n; row++)
            {
                model.BatchLogits(row, logits);
                if (!onLogits(p + row - first, logits)) return;
            }
        }
    }
}
