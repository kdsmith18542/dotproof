using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using DotProof.Kernels;

namespace DotProof.Model;

/// <summary>
/// The settings that change a model's results but show up in no tensor: two models with the same weights and different
/// settings give different logits. They are part of the integer model's hash, its manifest and its receipts. All but
/// <paramref name="ActivationBits"/> belong to the float model; that one is chosen when the integer model is made.
/// </summary>
/// <param name="RopeBase">The rotary embedding's base (10000 in Llama 2, 100000 in SmolLM2-135M).</param>
/// <param name="RopeLayout">Which elements of a head are rotated together.</param>
/// <param name="NormEpsilonQ32">RMSNorm's ε in Q32.32, the integer the arithmetic uses (see <see cref="RmsNorm.EpsilonToQ32"/>).</param>
/// <param name="QkNorm">
/// Whether queries and keys are normalized before attention, as in Qwen3. The formats record it so that adding it later
/// doesn't change them; DotProof can't run it yet, so <see cref="Problem"/> rejects it.
/// </param>
/// <param name="ActivationBits">
/// How finely each input row of a matrix multiply is rounded: 8 bits, or 16 bits as two int8 halves, which stays much closer
/// to the float model and does twice the multiply-adds (see <see cref="Linear"/>). The arithmetic's name says which, so
/// receipts and manifests don't list it separately.
/// </param>
public sealed record ModelSettings(int RopeBase, RopeLayout RopeLayout, long NormEpsilonQ32, bool QkNorm = false, int ActivationBits = 8)
{
    /// <summary>
    /// The arithmetic of models with llama2.c's settings. The name alone stands for those settings, and their hashes
    /// don't list them.
    /// </summary>
    public const string Int1 = "dotproof-int/1";

    /// <summary>The same arithmetic with any other settings, which the model's hash, manifest and receipts list.</summary>
    public const string Int2 = "dotproof-int/2";

    /// <summary>
    /// Arithmetic with 16-bit activations, whatever the other settings, which the model's hash, manifest and receipts list.
    /// The weights are the same integers as in the other two.
    /// </summary>
    public const string Int3 = "dotproof-int/3";

    /// <summary>What llama2.c fixes for every model: base 10000, interleaved pairs, ε = round(1e−5 × 2^32) / 2^32.</summary>
    public static ModelSettings Llama2C { get; } = new(10_000, RopeLayout.Interleaved, 42950);

    /// <summary>Largest ε accepted: just under 1.</summary>
    public const long MaxNormEpsilonQ32 = (1L << 32) - 1;

    /// <summary>
    /// The arithmetic's name, which follows from the settings: <see cref="Int3"/> with 16-bit activations; with 8-bit ones
    /// <see cref="Int1"/> for llama2.c's settings and <see cref="Int2"/> for any other. So a model with its settings has one
    /// name and one hash, and no version can stand in for another.
    /// </summary>
    public string Arithmetic => ActivationBits == 16 ? Int3 : this == Llama2C ? Int1 : Int2;

    /// <summary>The activation bits an arithmetic's name stands for. An unknown name gives 8; whoever reads one must reject it by name.</summary>
    public static int ActivationBitsOf(string arithmetic) => arithmetic == Int3 ? 16 : 8;

    /// <summary>Why these settings can't be run, or null.</summary>
    public string? Problem()
    {
        if (RopeBase < 2) return "the rotary base must be at least 2";
        if (!Enum.IsDefined(RopeLayout)) return "unknown rotary layout";
        if (NormEpsilonQ32 is < 0 or > MaxNormEpsilonQ32) return "the norm epsilon must be at least 0 and below 1";
        if (ActivationBits is not (8 or 16)) return "activations must have 8 or 16 bits";
        if (QkNorm) return "query and key norms are not supported yet";
        return null;
    }

    /// <summary>The number that stands for a layout in hashes: 0 for interleaved, 1 for half.</summary>
    public static byte LayoutCode(RopeLayout layout) => layout switch
    {
        RopeLayout.Interleaved => 0,
        RopeLayout.Half => 1,
        _ => throw new ArgumentOutOfRangeException(nameof(layout)),
    };

    /// <summary>
    /// Starts an integer model's hash. For <see cref="Int1"/> that is the config's eight int32. For <see cref="Int2"/> it
    /// is the ASCII name "dotproof-int/2", the same eight int32, then the head size, rotary base, layout and QK norm as
    /// int32 and ε as int64. <see cref="Int3"/> is the same as <see cref="Int2"/> with its own name. All are little-endian.
    /// The names have the same length and differ, and their first four bytes read as a model width far above the
    /// largest one allowed, so no input for one version is an input for another.
    /// </summary>
    internal static void AppendConfig(IncrementalHash h, ModelConfig c)
    {
        ModelSettings s = c.Settings;
        if (s.Arithmetic == Int1)
        {
            QuantizedModel.AppendInts(h, TileLayout.ConfigInts(c));
            return;
        }
        h.AppendData(Encoding.ASCII.GetBytes(s.Arithmetic));
        QuantizedModel.AppendInts(h, TileLayout.ConfigInts(c));
        QuantizedModel.AppendInts(h, [c.HeadSize, s.RopeBase, LayoutCode(s.RopeLayout), s.QkNorm ? 1 : 0]);
        Span<byte> epsilon = stackalloc byte[8];
        BinaryPrimitives.WriteInt64LittleEndian(epsilon, s.NormEpsilonQ32);
        h.AppendData(epsilon);
    }
}

/// <summary>The rules for a list of tokens that end a run.</summary>
public static class StopTokens
{
    /// <summary>What llama2.c stops at: BOS.</summary>
    public static IReadOnlyList<int> Llama2C { get; } = [Tokenizer.Bos];

    /// <summary>The list in its one accepted form: ascending, without repeats.</summary>
    public static int[] Normalize(IEnumerable<int> tokens) => [.. tokens.Distinct().Order()];

    /// <summary>
    /// Why this list is not in the accepted form, or null. An empty list is fine: the run stops only at its limits.
    /// Having one form means two receipts for the same run can't differ in how the list is written.
    /// </summary>
    public static string? Problem(IReadOnlyList<int> tokens)
    {
        for (int i = 0; i < tokens.Count; i++)
        {
            if (tokens[i] < 0) return "a stop token is negative";
            if (i > 0 && tokens[i] <= tokens[i - 1]) return "the stop tokens are not in ascending order without repeats";
        }
        return null;
    }
}
