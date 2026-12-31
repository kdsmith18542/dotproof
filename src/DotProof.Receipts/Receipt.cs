using DotProof.Model;

namespace DotProof.Receipts;

/// <summary>Why a run stopped generating.</summary>
public enum StopReason : byte
{
    /// <summary>The model produced BOS and the run was set to stop there (as llama2.c does). Only in receipt format 1.</summary>
    Bos = 0,

    /// <summary>The run produced its maximum number of new tokens.</summary>
    TokenLimit = 1,

    /// <summary>The run reached the model's context length.</summary>
    ContextFull = 2,

    /// <summary>The model produced one of the run's stop tokens; the last step's token says which. Only in receipt format 2.</summary>
    StopToken = 3,
}

/// <summary>
/// What a run was asked to do: which model, which prompt, and how to pick tokens. The first record of a receipt chain.
/// </summary>
/// <param name="Arithmetic">
/// Names the integer arithmetic the run used (<see cref="ModelSettings.Arithmetic"/>). Any change to DotProof's
/// arithmetic that changes a bit must change this name, so an old receipt is never checked against new arithmetic.
/// </param>
/// <param name="ModelSha256">SHA-256 of the checkpoint file, or <see cref="ShardedSafetensors.Sha256"/> for several.</param>
/// <param name="TokenizerSha256">SHA-256 of the tokenizer file.</param>
/// <param name="QuantizedSha256">SHA-256 of the integer model built from the checkpoint (<c>QuantizedModel.Sha256</c>).</param>
/// <param name="Settings">
/// The model's settings that no tensor shows. Format 1 leaves them out, because it is only for llama2.c's. The file and the
/// hash don't repeat the activation bits, which <paramref name="Arithmetic"/> stands for.
/// </param>
/// <param name="TemperatureQ16">0 for greedy, otherwise the sampling temperature in Q16.16.</param>
/// <param name="Seed">The sampler's seed (0 for greedy).</param>
/// <param name="StopTokens">The run stops when the model produces one of these: ascending, without repeats, empty for none.</param>
/// <param name="MaxNewTokens">The most tokens the run may generate.</param>
/// <param name="PromptTokens">The prompt's token ids.</param>
public sealed record ReceiptHeader(
    string Arithmetic,
    byte[] ModelSha256,
    byte[] TokenizerSha256,
    byte[] QuantizedSha256,
    ModelSettings Settings,
    int TemperatureQ16,
    ulong Seed,
    IReadOnlyList<int> StopTokens,
    int MaxNewTokens,
    int[] PromptTokens)
{
    /// <summary>
    /// The receipt format this run is written in. It follows from the run: format 1 if it can say everything (llama2.c's
    /// settings, and BOS or nothing as the stop token), format 2 otherwise. So each run has exactly one receipt, and a
    /// file that claims the other format is rejected when read.
    /// </summary>
    public int Version => Arithmetic is not (ModelSettings.Int2 or ModelSettings.Int3) && Settings == ModelSettings.Llama2C
        && (StopTokens.Count == 0 || StopTokens.SequenceEqual(Model.StopTokens.Llama2C)) ? 1 : 2;

    public byte[] Hash()
    {
        Canonical c = new Canonical(ReceiptFormat.HeaderTag(Version))
            .Text(Arithmetic)
            .Digest(ModelSha256).Digest(TokenizerSha256).Digest(QuantizedSha256);
        if (Version != 1) c.Settings(Settings);
        c.I32(TemperatureQ16).U64(Seed);
        if (Version == 1) c.U8(StopTokens.Count > 0 ? (byte)1 : (byte)0);
        else c.I32s([.. StopTokens]);
        return c.I32(MaxNewTokens).I32s(PromptTokens).Sha256();
    }
}

/// <summary>One decode step: the logits the model gave at one position and the token picked from them.</summary>
/// <param name="Index">0 for the first generated token.</param>
/// <param name="Position">The position whose logits these are (the prompt's last position for step 0).</param>
/// <param name="InputToken">The token at <paramref name="Position"/>: the prompt's last token for step 0, else the previous step's token.</param>
/// <param name="LogitsSha256">SHA-256 of the vocab-size logits, each a little-endian int32 (Q16.16), as Gate 2 hashes them.</param>
/// <param name="Token">The token picked.</param>
public sealed record ReceiptStep(int Index, int Position, int InputToken, byte[] LogitsSha256, int Token)
{
    public byte[] Hash(ReadOnlySpan<byte> previous, int version) => new Canonical(ReceiptFormat.StepTag(version))
        .Digest(previous)
        .I32(Index).I32(Position).I32(InputToken).Digest(LogitsSha256).I32(Token)
        .Sha256();
}

/// <summary>The last record: how many steps there were and why the run stopped. Its hash is the chain's head, which the seal signs.</summary>
public sealed record ReceiptEnd(int StepCount, StopReason Reason)
{
    public byte[] Hash(ReadOnlySpan<byte> previous, int version) => new Canonical(ReceiptFormat.EndTag(version))
        .Digest(previous)
        .I32(StepCount).U8((byte)Reason)
        .Sha256();
}

/// <summary>
/// The receipt for one generation run: a header, one record per decode step, and an end record, each record's
/// hash covering the one before it. Changing, adding, removing or reordering any record changes the head hash.
/// </summary>
public sealed record ReceiptChain(ReceiptHeader Header, IReadOnlyList<ReceiptStep> Steps, ReceiptEnd End)
{
    /// <summary>The hash of every record, in order: header, steps, end. The last one is <see cref="HeadHash"/>.</summary>
    public IReadOnlyList<byte[]> RecordHashes()
    {
        var hashes = new List<byte[]>(Steps.Count + 2);
        int version = Header.Version;
        byte[] h = Header.Hash();
        hashes.Add(h);
        foreach (ReceiptStep s in Steps)
        {
            h = s.Hash(h, version);
            hashes.Add(h);
        }
        hashes.Add(End.Hash(h, version));
        return hashes;
    }

    /// <summary>The end record's hash: one digest that commits to the whole run.</summary>
    public byte[] HeadHash() => RecordHashes()[^1];

    /// <summary>Every token: the prompt, then the generated tokens.</summary>
    public int[] AllTokens() => [.. Header.PromptTokens, .. Steps.Select(s => s.Token)];
}

/// <summary>A receipt chain with its seal: the signer's public key and both signatures over the head hash.</summary>
public sealed record SealedReceipt(ReceiptChain Chain, ReceiptSeal Seal);

/// <summary>Names and tags of the receipt formats.</summary>
public static class ReceiptFormat
{
    /// <summary>Runs of models with llama2.c's settings that stop at BOS or at no token.</summary>
    public const string Format = "dotproof-receipt/1";

    /// <summary>Every other run: the header also lists the model's settings and the stop tokens.</summary>
    public const string Format2 = "dotproof-receipt/2";

    /// <summary>The format name for <see cref="ReceiptHeader.Version"/>.</summary>
    public static string Name(int version) => version == 1 ? Format : Format2;

    internal static string HeaderTag(int version) => $"dotproof/receipt/{version}/header";
    internal static string StepTag(int version) => $"dotproof/receipt/{version}/step";
    internal static string EndTag(int version) => $"dotproof/receipt/{version}/end";

    // Both formats are sealed the same way. A seal signs the head hash, and the head already differs between the formats
    // because every record's tag does, so a seal for one can't fit the other.
    internal const string SealTag = "dotproof/receipt/1/seal";
    internal const string KeyIdTag = "dotproof/key/1";

    /// <summary>ML-DSA context string (FIPS 204 lets a signer bind a signature to one use).</summary>
    internal static readonly byte[] MlDsaContext = "dotproof-receipt/1"u8.ToArray();
}
