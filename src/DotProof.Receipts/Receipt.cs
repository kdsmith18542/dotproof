namespace DotProof.Receipts;

/// <summary>Why a run stopped generating.</summary>
public enum StopReason : byte
{
    /// <summary>The model produced BOS and the run was set to stop there (as llama2.c does).</summary>
    Bos = 0,

    /// <summary>The run produced its maximum number of new tokens.</summary>
    TokenLimit = 1,

    /// <summary>The run reached the model's context length.</summary>
    ContextFull = 2,
}

/// <summary>
/// What a run was asked to do: which model, which prompt, and how to pick tokens. The first record of a receipt chain.
/// </summary>
/// <param name="Arithmetic">
/// Names the integer arithmetic the run used (<see cref="ReceiptFormat.Arithmetic"/>). Any change to DotProof's
/// arithmetic that changes a bit must change this name, so an old receipt is never checked against new arithmetic.
/// </param>
/// <param name="ModelSha256">SHA-256 of the checkpoint file (llama2.c legacy format).</param>
/// <param name="TokenizerSha256">SHA-256 of the tokenizer file.</param>
/// <param name="QuantizedSha256">SHA-256 of the integer model built from the checkpoint (<c>QuantizedModel.Sha256</c>).</param>
/// <param name="TemperatureQ16">0 for greedy, otherwise the sampling temperature in Q16.16.</param>
/// <param name="Seed">The sampler's seed (0 for greedy).</param>
/// <param name="StopAtBos">Whether the run stops when the model produces BOS.</param>
/// <param name="MaxNewTokens">The most tokens the run may generate.</param>
/// <param name="PromptTokens">The prompt's token ids, starting with BOS.</param>
public sealed record ReceiptHeader(
    string Arithmetic,
    byte[] ModelSha256,
    byte[] TokenizerSha256,
    byte[] QuantizedSha256,
    int TemperatureQ16,
    ulong Seed,
    bool StopAtBos,
    int MaxNewTokens,
    int[] PromptTokens)
{
    public byte[] Hash() => new Canonical(ReceiptFormat.HeaderTag)
        .Text(Arithmetic)
        .Digest(ModelSha256).Digest(TokenizerSha256).Digest(QuantizedSha256)
        .I32(TemperatureQ16).U64(Seed).U8(StopAtBos ? (byte)1 : (byte)0).I32(MaxNewTokens)
        .I32s(PromptTokens)
        .Sha256();
}

/// <summary>One decode step: the logits the model gave at one position and the token picked from them.</summary>
/// <param name="Index">0 for the first generated token.</param>
/// <param name="Position">The position whose logits these are (the prompt's last position for step 0).</param>
/// <param name="InputToken">The token at <paramref name="Position"/>: the prompt's last token for step 0, else the previous step's token.</param>
/// <param name="LogitsSha256">SHA-256 of the vocab-size logits, each a little-endian int32 (Q16.16), as Gate 2 hashes them.</param>
/// <param name="Token">The token picked.</param>
public sealed record ReceiptStep(int Index, int Position, int InputToken, byte[] LogitsSha256, int Token)
{
    public byte[] Hash(ReadOnlySpan<byte> previous) => new Canonical(ReceiptFormat.StepTag)
        .Digest(previous)
        .I32(Index).I32(Position).I32(InputToken).Digest(LogitsSha256).I32(Token)
        .Sha256();
}

/// <summary>The last record: how many steps there were and why the run stopped. Its hash is the chain's head, which the seal signs.</summary>
public sealed record ReceiptEnd(int StepCount, StopReason Reason)
{
    public byte[] Hash(ReadOnlySpan<byte> previous) => new Canonical(ReceiptFormat.EndTag)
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
        byte[] h = Header.Hash();
        hashes.Add(h);
        foreach (ReceiptStep s in Steps)
        {
            h = s.Hash(h);
            hashes.Add(h);
        }
        hashes.Add(End.Hash(h));
        return hashes;
    }

    /// <summary>The end record's hash: one digest that commits to the whole run.</summary>
    public byte[] HeadHash() => RecordHashes()[^1];

    /// <summary>Every token: the prompt, then the generated tokens.</summary>
    public int[] AllTokens() => [.. Header.PromptTokens, .. Steps.Select(s => s.Token)];
}

/// <summary>A receipt chain with its seal: the signer's public key and both signatures over the head hash.</summary>
public sealed record SealedReceipt(ReceiptChain Chain, ReceiptSeal Seal);

/// <summary>Names and tags of receipt format 1.</summary>
public static class ReceiptFormat
{
    public const string Format = "dotproof-receipt/1";

    /// <summary>The integer arithmetic of Gates 0 to 2 as they are on main when Gate 3 lands.</summary>
    public const string Arithmetic = "dotproof-int/1";

    internal const string HeaderTag = "dotproof/receipt/1/header";
    internal const string StepTag = "dotproof/receipt/1/step";
    internal const string EndTag = "dotproof/receipt/1/end";
    internal const string SealTag = "dotproof/receipt/1/seal";
    internal const string KeyIdTag = "dotproof/key/1";

    /// <summary>ML-DSA context string (FIPS 204 lets a signer bind a signature to one use).</summary>
    internal static readonly byte[] MlDsaContext = "dotproof-receipt/1"u8.ToArray();
}
