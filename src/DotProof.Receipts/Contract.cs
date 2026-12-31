using System.Globalization;
using System.Text;

namespace DotProof.Receipts;

/// <summary>What kind of value a tool takes or gives.</summary>
public enum ContractType : byte
{
    Text = 0,
    Integer = 1,
    Boolean = 2,

    /// <summary>A list of token ids: what a model step takes and gives.</summary>
    Tokens = 3,
}

/// <summary>How sensitive a value is, from least to most.</summary>
public enum Sensitivity : byte
{
    Public = 0,
    Internal = 1,
    Personal = 2,
    Secret = 3,
}

/// <summary>What a tool does besides returning a value. Whoever defines the tool declares this; nothing here can see what a tool really does.</summary>
[Flags]
public enum ToolEffects : byte
{
    None = 0,

    /// <summary>Reads files, databases or other state on this machine.</summary>
    Read = 1,

    /// <summary>Changes state on this machine.</summary>
    Write = 2,

    /// <summary>Passes its arguments to something off this machine. A web request does this even if it only fetches.</summary>
    Send = 4,

    /// <summary>
    /// Gives a value that is less sensitive than its arguments, such as a redacted text. Without this effect, a result is
    /// at least as sensitive as the most sensitive argument.
    /// </summary>
    Declassify = 8,
}

/// <summary>A value that a contract holds or a step passes on, in the one written form that its hash covers.</summary>
public sealed record ContractValue
{
    private static readonly UTF8Encoding StrictUtf8 = new(encoderShouldEmitUTF8Identifier: false, throwOnInvalidBytes: true);

    public ContractType Type { get; }

    /// <summary>The value as text: the text itself, a decimal number, <c>true</c> or <c>false</c>, or token ids separated by single spaces.</summary>
    public string Written { get; }

    private ContractValue(ContractType type, string written) => (Type, Written) = (type, written);

    /// <summary>Throws <see cref="ArgumentException"/> if the text holds half of a surrogate pair, which has no UTF-8 form to hash.</summary>
    public static ContractValue Text(string value)
    {
        ArgumentNullException.ThrowIfNull(value);
        try { StrictUtf8.GetByteCount(value); }
        catch (EncoderFallbackException) { throw new ArgumentException("The text isn't valid Unicode.", nameof(value)); }
        return new(ContractType.Text, value);
    }

    public static ContractValue Integer(long value) => new(ContractType.Integer, value.ToString(CultureInfo.InvariantCulture));

    public static ContractValue Boolean(bool value) => new(ContractType.Boolean, value ? "true" : "false");

    public static ContractValue Tokens(IEnumerable<int> value)
    {
        int[] ids = [.. value];
        if (ids.Any(t => t < 0)) throw new ArgumentException("Token ids aren't negative.", nameof(value));
        return new(ContractType.Tokens, string.Join(' ', ids.Select(t => t.ToString(CultureInfo.InvariantCulture))));
    }

    /// <summary>Reads a written form. Throws <see cref="FormatException"/> unless it is exactly how the value is written.</summary>
    public static ContractValue Parse(ContractType type, string written)
    {
        ArgumentNullException.ThrowIfNull(written);
        ContractValue? value = null;
        try
        {
            value = type switch
            {
                ContractType.Text => Text(written),
                ContractType.Integer when long.TryParse(written, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long n) => Integer(n),
                ContractType.Boolean when written is "true" or "false" => Boolean(written == "true"),
                ContractType.Tokens => Tokens(ParseTokens(written)),
                _ => null,
            };
        }
        catch (Exception e) when (e is ArgumentException or OverflowException or FormatException) { }
        return value?.Written == written ? value : throw new FormatException($"Not a value of type {ContractFormat.TypeName(type)}.");
    }

    public string AsText() => Is(ContractType.Text);
    public long AsInteger() => long.Parse(Is(ContractType.Integer), CultureInfo.InvariantCulture);
    public bool AsBoolean() => Is(ContractType.Boolean) == "true";
    public int[] AsTokens() => ParseTokens(Is(ContractType.Tokens));

    /// <summary>
    /// SHA-256 over the type and the written form. A run's record holds these instead of the values. Someone who can guess
    /// a value can confirm the guess, so the hash of a short or predictable value doesn't hide it.
    /// </summary>
    public byte[] Sha256() => new Canonical(ContractFormat.ValueTag).U8((byte)Type).Bytes(StrictUtf8.GetBytes(Written)).Sha256();

    internal void Encode(Canonical c) => c.U8((byte)Type).Bytes(StrictUtf8.GetBytes(Written));

    private string Is(ContractType type) => Type == type ? Written
        : throw new InvalidOperationException($"The value is of type {ContractFormat.TypeName(Type)}, not {ContractFormat.TypeName(type)}.");

    private static int[] ParseTokens(string written) =>
        written.Length == 0 ? [] : [.. written.Split(' ').Select(s => int.Parse(s, NumberStyles.None, CultureInfo.InvariantCulture))];
}

/// <summary>A tool's parameter.</summary>
public sealed record ContractParameter(string Name, ContractType Type);

/// <summary>A value the plan is given when it runs.</summary>
public sealed record ContractInput(string Name, ContractType Type, Sensitivity Sensitivity);

/// <summary>Marks a tool as a run of a DotProof model. Each call then needs a receipt, which anyone can replay.</summary>
/// <param name="QuantizedSha256">The integer model that must run, as receipts name it (<see cref="ReceiptHeader.QuantizedSha256"/>).</param>
/// <param name="MaxNewTokens">The largest token limit a call's receipt may state.</param>
public sealed record ContractModel(byte[] QuantizedSha256, int MaxNewTokens);

/// <summary>What a tool takes, gives, does and may cost.</summary>
/// <param name="OutputSensitivity">How sensitive the result is by itself. It counts as more sensitive if an argument is (see <see cref="ToolEffects.Declassify"/>).</param>
/// <param name="MaxCostMicroUsd">The most one call may cost, in millionths of a US dollar.</param>
/// <param name="MaxCalls">The most steps of a plan that may call the tool.</param>
/// <param name="Model">Set if the tool is a DotProof model; it then takes and gives tokens and has no effects.</param>
public sealed record ContractTool(string Name, IReadOnlyList<ContractParameter> Parameters, ContractType Output, Sensitivity OutputSensitivity,
    ToolEffects Effects, long MaxCostMicroUsd, int MaxCalls, ContractModel? Model = null);

/// <summary>Where an argument's value comes from.</summary>
public abstract record ContractSource
{
    private ContractSource() { }

    /// <summary>A value written in the contract, which counts as public.</summary>
    public sealed record Constant(ContractValue Value) : ContractSource;

    /// <summary>One of the plan's inputs.</summary>
    public sealed record Input(string Name) : ContractSource;

    /// <summary>The result of an earlier step.</summary>
    public sealed record StepOutput(string Step) : ContractSource;
}

/// <summary>An argument of a step: the tool's parameter and where its value comes from.</summary>
public sealed record ContractArgument(string Parameter, ContractSource Source);

/// <summary>One tool call of a plan, with an argument for each of the tool's parameters, in their order.</summary>
public sealed record ContractStep(string Id, string Tool, IReadOnlyList<ContractArgument> Arguments);

/// <summary>What a plan may do at most.</summary>
/// <param name="MaxCostMicroUsd">The most the whole plan may cost, in millionths of a US dollar.</param>
/// <param name="MaxSent">The most sensitive value that may reach a tool with <see cref="ToolEffects.Send"/>.</param>
/// <param name="Allowed">The effects its tools may have.</param>
public sealed record ContractPolicy(long MaxCostMicroUsd, Sensitivity MaxSent, ToolEffects Allowed);

/// <summary>
/// A plan of tool calls with the policy it must keep to. Steps run in order, each at most once, without branches or
/// loops, so <see cref="ContractCheck"/> can tell before a run what every run can cost and send.
/// </summary>
public sealed record PlanContract(string Name, ContractPolicy Policy, IReadOnlyList<ContractTool> Tools, IReadOnlyList<ContractInput> Inputs, IReadOnlyList<ContractStep> Steps);

/// <summary>The contract format: names, limits and hashes.</summary>
public static class ContractFormat
{
    public const string Format = "dotproof-contract/1";

    public const int MaxTools = 256, MaxInputs = 256, MaxSteps = 1024, MaxParameters = 16, MaxNameLength = 64;

    /// <summary>The largest amount a contract can name: a billion dollars. Sums over a plan can't overflow.</summary>
    public const long MaxAmountMicroUsd = 1_000_000_000_000_000;

    internal const string BodyTag = "dotproof/contract/1/body";
    internal const string ToolTag = "dotproof/contract/1/tool";
    internal const string ValueTag = "dotproof/contract/1/value";

    /// <summary>The contract's hash, which a run's record names. Throws <see cref="ArgumentException"/> for a name that isn't printable ASCII or a model hash that isn't 32 bytes.</summary>
    public static byte[] Hash(PlanContract contract)
    {
        ArgumentNullException.ThrowIfNull(contract);
        Canonical c = new Canonical(BodyTag).Text(contract.Name)
            .U64((ulong)contract.Policy.MaxCostMicroUsd).U8((byte)contract.Policy.MaxSent).U8((byte)contract.Policy.Allowed);
        c.U32((uint)contract.Tools.Count);
        foreach (ContractTool t in contract.Tools) c.Digest(ToolSha256(t));
        c.U32((uint)contract.Inputs.Count);
        foreach (ContractInput i in contract.Inputs) c.Text(i.Name).U8((byte)i.Type).U8((byte)i.Sensitivity);
        c.U32((uint)contract.Steps.Count);
        foreach (ContractStep s in contract.Steps)
        {
            c.Text(s.Id).Text(s.Tool).U32((uint)s.Arguments.Count);
            foreach (ContractArgument a in s.Arguments)
            {
                c.Text(a.Parameter);
                switch (a.Source)
                {
                    case ContractSource.Constant v: v.Value.Encode(c.U8(0)); break;
                    case ContractSource.Input i: c.U8(1).Text(i.Name); break;
                    case ContractSource.StepOutput o: c.U8(2).Text(o.Step); break;
                    default: throw new ArgumentException("An argument has no source.", nameof(contract));
                }
            }
        }
        return c.Sha256();
    }

    public static string HashHex(PlanContract contract) => Convert.ToHexStringLower(Hash(contract));

    /// <summary>A hash over everything a tool declares, to tell whether two definitions are the same.</summary>
    public static byte[] ToolSha256(ContractTool tool)
    {
        ArgumentNullException.ThrowIfNull(tool);
        Canonical c = new Canonical(ToolTag).Text(tool.Name).U32((uint)tool.Parameters.Count);
        foreach (ContractParameter p in tool.Parameters) c.Text(p.Name).U8((byte)p.Type);
        c.U8((byte)tool.Output).U8((byte)tool.OutputSensitivity).U8((byte)tool.Effects).U64((ulong)tool.MaxCostMicroUsd).I32(tool.MaxCalls);
        if (tool.Model is { } m) c.U8(1).Digest(m.QuantizedSha256).I32(m.MaxNewTokens);
        else c.U8(0);
        return c.Sha256();
    }

    /// <summary>Whether a contract, tool, parameter, input or step can have this name: 1 to 64 of a-z, 0-9, dot, hyphen and underscore.</summary>
    public static bool IsName(string? name) => name is { Length: > 0 and <= MaxNameLength }
        && name.All(c => char.IsAsciiLetterLower(c) || char.IsAsciiDigit(c) || c is '.' or '-' or '_');

    public static string TypeName(ContractType t) => t switch
    {
        ContractType.Text => "text",
        ContractType.Integer => "integer",
        ContractType.Boolean => "boolean",
        ContractType.Tokens => "tokens",
        _ => "unknown",
    };

    public static string SensitivityName(Sensitivity s) => s switch
    {
        Sensitivity.Public => "public",
        Sensitivity.Internal => "internal",
        Sensitivity.Personal => "personal",
        Sensitivity.Secret => "secret",
        _ => "unknown",
    };

    internal static readonly (ToolEffects Effect, string Name)[] EffectNames =
        [(ToolEffects.Read, "read"), (ToolEffects.Write, "write"), (ToolEffects.Send, "send"), (ToolEffects.Declassify, "declassify")];

    internal const ToolEffects AllEffects = ToolEffects.Read | ToolEffects.Write | ToolEffects.Send | ToolEffects.Declassify;

    /// <summary>The effects' names, in a fixed order.</summary>
    public static IReadOnlyList<string> EffectList(ToolEffects effects) => [.. EffectNames.Where(e => effects.HasFlag(e.Effect)).Select(e => e.Name)];

    /// <summary>An amount in dollars, for messages.</summary>
    public static string Dollars(long microUsd) => "$" + (microUsd / 1_000_000m).ToString("0.00####", CultureInfo.InvariantCulture);
}
