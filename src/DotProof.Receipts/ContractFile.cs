using System.Text.Json;
using System.Text.Json.Serialization;

namespace DotProof.Receipts;

/// <summary>
/// Reads and writes contracts and the records of their runs as JSON. The types here are plain records with generated
/// serializers, so a trimmed or ahead-of-time compiled program can read what the F# library wrote.
/// </summary>
public static class ContractFile
{
    public static string Write(PlanContract contract)
    {
        ArgumentNullException.ThrowIfNull(contract);
        return JsonSerializer.Serialize(new ContractDto(ContractFormat.Format, contract.Name,
            new PolicyDto(contract.Policy.MaxCostMicroUsd, ContractFormat.SensitivityName(contract.Policy.MaxSent), [.. ContractFormat.EffectList(contract.Policy.Allowed)]),
            [.. contract.Tools.Select(t => new ToolDto(t.Name, [.. t.Parameters.Select(p => new ParameterDto(p.Name, ContractFormat.TypeName(p.Type)))],
                ContractFormat.TypeName(t.Output), ContractFormat.SensitivityName(t.OutputSensitivity), [.. ContractFormat.EffectList(t.Effects)], t.MaxCostMicroUsd, t.MaxCalls,
                t.Model is { } m ? new ModelDto(ReceiptFile.Hex(m.QuantizedSha256), m.MaxNewTokens) : null))],
            [.. contract.Inputs.Select(i => new InputDto(i.Name, ContractFormat.TypeName(i.Type), ContractFormat.SensitivityName(i.Sensitivity)))],
            [.. contract.Steps.Select(s => new ContractStepDto(s.Id, s.Tool, [.. s.Arguments.Select(ArgumentDto.Of)]))],
            ContractFormat.HashHex(contract)), ContractJson.Default.ContractDto);
    }

    /// <summary>
    /// Parses a contract file. Throws <see cref="InvalidDataException"/> if it is malformed or its stored hash differs from
    /// the hash recomputed from its contents. Doesn't check the plan; <see cref="ContractCheck"/> does.
    /// </summary>
    public static PlanContract Read(string json)
    {
        ContractDto dto = ReceiptFile.Parse(json, ContractJson.Default.ContractDto, "Not a contract", "Empty contract.");
        if (dto.Format != ContractFormat.Format) throw new InvalidDataException($"Unknown contract format {ReceiptFile.Short(dto.Format) ?? "(none)"}.");
        PolicyDto pd = Need(dto.Policy, "policy");
        var contract = new PlanContract(Name(dto.Name, "name"),
            new ContractPolicy(Need(pd.MaxCostMicroUsd, "max_cost_microusd"), ParseSensitivity(pd.MaxSent, "max_sent"), ParseEffects(pd.AllowedEffects, "allowed_effects")),
            [.. Items(dto.Tools, "tools").Select(t => new ContractTool(Name(t.Name, "tool name"),
                [.. Items(t.Parameters, "parameters").Select(p => new ContractParameter(Name(p.Name, "parameter name"), ParseType(p.Type)))],
                ParseType(t.Output), ParseSensitivity(t.OutputSensitivity, "output_sensitivity"), ParseEffects(t.Effects, "effects"),
                Need(t.MaxCostMicroUsd, "max_cost_microusd"), Need(t.MaxCalls, "max_calls"),
                t.Model is { } m ? new ContractModel(ReceiptFile.Digest(m.QuantizedSha256, "quantized_sha256"), Need(m.MaxNewTokens, "max_new_tokens")) : null))],
            [.. Items(dto.Inputs, "inputs").Select(i => new ContractInput(Name(i.Name, "input name"), ParseType(i.Type), ParseSensitivity(i.Sensitivity, "sensitivity")))],
            [.. Items(dto.Steps, "steps").Select(s => new ContractStep(Name(s.Id, "step id"), Name(s.Tool, "step's tool"), [.. Items(s.Arguments, "arguments").Select(a => a.Read())]))]);
        if (!string.Equals(Need(dto.ContractSha256, "contract_sha256"), ContractFormat.HashHex(contract), StringComparison.Ordinal))
            throw new InvalidDataException("The stored contract_sha256 differs from the contract's contents.");
        return contract;
    }

    public static string WriteRun(SealedContractRun sealedRun)
    {
        ArgumentNullException.ThrowIfNull(sealedRun);
        ContractRun r = sealedRun.Run;
        ReceiptSeal s = sealedRun.Seal;
        return JsonSerializer.Serialize(new ContractRunDto(ContractRunFormat.Format, ReceiptFile.Hex(r.ContractSha256), [.. r.InputSha256.Select(ReceiptFile.Hex)],
            [.. r.Calls.Select(c => new CallDto(c.Step, ReceiptFile.Hex(c.OutputSha256), c.CostMicroUsd, c.ReceiptHead is { } h ? ReceiptFile.Hex(h) : null))],
            new SealDto(s.PublicKey.KeyIdHex, Convert.ToBase64String(s.PublicKey.MlDsa65), Convert.ToBase64String(s.PublicKey.Ed25519),
                Convert.ToBase64String(s.MlDsa65Signature), Convert.ToBase64String(s.Ed25519Signature)),
            ContractRunFormat.HashHex(r)), ContractJson.Default.ContractRunDto);
    }

    /// <summary>
    /// Parses the record of a run. Throws <see cref="InvalidDataException"/> if it is malformed or its stored hash differs
    /// from the hash recomputed from its contents. Checks neither the seal nor the calls; <see cref="ContractRunVerifier"/> does.
    /// </summary>
    public static SealedContractRun ReadRun(string json)
    {
        ContractRunDto dto = ReceiptFile.Parse(json, ContractJson.Default.ContractRunDto, "Not a contract run", "Empty contract run.");
        if (dto.Format != ContractRunFormat.Format) throw new InvalidDataException($"Unknown contract-run format {ReceiptFile.Short(dto.Format) ?? "(none)"}.");
        var run = new ContractRun(ReceiptFile.Digest(Need(dto.ContractSha256, "contract_sha256"), "contract_sha256"),
            [.. Items(dto.InputSha256, "input_sha256").Select(h => ReceiptFile.Digest(h, "input_sha256"))],
            [.. Items(dto.Calls, "calls").Select(c => new ContractCall(Name(c.Step, "call's step"), ReceiptFile.Digest(Need(c.OutputSha256, "output_sha256"), "output_sha256"),
                Need(c.CostMicroUsd, "cost_microusd"), c.ReceiptHead is null ? null : ReceiptFile.Digest(c.ReceiptHead, "receipt_head")))]);
        if (!string.Equals(Need(dto.RunSha256, "run_sha256"), ContractRunFormat.HashHex(run), StringComparison.Ordinal))
            throw new InvalidDataException("The stored run_sha256 differs from the record's contents.");
        SealDto sd = Need(dto.Seal, "seal");
        ReceiptPublicKey key = ReceiptFile.PublicKeyOf(ReceiptFile.Base64(Need(sd.MlDsa65PublicKey, "ml_dsa_65_public_key"), "ml_dsa_65_public_key"),
            ReceiptFile.Base64(Need(sd.Ed25519PublicKey, "ed25519_public_key"), "ed25519_public_key"));
        if (!string.Equals(Need(sd.KeyId, "key_id"), key.KeyIdHex, StringComparison.Ordinal)) throw new InvalidDataException("The seal's key_id differs from its public keys.");
        return new(run, new ReceiptSeal(key, ReceiptFile.Base64(Need(sd.MlDsa65Signature, "ml_dsa_65_signature"), "ml_dsa_65_signature"),
            ReceiptFile.Base64(Need(sd.Ed25519Signature, "ed25519_signature"), "ed25519_signature")));
    }

    internal static T Need<T>(T? value, string name) where T : class => value ?? throw new InvalidDataException($"The file has no {name}.");
    internal static T Need<T>(T? value, string name) where T : struct => value ?? throw new InvalidDataException($"The file has no {name}.");

    private static IEnumerable<T> Items<T>(T?[]? items, string name) where T : class => Need(items, name).Select(i => Need(i, $"item in {name}"));

    // Names are printed and hashed as they are, so one with other characters is refused here already.
    internal static string Name(string? name, string what) =>
        ContractFormat.IsName(Need(name, what)) ? name! : throw new InvalidDataException($"The {what} is not 1 to {ContractFormat.MaxNameLength} of a-z, 0-9, dot, hyphen and underscore.");

    internal static ContractType ParseType(string? s) => Need(s, "type") switch
    {
        "text" => ContractType.Text,
        "integer" => ContractType.Integer,
        "boolean" => ContractType.Boolean,
        "tokens" => ContractType.Tokens,
        _ => throw new InvalidDataException("A type is not text, integer, boolean or tokens."),
    };

    private static Sensitivity ParseSensitivity(string? s, string name) => Need(s, name) switch
    {
        "public" => Sensitivity.Public,
        "internal" => Sensitivity.Internal,
        "personal" => Sensitivity.Personal,
        "secret" => Sensitivity.Secret,
        _ => throw new InvalidDataException($"{name} is not public, internal, personal or secret."),
    };

    private static ToolEffects ParseEffects(string?[]? names, string what)
    {
        ToolEffects all = ToolEffects.None;
        foreach (string name in Items(names, what))
        {
            ToolEffects effect = ContractFormat.EffectNames.FirstOrDefault(e => e.Name == name).Effect;
            if (effect == ToolEffects.None) throw new InvalidDataException($"{what} has an effect other than read, write, send and declassify.");
            if (all.HasFlag(effect)) throw new InvalidDataException($"{what} lists {name} twice.");
            all |= effect;
        }
        return all;
    }
}

internal sealed record ContractDto(
    [property: JsonPropertyName("format")] string? Format,
    [property: JsonPropertyName("name")] string? Name,
    [property: JsonPropertyName("policy")] PolicyDto? Policy,
    [property: JsonPropertyName("tools")] ToolDto?[]? Tools,
    [property: JsonPropertyName("inputs")] InputDto?[]? Inputs,
    [property: JsonPropertyName("steps")] ContractStepDto?[]? Steps,
    [property: JsonPropertyName("contract_sha256")] string? ContractSha256);

internal sealed record PolicyDto(
    [property: JsonPropertyName("max_cost_microusd")] long? MaxCostMicroUsd,
    [property: JsonPropertyName("max_sent")] string? MaxSent,
    [property: JsonPropertyName("allowed_effects")] string?[]? AllowedEffects);

internal sealed record ToolDto(
    [property: JsonPropertyName("name")] string? Name,
    [property: JsonPropertyName("parameters")] ParameterDto?[]? Parameters,
    [property: JsonPropertyName("output")] string? Output,
    [property: JsonPropertyName("output_sensitivity")] string? OutputSensitivity,
    [property: JsonPropertyName("effects")] string?[]? Effects,
    [property: JsonPropertyName("max_cost_microusd")] long? MaxCostMicroUsd,
    [property: JsonPropertyName("max_calls")] int? MaxCalls,
    [property: JsonPropertyName("model"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] ModelDto? Model); // models only

internal sealed record ModelDto(
    [property: JsonPropertyName("quantized_sha256")] string? QuantizedSha256,
    [property: JsonPropertyName("max_new_tokens")] int? MaxNewTokens);

internal sealed record ParameterDto(
    [property: JsonPropertyName("name")] string? Name,
    [property: JsonPropertyName("type")] string? Type);

internal sealed record InputDto(
    [property: JsonPropertyName("name")] string? Name,
    [property: JsonPropertyName("type")] string? Type,
    [property: JsonPropertyName("sensitivity")] string? Sensitivity);

internal sealed record ContractStepDto(
    [property: JsonPropertyName("id")] string? Id,
    [property: JsonPropertyName("tool")] string? Tool,
    [property: JsonPropertyName("arguments")] ArgumentDto?[]? Arguments);

/// <summary>An argument. Exactly one of the three sources is there.</summary>
internal sealed record ArgumentDto(
    [property: JsonPropertyName("parameter")] string? Parameter,
    [property: JsonPropertyName("constant"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] ConstantDto? Constant,
    [property: JsonPropertyName("input"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? Input,
    [property: JsonPropertyName("step"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? Step)
{
    public static ArgumentDto Of(ContractArgument a) => a.Source switch
    {
        ContractSource.Constant c => new(a.Parameter, new ConstantDto(ContractFormat.TypeName(c.Value.Type), c.Value.Written), null, null),
        ContractSource.Input i => new(a.Parameter, null, i.Name, null),
        ContractSource.StepOutput o => new(a.Parameter, null, null, o.Step),
        _ => throw new ArgumentException("An argument has no source."),
    };

    public ContractArgument Read() => new(ContractFile.Name(Parameter, "argument's parameter"), (Constant, Input, Step) switch
    {
        ({ } c, null, null) => new ContractSource.Constant(c.Read()),
        (null, { } i, null) => new ContractSource.Input(ContractFile.Name(i, "argument's input")),
        (null, null, { } s) => new ContractSource.StepOutput(ContractFile.Name(s, "argument's step")),
        _ => throw new InvalidDataException("An argument needs exactly one of constant, input and step."),
    });
}

internal sealed record ConstantDto(
    [property: JsonPropertyName("type")] string? Type,
    [property: JsonPropertyName("value")] string? Value)
{
    public ContractValue Read()
    {
        try { return ContractValue.Parse(ContractFile.ParseType(Type), ContractFile.Need(Value, "value")); }
        catch (FormatException e) { throw new InvalidDataException($"A constant can't be read: {e.Message}", e); }
    }
}

internal sealed record ContractRunDto(
    [property: JsonPropertyName("format")] string? Format,
    [property: JsonPropertyName("contract_sha256")] string? ContractSha256,
    [property: JsonPropertyName("input_sha256")] string?[]? InputSha256,
    [property: JsonPropertyName("calls")] CallDto?[]? Calls,
    [property: JsonPropertyName("seal")] SealDto? Seal,
    [property: JsonPropertyName("run_sha256")] string? RunSha256);

internal sealed record CallDto(
    [property: JsonPropertyName("step")] string? Step,
    [property: JsonPropertyName("output_sha256")] string? OutputSha256,
    [property: JsonPropertyName("cost_microusd")] long? CostMicroUsd,
    [property: JsonPropertyName("receipt_head"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? ReceiptHead); // models only

// People read a contract before they accept it, so a field that is there twice, of which only one would count, is refused.
[JsonSourceGenerationOptions(WriteIndented = true, UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow, AllowDuplicateProperties = false)]
[JsonSerializable(typeof(ContractDto))]
[JsonSerializable(typeof(ContractRunDto))]
internal sealed partial class ContractJson : JsonSerializerContext;
