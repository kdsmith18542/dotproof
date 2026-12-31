namespace DotProof.Receipts;

/// <summary>What is known about every run of a contract before it runs.</summary>
/// <param name="Problems">Why the contract can't be accepted; empty if it can.</param>
/// <param name="MaxCostMicroUsd">The most a run can cost if every tool keeps to its own limit.</param>
/// <param name="Sent">The most sensitive value a run passes to a tool that sends, or null if none does.</param>
/// <param name="StepSensitivity">How sensitive each step's result is, by step id.</param>
/// <remarks>Only <paramref name="Problems"/> means anything if there are some.</remarks>
public sealed record ContractReport(IReadOnlyList<string> Problems, long MaxCostMicroUsd, Sensitivity? Sent, IReadOnlyDictionary<string, Sensitivity> StepSensitivity)
{
    public bool Accepted => Problems.Count == 0;
}

/// <summary>
/// Checks that a plan fits its tools and its policy, without running anything. The F# library checks a plan with this when
/// it compiles it, and a verifier does so again for a contract it is given, so neither has to trust the other.
/// </summary>
/// <remarks>
/// A plan has no branches or loops, so following each value through the steps once covers every run. A step's result is at
/// least as sensitive as each argument and as the tool says, unless the tool declassifies: then it is what the tool says.
/// </remarks>
public static class ContractCheck
{
    public static ContractReport Check(PlanContract contract)
    {
        ArgumentNullException.ThrowIfNull(contract);
        var problems = new List<string>();
        var labels = new Dictionary<string, Sensitivity>();

        ContractPolicy policy = contract.Policy;
        if (!ContractFormat.IsName(contract.Name)) problems.Add($"the contract's name is not {NameRule}");
        if (!Amount(policy.MaxCostMicroUsd)) problems.Add($"the policy's cost limit is not {AmountRule}");
        if (!Enum.IsDefined(policy.MaxSent)) problems.Add("the policy names an unknown sensitivity");
        if ((policy.Allowed & ~ContractFormat.AllEffects) != 0) problems.Add("the policy names an unknown effect");
        if (contract.Tools.Count > ContractFormat.MaxTools) problems.Add($"{contract.Tools.Count} tools; the most is {ContractFormat.MaxTools}");
        if (contract.Inputs.Count > ContractFormat.MaxInputs) problems.Add($"{contract.Inputs.Count} inputs; the most is {ContractFormat.MaxInputs}");
        if (contract.Steps.Count is 0 or > ContractFormat.MaxSteps) problems.Add($"{contract.Steps.Count} steps; a plan has 1 to {ContractFormat.MaxSteps}");
        if (problems.Count > 0) return new(problems, 0, null, labels);

        var tools = new Dictionary<string, ContractTool>();
        foreach (ContractTool t in contract.Tools)
        {
            int before = problems.Count;
            CheckTool(t, problems);
            if (problems.Count == before && !tools.TryAdd(t.Name, t)) problems.Add($"there are two tools named {t.Name}");
        }
        var inputs = new Dictionary<string, ContractInput>();
        foreach (ContractInput i in contract.Inputs)
        {
            if (!ContractFormat.IsName(i.Name)) problems.Add($"an input's name is not {NameRule}");
            else if (!Enum.IsDefined(i.Type) || !Enum.IsDefined(i.Sensitivity)) problems.Add($"input {i.Name} has an unknown type or sensitivity");
            else if (!inputs.TryAdd(i.Name, i)) problems.Add($"there are two inputs named {i.Name}");
        }
        // Steps are only worth following once what they refer to is sound.
        if (problems.Count > 0) return new(problems, 0, null, labels);

        long cost = 0;
        Sensitivity? sent = null;
        var calls = new Dictionary<string, int>();
        var results = new Dictionary<string, ContractType>();
        foreach (ContractStep s in contract.Steps)
        {
            if (!ContractFormat.IsName(s.Id)) { problems.Add($"a step's id is not {NameRule}"); continue; }
            if (results.ContainsKey(s.Id)) { problems.Add($"there are two steps named {s.Id}"); continue; }
            if (!tools.TryGetValue(s.Tool, out ContractTool? tool))
            {
                problems.Add($"step {s.Id} calls {(ContractFormat.IsName(s.Tool) ? s.Tool : "a tool")}, which the contract doesn't define");
                continue;
            }

            Sensitivity highest = Sensitivity.Public;
            if (s.Arguments.Count != tool.Parameters.Count) problems.Add($"step {s.Id} has {s.Arguments.Count} argument(s); {tool.Name} takes {tool.Parameters.Count}");
            foreach ((ContractArgument a, ContractParameter p) in s.Arguments.Zip(tool.Parameters))
            {
                if (a.Parameter != p.Name) { problems.Add($"step {s.Id} has an argument out of place: {tool.Name} takes {p.Name} there"); continue; }
                (ContractType Type, Sensitivity Label)? value = a.Source switch
                {
                    ContractSource.Constant c => (c.Value.Type, Sensitivity.Public),
                    ContractSource.Input i when inputs.TryGetValue(i.Name, out ContractInput? input) => (input.Type, input.Sensitivity),
                    ContractSource.StepOutput o when results.TryGetValue(o.Step, out ContractType type) => (type, labels[o.Step]),
                    _ => null,
                };
                if (value is not { } v)
                {
                    problems.Add($"step {s.Id} takes {p.Name} from {(a.Source is ContractSource.Input ? "an input the contract doesn't define" : "a step that doesn't come before it")}");
                    continue;
                }
                if (v.Type != p.Type) problems.Add($"step {s.Id} passes {ContractFormat.TypeName(v.Type)} as {p.Name}, which is {ContractFormat.TypeName(p.Type)}");
                if (v.Label > highest) highest = v.Label;
                if (tool.Effects.HasFlag(ToolEffects.Send))
                {
                    if (sent is null || v.Label > sent) sent = v.Label;
                    if (v.Label > policy.MaxSent)
                        problems.Add($"step {s.Id} sends {p.Name}, which is {ContractFormat.SensitivityName(v.Label)}; the policy lets nothing above {ContractFormat.SensitivityName(policy.MaxSent)} leave");
                }
            }

            ToolEffects refused = tool.Effects & ~policy.Allowed;
            if (refused != 0) problems.Add($"step {s.Id} calls {tool.Name}, whose effects the policy doesn't allow: {string.Join(", ", ContractFormat.EffectList(refused))}");
            int count = calls[tool.Name] = calls.GetValueOrDefault(tool.Name) + 1;
            if (count == tool.MaxCalls + 1L) problems.Add($"step {s.Id} calls {tool.Name} once more than its limit of {tool.MaxCalls}");
            cost += tool.MaxCostMicroUsd;
            results.Add(s.Id, tool.Output);
            labels.Add(s.Id, tool.Effects.HasFlag(ToolEffects.Declassify) || tool.OutputSensitivity > highest ? tool.OutputSensitivity : highest);
        }
        if (cost > policy.MaxCostMicroUsd) problems.Add($"the plan can cost {ContractFormat.Dollars(cost)}; the policy's limit is {ContractFormat.Dollars(policy.MaxCostMicroUsd)}");
        return new(problems, cost, sent, labels);
    }

    private const string NameRule = "1 to 64 of a-z, 0-9, dot, hyphen and underscore";
    private static readonly string AmountRule = $"from 0 to {ContractFormat.MaxAmountMicroUsd} micro-dollars";

    private static bool Amount(long microUsd) => microUsd is >= 0 and <= ContractFormat.MaxAmountMicroUsd;

    private static void CheckTool(ContractTool t, List<string> problems)
    {
        if (!ContractFormat.IsName(t.Name)) { problems.Add($"a tool's name is not {NameRule}"); return; }
        if (t.Parameters.Count > ContractFormat.MaxParameters) problems.Add($"tool {t.Name} has {t.Parameters.Count} parameters; the most is {ContractFormat.MaxParameters}");
        else if (!t.Parameters.All(p => ContractFormat.IsName(p.Name))) problems.Add($"tool {t.Name} has a parameter whose name is not {NameRule}");
        else if (t.Parameters.Select(p => p.Name).Distinct().Count() != t.Parameters.Count) problems.Add($"tool {t.Name} has two parameters with the same name");
        if (!Enum.IsDefined(t.Output) || !t.Parameters.All(p => Enum.IsDefined(p.Type))) problems.Add($"tool {t.Name} has an unknown type");
        if (!Enum.IsDefined(t.OutputSensitivity)) problems.Add($"tool {t.Name} has an unknown sensitivity");
        if ((t.Effects & ~ContractFormat.AllEffects) != 0) problems.Add($"tool {t.Name} has an unknown effect");
        if (!Amount(t.MaxCostMicroUsd)) problems.Add($"tool {t.Name}'s cost limit is not {AmountRule}");
        if (t.MaxCalls < 1) problems.Add($"tool {t.Name}'s call limit is below 1");
        if (t.Model is not { } m) return;
        if (t.Parameters is not [{ Type: ContractType.Tokens }] || t.Output != ContractType.Tokens) problems.Add($"tool {t.Name} is a model, so it takes one list of tokens and gives one");
        if (t.Effects != ToolEffects.None) problems.Add($"tool {t.Name} is a model, so it has no effects");
        if (m.QuantizedSha256.Length != 32) problems.Add($"tool {t.Name}'s model hash is not 32 bytes");
        if (m.MaxNewTokens < 1) problems.Add($"tool {t.Name}'s token limit is below 1");
    }
}
