using System.Security.Cryptography;

namespace DotProof.Receipts;

/// <summary>One call a run made.</summary>
/// <param name="Step">The contract's step that made it.</param>
/// <param name="OutputSha256">The result's hash (<see cref="ContractValue.Sha256"/>).</param>
/// <param name="CostMicroUsd">What it cost, in millionths of a US dollar.</param>
/// <param name="ReceiptHead">For a model's call, the head of the receipt of that run; otherwise null.</param>
public sealed record ContractCall(string Step, byte[] OutputSha256, long CostMicroUsd, byte[]? ReceiptHead = null);

/// <summary>
/// The record of one run of a contract: the inputs' hashes in the contract's order, then the calls in the order of its
/// steps. A run that stopped early has fewer calls than the contract has steps. Arguments aren't recorded, because the
/// contract says where each comes from: the record has no way to describe a run that passed something else.
/// </summary>
public sealed record ContractRun(byte[] ContractSha256, IReadOnlyList<byte[]> InputSha256, IReadOnlyList<ContractCall> Calls);

/// <summary>A run's record with its seal (both signatures, in the contract-run domain).</summary>
public sealed record SealedContractRun(ContractRun Run, ReceiptSeal Seal)
{
    /// <summary>Whether the seal is valid for this record.</summary>
    public bool SealValid()
    {
        byte[] hash;
        try { hash = ContractRunFormat.Hash(Run); }
        catch (ArgumentException) { return false; }
        return Try(() => Seal.MlDsa65Valid(SealDomain.ContractRun, hash)) && Try(() => Seal.Ed25519Valid(SealDomain.ContractRun, hash));
    }

    // A malformed key or signature makes the libraries throw; that is a failed check, not a crash.
    private static bool Try(Func<bool> check)
    {
        try { return check(); }
        catch (Exception e) when (e is ArgumentException or InvalidOperationException or FormatException
            or Org.BouncyCastle.Crypto.CryptoException or IndexOutOfRangeException) { return false; }
    }
}

/// <summary>
/// The format of a run's record. It is sealed like receipts and links, with the same keys but over its own tag and
/// ML-DSA-65 context (<c>dotproof-contract-run/1</c>), so no seal can be passed off as another kind.
/// </summary>
public static class ContractRunFormat
{
    public const string Format = "dotproof-contract-run/1";

    internal const string BodyTag = "dotproof/contract-run/1/body";
    internal const string SealTag = "dotproof/contract-run/1/seal";
    internal static readonly byte[] MlDsaContext = "dotproof-contract-run/1"u8.ToArray();

    /// <summary>The record's hash, which its seal signs. Throws <see cref="ArgumentException"/> if a digest isn't 32 bytes or a step's name isn't printable ASCII.</summary>
    public static byte[] Hash(ContractRun run)
    {
        ArgumentNullException.ThrowIfNull(run);
        Canonical c = new Canonical(BodyTag).Digest(run.ContractSha256).U32((uint)run.InputSha256.Count);
        foreach (byte[] input in run.InputSha256) c.Digest(input);
        c.U32((uint)run.Calls.Count);
        foreach (ContractCall call in run.Calls)
        {
            c.Text(call.Step).Digest(call.OutputSha256).U64((ulong)call.CostMicroUsd);
            if (call.ReceiptHead is { } head) c.U8(1).Digest(head);
            else c.U8(0);
        }
        return c.Sha256();
    }

    public static string HashHex(ContractRun run) => Convert.ToHexStringLower(Hash(run));
}

/// <summary>A tool did something its contract rules out, or was given something other than the contract says.</summary>
public sealed class ContractViolationException(string message) : InvalidOperationException(message);

/// <summary>
/// Runs a contract one step at a time: gives the caller each call to make, in order and with its arguments, and records
/// what came back. It makes no calls itself.
/// </summary>
/// <example><code>
/// var session = new ContractSession(contract, inputs);
/// while (session.Next is { } step) session.Complete(CallTool(step.Tool, session.Arguments), cost);
/// SealedContractRun record = key.Seal(session.Record());
/// </code></example>
public sealed class ContractSession
{
    private readonly PlanContract _contract;
    private readonly Dictionary<string, ContractTool> _tools;
    private readonly IReadOnlyDictionary<string, ContractValue> _inputs;
    private readonly Dictionary<string, ContractValue> _results = [];
    private readonly List<ContractCall> _calls = [];
    private readonly byte[] _hash;
    private string? _violation;

    /// <summary>Throws <see cref="ArgumentException"/> if <see cref="ContractCheck"/> finds a problem, or the inputs aren't exactly the contract's.</summary>
    public ContractSession(PlanContract contract, IReadOnlyDictionary<string, ContractValue> inputs)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        ContractReport report = ContractCheck.Check(contract);
        if (!report.Accepted) throw new ArgumentException($"The contract can't be run: {report.Problems[0]}.", nameof(contract));
        foreach (ContractInput i in contract.Inputs)
        {
            if (!inputs.TryGetValue(i.Name, out ContractValue? value)) throw new ArgumentException($"Input {i.Name} is missing.", nameof(inputs));
            if (value.Type != i.Type) throw new ArgumentException($"Input {i.Name} is {ContractFormat.TypeName(i.Type)}, not {ContractFormat.TypeName(value.Type)}.", nameof(inputs));
        }
        if (inputs.Count != contract.Inputs.Count) throw new ArgumentException("There is an input the contract doesn't define.", nameof(inputs));
        (_contract, _inputs, _hash) = (contract, new Dictionary<string, ContractValue>(inputs), ContractFormat.Hash(contract));
        _tools = contract.Tools.ToDictionary(t => t.Name);
    }

    /// <summary>The step to make a call for now, or null once every step has been made or a tool has broken the contract.</summary>
    public ContractStep? Next => _violation is null && _calls.Count < _contract.Steps.Count ? _contract.Steps[_calls.Count] : null;

    /// <summary>The next call's arguments, in the order of the tool's parameters.</summary>
    public IReadOnlyList<ContractValue> Arguments => [.. Current().Arguments.Select(a => a.Source switch
    {
        ContractSource.Constant c => c.Value,
        ContractSource.Input i => _inputs[i.Name],
        ContractSource.StepOutput o => _results[o.Step],
        _ => throw new InvalidOperationException("An argument has no source."),
    })];

    /// <summary>What the calls so far have cost.</summary>
    public long SpentMicroUsd => _calls.Sum(c => c.CostMicroUsd);

    /// <summary>
    /// Records the result of the next step's call and moves on. Throws <see cref="ContractViolationException"/> if the result
    /// has the wrong type or the call cost too much. The run can't go on or be recorded after that.
    /// </summary>
    public void Complete(ContractValue output, long costMicroUsd = 0)
    {
        ArgumentNullException.ThrowIfNull(output);
        ContractStep step = Current();
        if (_tools[step.Tool].Model is not null) throw new InvalidOperationException($"Step {step.Id} runs a model, so it is completed with the run's receipt chain.");
        Add(step, output, costMicroUsd, null);
    }

    /// <summary>
    /// Records the next step's model run and moves on. The result is the tokens the run generated, a stop token included.
    /// Throws as the other overload does, and also if the chain is for another model, prompt or a larger token limit.
    /// </summary>
    public void Complete(ReceiptChain chain, long costMicroUsd = 0)
    {
        ArgumentNullException.ThrowIfNull(chain);
        ContractStep step = Current();
        if (_tools[step.Tool].Model is not { } model) throw new InvalidOperationException($"Step {step.Id} doesn't run a model.");
        if (Verifier.CheckStructure(chain) is string problem) throw Violation($"step {step.Id}: {problem}");
        if (ModelProblem(model, chain, Arguments[0].Sha256()) is string mismatch) throw Violation($"step {step.Id}: {mismatch}");
        Add(step, ModelOutput(chain), costMicroUsd, chain.HeadHash());
    }

    /// <summary>
    /// The record of the calls made so far. If steps are left, it is the record of a run that stopped there. Throws
    /// <see cref="ContractViolationException"/> if a tool broke the contract, because a record without that call would hide it.
    /// </summary>
    public ContractRun Record() => _violation is not null ? throw new ContractViolationException($"The run broke its contract: {_violation}.")
        : new(_hash, [.. _contract.Inputs.Select(i => _inputs[i.Name].Sha256())], [.. _calls]);

    private ContractStep Current() => Next ?? throw new InvalidOperationException(_violation is null ? "Every step has been made." : $"The run broke its contract: {_violation}.");

    private void Add(ContractStep step, ContractValue output, long cost, byte[]? head)
    {
        ContractTool tool = _tools[step.Tool];
        if (output.Type != tool.Output) throw Violation($"step {step.Id}: {tool.Name} gave {ContractFormat.TypeName(output.Type)}, not {ContractFormat.TypeName(tool.Output)}");
        ArgumentOutOfRangeException.ThrowIfNegative(cost);
        if (cost > tool.MaxCostMicroUsd) throw Violation($"step {step.Id}: {tool.Name} cost {ContractFormat.Dollars(cost)}, over its limit of {ContractFormat.Dollars(tool.MaxCostMicroUsd)}");
        _results.Add(step.Id, output);
        _calls.Add(new ContractCall(step.Id, output.Sha256(), cost, head));
    }

    private ContractViolationException Violation(string what)
    {
        _violation = what;
        return new($"The run broke its contract: {what}.");
    }

    /// <summary>Why a well-formed chain isn't the model run a step calls for, or null.</summary>
    internal static string? ModelProblem(ContractModel model, ReceiptChain chain, byte[] promptSha256)
    {
        ReceiptHeader h = chain.Header;
        if (!CryptographicOperations.FixedTimeEquals(h.QuantizedSha256, model.QuantizedSha256)) return "the receipt is for another model than the contract names";
        if (h.MaxNewTokens > model.MaxNewTokens) return $"the receipt's token limit is {h.MaxNewTokens}; the contract's is {model.MaxNewTokens}";
        if (!CryptographicOperations.FixedTimeEquals(ContractValue.Tokens(h.PromptTokens).Sha256(), promptSha256)) return "the receipt's prompt is not what the contract passes to this step";
        return null;
    }

    internal static ContractValue ModelOutput(ReceiptChain chain) => ContractValue.Tokens(chain.Steps.Select(s => s.Token));
}

/// <summary>
/// Checks a run's record against the contract the verifier expects: that a trusted key sealed it, that the contract keeps
/// to its own policy, and that the calls are the contract's steps, in order, each within its limits. A model's call must
/// come with its receipt, sealed by a trusted key too, for the contract's model and with the prompt the contract passes.
/// </summary>
/// <remarks>
/// For other tools the record is the signer's word: nothing here shows that a tool was called, or what it did. Receipts are
/// checked without replaying them; <see cref="Verifier"/> does that.
/// </remarks>
public static class ContractRunVerifier
{
    /// <param name="receipts">The receipts of the model calls, in any order. One that no call names is a failed check.</param>
    public static VerifyResult Verify(SealedContractRun run, PlanContract contract, IReadOnlyList<SealedReceipt> receipts, IReadOnlyList<ReceiptPublicKey> trusted)
    {
        ArgumentNullException.ThrowIfNull(run);
        ArgumentNullException.ThrowIfNull(contract);
        ArgumentNullException.ThrowIfNull(receipts);
        ArgumentNullException.ThrowIfNull(trusted);
        var checks = new List<VerifyCheck>();
        void Add(string name, bool ok, string detail) => checks.Add(new VerifyCheck(name, ok, detail));

        ReceiptPublicKey key = run.Seal.PublicKey;
        bool trustedSeal = trusted.Any(k => k.SameKey(key));
        Add("trusted key", trustedSeal, trustedSeal ? $"key {key.KeyIdHex[..16]}" : $"key {key.KeyIdHex[..16]} is not one of the {trusted.Count} trusted key(s)");
        bool valid = run.SealValid();
        Add("seal", valid, valid ? "valid" : "INVALID for this record");

        ContractReport report = ContractCheck.Check(contract);
        Add("contract", report.Accepted, report.Accepted ? $"{contract.Name}: at most {ContractFormat.Dollars(report.MaxCostMicroUsd)}" : string.Join("; ", report.Problems));
        if (!report.Accepted) return new VerifyResult(checks);
        ContractRun r = run.Run;
        bool same = Eq(r.ContractSha256, ContractFormat.Hash(contract));
        Add("contract hash", same, same ? "the record names this contract" : "the record names another contract");
        if (!same) return new VerifyResult(checks);

        string? shape = r.InputSha256.Count != contract.Inputs.Count ? $"{r.InputSha256.Count} input(s); the contract has {contract.Inputs.Count}"
            : r.Calls.Count > contract.Steps.Count ? $"{r.Calls.Count} calls; the contract has {contract.Steps.Count} steps"
            : r.Calls.Zip(contract.Steps).FirstOrDefault(x => x.First.Step != x.Second.Id) is { First: { } other, Second: { } due } ? $"a call for {other.Step} where the contract has step {due.Id}"
            : null;
        Add("steps", shape is null, shape ?? $"{r.Calls.Count} of {contract.Steps.Count} steps made, in order");
        if (shape is not null) return new VerifyResult(checks);

        var tools = contract.Tools.ToDictionary(t => t.Name);
        var values = new Dictionary<ContractSource, byte[]>(); // hashes of the inputs and of the results so far
        foreach ((ContractInput i, byte[] hash) in contract.Inputs.Zip(r.InputSha256)) values[new ContractSource.Input(i.Name)] = hash;
        var used = new HashSet<string>();
        Int128 spent = 0;
        foreach ((ContractCall call, ContractStep step) in r.Calls.Zip(contract.Steps))
        {
            ContractTool tool = tools[step.Tool];
            values[new ContractSource.StepOutput(step.Id)] = call.OutputSha256;
            spent += call.CostMicroUsd;
            bool within = call.CostMicroUsd >= 0 && call.CostMicroUsd <= tool.MaxCostMicroUsd;
            if (!within) Add($"step {step.Id} cost", false, $"{call.CostMicroUsd} micro-dollars; {tool.Name} may cost 0 to {tool.MaxCostMicroUsd}");
            if (tool.Model is null)
            {
                if (call.ReceiptHead is not null) Add($"step {step.Id}", false, $"names a receipt, but {tool.Name} is not a model");
                continue;
            }
            byte[] prompt = step.Arguments[0].Source is ContractSource.Constant c ? c.Value.Sha256() : values[step.Arguments[0].Source];
            string? problem = CheckModelCall(call, tool.Model, prompt, receipts, trusted);
            Add($"step {step.Id} receipt", problem is null, problem ?? $"head {Convert.ToHexStringLower(call.ReceiptHead!)[..16]}, for the contract's model and prompt");
            if (call.ReceiptHead is not null) used.Add(Convert.ToHexStringLower(call.ReceiptHead));
        }
        bool afforded = spent >= 0 && spent <= contract.Policy.MaxCostMicroUsd;
        Add("total cost", afforded, afforded ? $"{ContractFormat.Dollars((long)spent)} of {ContractFormat.Dollars(contract.Policy.MaxCostMicroUsd)}" : $"{spent} micro-dollars; the policy allows 0 to {contract.Policy.MaxCostMicroUsd}");
        int stray = receipts.Count(x => !used.Contains(Convert.ToHexStringLower(x.Chain.HeadHash())));
        if (stray > 0) Add("receipts", false, $"{stray} of the {receipts.Count} receipt(s) given belong to no call of this run");
        return new VerifyResult(checks);
    }

    private static string? CheckModelCall(ContractCall call, ContractModel model, byte[] prompt, IReadOnlyList<SealedReceipt> receipts, IReadOnlyList<ReceiptPublicKey> trusted)
    {
        if (call.ReceiptHead is not { } head) return "the step runs a model, but the record names no receipt";
        if (receipts.FirstOrDefault(x => Eq(x.Chain.HeadHash(), head)) is not { } receipt) return $"the receipt with head {Convert.ToHexStringLower(head)} was not given";
        VerifyResult result = Verifier.Verify(receipt, new VerifyOptions(trusted, Replay: ReplayMode.None));
        if (!result.Passed) return $"{result.FirstFailure!.Name}: {result.FirstFailure.Detail}";
        if (ContractSession.ModelProblem(model, receipt.Chain, prompt) is string mismatch) return mismatch;
        return Eq(ContractSession.ModelOutput(receipt.Chain).Sha256(), call.OutputSha256) ? null : "the record's result is not the tokens the receipt lists";
    }

    private static bool Eq(byte[] a, byte[] b) => CryptographicOperations.FixedTimeEquals(a, b);
}
