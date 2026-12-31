using DotProof.Kernels;
using DotProof.Model;
using DotProof.Receipts;
using DotProof.Receipts.Conformance;

namespace DotProof.Kernels.Tests;

/// <summary>
/// Contracts of tool calls and the records of their runs: a plan is refused if any run of it could break its policy, a
/// record verifies only for the contract, order, limits and model receipts it claims, and changed files are rejected.
/// </summary>
public class ContractTests
{
    private const ToolEffects Everything = ToolEffects.Read | ToolEffects.Write | ToolEffects.Send | ToolEffects.Declassify;

    private static readonly ContractTool Lookup = new("lookup", [new("customer", ContractType.Text)], ContractType.Text, Sensitivity.Personal, ToolEffects.Read, 2_000, 1);
    private static readonly ContractTool Encode = new("encode", [new("text", ContractType.Text)], ContractType.Tokens, Sensitivity.Public, ToolEffects.None, 0, 1);
    private static readonly ContractTool Draft = new("draft", [new("prompt", ContractType.Tokens)], ContractType.Tokens, Sensitivity.Public, ToolEffects.None, 0, 1,
        new ContractModel(Gate3Check.Synthetic.QuantizedSha256, 8));
    private static readonly ContractTool Review = new("review", [new("text", ContractType.Tokens)], ContractType.Text, Sensitivity.Internal, ToolEffects.Declassify, 0, 1);
    private static readonly ContractTool Send = new("send", [new("to", ContractType.Text), new("body", ContractType.Text)], ContractType.Boolean, Sensitivity.Public, ToolEffects.Send, 10_000, 1);

    private static ContractArgument From(string parameter, string step) => new(parameter, new ContractSource.StepOutput(step));

    private static readonly PlanContract Reply = new("reply", new ContractPolicy(20_000, Sensitivity.Internal, Everything),
        [Lookup, Encode, Draft, Review, Send],
        [new("customer", ContractType.Text, Sensitivity.Personal)],
        [
            new("find", "lookup", [new("customer", new ContractSource.Input("customer"))]),
            new("encode", "encode", [From("text", "find")]),
            new("draft", "draft", [From("prompt", "encode")]),
            new("review", "review", [From("text", "draft")]),
            new("send", "send", [new("to", new ContractSource.Constant(ContractValue.Text("ops@example.com"))), From("body", "review")]),
        ]);

    private static readonly ReceiptSigningKey Key = ReceiptSigningKey.Generate();

    private static (ContractRun Run, SealedReceipt Receipt) RunReply()
    {
        var session = new ContractSession(Reply, new Dictionary<string, ContractValue> { ["customer"] = ContractValue.Text("c-17") });
        session.Complete(ContractValue.Text("a record"), 1_500);
        session.Complete(ContractValue.Tokens([1, 5, 77]));
        ReceiptChain chain = Recorder.Record(Gate3Check.Synthetic, session.Arguments[0].AsTokens(), 8);
        session.Complete(chain);
        Assert.Equal(chain.Steps.Select(s => s.Token), session.Arguments[0].AsTokens());
        session.Complete(ContractValue.Text("approved"));
        Assert.Equal(["ops@example.com", "approved"], session.Arguments.Select(a => a.AsText()));
        session.Complete(ContractValue.Boolean(true), 10_000);
        Assert.Null(session.Next);
        Assert.Equal(11_500, session.SpentMicroUsd);
        return (session.Record(), Key.Seal(chain));
    }

    private static VerifyResult Verify(ContractRun run, params SealedReceipt[] receipts) => ContractRunVerifier.Verify(Key.Seal(run), Reply, receipts, [Key.PublicKey]);

    private static void Refused(string problem, PlanContract contract) => Assert.Contains(ContractCheck.Check(contract).Problems, p => p.Contains(problem, StringComparison.Ordinal));

    private static PlanContract WithTool(ContractTool tool) => Reply with { Tools = [.. Reply.Tools.Select(t => t.Name == tool.Name ? tool : t)] };

    private static PlanContract WithStep(int index, ContractStep step) => Reply with { Steps = [.. Reply.Steps.Select((s, i) => i == index ? step : s)] };

    [Fact]
    public void A_plan_within_its_policy_is_accepted_with_what_it_can_do()
    {
        ContractReport report = ContractCheck.Check(Reply);
        Assert.Empty(report.Problems);
        Assert.Equal(12_000, report.MaxCostMicroUsd);
        Assert.Equal(Sensitivity.Internal, report.Sent);
        // Sensitivity follows the data through tools whose own result is public, until one that may lower it.
        Assert.Equal([Sensitivity.Personal, Sensitivity.Personal, Sensitivity.Personal, Sensitivity.Internal, Sensitivity.Internal],
            Reply.Steps.Select(s => report.StepSensitivity[s.Id]));
    }

    [Fact]
    public void A_plan_that_could_break_its_policy_is_refused()
    {
        Refused("step send sends body, which is personal", WithTool(Review with { Effects = ToolEffects.None }));
        Refused("step send sends body, which is internal", Reply with { Policy = Reply.Policy with { MaxSent = Sensitivity.Public } });
        Refused("the plan can cost $0.012; the policy's limit is $0.011999", Reply with { Policy = Reply.Policy with { MaxCostMicroUsd = 11_999 } });
        Refused("whose effects the policy doesn't allow: read", Reply with { Policy = Reply.Policy with { Allowed = Everything & ~ToolEffects.Read } });
        Refused("calls lookup once more than its limit of 1", Reply with { Steps = [.. Reply.Steps, Reply.Steps[0] with { Id = "again" }] });
    }

    [Fact]
    public void A_plan_that_does_not_hold_together_is_refused()
    {
        Refused("takes text from a step that doesn't come before it", WithStep(1, new("encode", "encode", [From("text", "review")])));
        Refused("takes text from a step that doesn't come before it", WithStep(1, new("encode", "encode", [From("text", "encode")])));
        Refused("an input the contract doesn't define", Reply with { Inputs = [] });
        Refused("passes tokens as text, which is text", WithStep(3, new("review", "encode", [From("text", "encode")])));
        Refused("has 1 argument(s); send takes 2", WithStep(4, new("send", "send", [From("to", "review")])));
        Refused("argument out of place", WithStep(4, new("send", "send", [From("body", "review"), From("to", "review")])));
        Refused("calls missing, which the contract doesn't define", WithStep(0, Reply.Steps[0] with { Tool = "missing" }));
        Refused("two steps named find", WithStep(1, Reply.Steps[1] with { Id = "find" }));
        Refused("two tools named lookup", Reply with { Tools = [.. Reply.Tools, Lookup] });
        Refused("two inputs named customer", Reply with { Inputs = [.. Reply.Inputs, .. Reply.Inputs] });
        Refused("0 steps", Reply with { Steps = [] });
        Refused("a step's id is not", WithStep(0, Reply.Steps[0] with { Id = "Find it" }));
        Refused("cost limit is not", WithTool(Lookup with { MaxCostMicroUsd = -1 }));
        Refused("cost limit is not", WithTool(Lookup with { MaxCostMicroUsd = long.MaxValue }));
        Refused("call limit is below 1", WithTool(Lookup with { MaxCalls = 0 }));
        Refused("unknown effect", WithTool(Lookup with { Effects = (ToolEffects)16 }));
        Refused("so it has no effects", WithTool(Draft with { Effects = ToolEffects.Declassify }));
        Refused("so it takes one list of tokens", WithTool(Draft with { Output = ContractType.Text }));
        Refused("model hash is not 32 bytes", WithTool(Draft with { Model = new ContractModel([1], 8) }));
    }

    [Fact]
    public void The_largest_plan_cannot_overflow_its_cost()
    {
        ContractTool dear = Lookup with { MaxCostMicroUsd = ContractFormat.MaxAmountMicroUsd, MaxCalls = int.MaxValue };
        PlanContract large = Reply with
        {
            Tools = [dear],
            Steps = [.. Enumerable.Range(0, ContractFormat.MaxSteps).Select(i => Reply.Steps[0] with { Id = $"s{i}" })],
        };
        ContractReport report = ContractCheck.Check(large);
        Assert.Equal(ContractFormat.MaxSteps * ContractFormat.MaxAmountMicroUsd, report.MaxCostMicroUsd);
        Assert.Contains("the plan can cost", Assert.Single(report.Problems));
    }

    [Fact]
    public void A_run_verifies_and_so_does_one_that_stopped()
    {
        (ContractRun run, SealedReceipt receipt) = RunReply();
        VerifyResult result = Verify(run, receipt);
        Assert.True(result.Passed, result.FirstFailure?.Detail);
        Assert.True(Verify(run with { Calls = [.. run.Calls.Take(3)] }, receipt).Passed);
        Assert.True(Verify(run with { Calls = [] }).Passed);
        SealedContractRun read = ContractFile.ReadRun(ContractFile.WriteRun(Key.Seal(run)));
        Assert.True(ContractRunVerifier.Verify(read, Reply, [receipt], [Key.PublicKey]).Passed);
    }

    [Fact]
    public void A_record_that_does_not_fit_its_contract_fails_even_with_a_trusted_seal()
    {
        (ContractRun run, SealedReceipt receipt) = RunReply();
        ContractRun With(int index, Func<ContractCall, ContractCall> change) => run with { Calls = [.. run.Calls.Select((c, i) => i == index ? change(c) : c)] };
        void Fails(string check, ContractRun changed, params SealedReceipt[] receipts)
        {
            VerifyResult result = Verify(changed, receipts);
            Assert.False(result.Passed);
            Assert.Contains(result.Checks, c => !c.Passed && c.Name == check);
        }

        Fails("step find cost", With(0, c => c with { CostMicroUsd = 2_001 }), receipt);
        Fails("step find cost", With(0, c => c with { CostMicroUsd = -1 }), receipt);
        Fails("total cost", With(0, c => c with { CostMicroUsd = long.MaxValue }), receipt);
        Fails("steps", run with { Calls = [run.Calls[1], run.Calls[0], .. run.Calls.Skip(2)] }, receipt);
        Fails("steps", run with { Calls = [.. run.Calls, run.Calls[4]] }, receipt);
        Fails("steps", run with { InputSha256 = [] }, receipt);
        Fails("contract hash", run with { ContractSha256 = new byte[32] }, receipt);
        Fails("step find", With(0, c => c with { ReceiptHead = receipt.Chain.HeadHash() }), receipt);

        // The model's call: no receipt, one that wasn't given, another prompt, result, model or token limit, and one too many.
        Fails("step draft receipt", With(2, c => c with { ReceiptHead = null }));
        Fails("step draft receipt", run);
        Fails("step draft receipt", With(1, c => c with { OutputSha256 = ContractValue.Tokens([1, 5, 78]).Sha256() }), receipt);
        Fails("step draft receipt", With(2, c => c with { OutputSha256 = ContractValue.Tokens([4]).Sha256() }), receipt);
        void OtherReceipt(ReceiptChain chain) => Fails("step draft receipt",
            With(2, c => c with { ReceiptHead = chain.HeadHash(), OutputSha256 = ContractValue.Tokens(chain.Steps.Select(s => s.Token)).Sha256() }), Key.Seal(chain));
        OtherReceipt(Recorder.Record(Gate3Check.Synthetic, [1, 5, 77], 9));
        OtherReceipt(Recorder.Record(Gate3Check.SyntheticSettings, [1, 5, 77], 8, 0, 0, []));
        Fails("step draft receipt", run, ReceiptSigningKey.Generate().Seal(receipt.Chain));
        Fails("receipts", run, receipt, Key.Seal(Gate3Check.SyntheticGreedy(IsaPath.Scalar)));
    }

    [Fact]
    public void A_record_needs_a_trusted_seal_of_its_own_kind_and_a_sound_contract()
    {
        (ContractRun run, SealedReceipt receipt) = RunReply();
        SealedContractRun good = Key.Seal(run);
        Assert.False(ContractRunVerifier.Verify(good, Reply, [receipt], [ReceiptSigningKey.Generate().PublicKey]).Passed);
        Assert.False(ContractRunVerifier.Verify(good with { Run = run with { Calls = [.. run.Calls.Take(3)] } }, Reply, [receipt], [Key.PublicKey]).Passed);
        Assert.False(new SealedContractRun(run, receipt.Seal).SealValid());
        Assert.False(new SealedContractRun(run, Key.Sign(SealDomain.Link, ContractRunFormat.Hash(run))).SealValid());

        // A signer who writes a contract that breaks its own policy gets nowhere, although the record names it.
        PlanContract loose = Reply with { Policy = Reply.Policy with { MaxSent = Sensitivity.Public } };
        VerifyResult result = ContractRunVerifier.Verify(Key.Seal(run with { ContractSha256 = ContractFormat.Hash(loose) }), loose, [receipt], [Key.PublicKey]);
        Assert.Equal("contract", result.FirstFailure!.Name);
    }

    [Fact]
    public void A_session_stops_for_good_when_a_tool_breaks_the_contract()
    {
        var inputs = new Dictionary<string, ContractValue> { ["customer"] = ContractValue.Text("c-17") };
        var dear = new ContractSession(Reply, inputs);
        Assert.Throws<ContractViolationException>(() => dear.Complete(ContractValue.Text(""), 2_001));
        Assert.Null(dear.Next);
        Assert.Throws<InvalidOperationException>(() => dear.Arguments);
        Assert.Throws<ContractViolationException>(() => dear.Record());

        var wrongType = new ContractSession(Reply, inputs);
        Assert.Throws<ContractViolationException>(() => wrongType.Complete(ContractValue.Integer(1)));

        var model = new ContractSession(Reply, inputs);
        model.Complete(ContractValue.Text("a record"));
        model.Complete(ContractValue.Tokens([1, 5, 77]));
        Assert.Equal("draft", model.Next!.Id);
        Assert.Throws<InvalidOperationException>(() => model.Complete(ContractValue.Tokens([4])));
        Assert.Equal(2, model.Record().Calls.Count); // that was a mistake of the caller, not of a tool
        Assert.Throws<ContractViolationException>(() => model.Complete(Recorder.Record(Gate3Check.Synthetic, [1, 5, 78], 8)));

        Assert.Throws<ArgumentException>(() => new ContractSession(Reply, new Dictionary<string, ContractValue>()));
        Assert.Throws<ArgumentException>(() => new ContractSession(Reply, new Dictionary<string, ContractValue> { ["customer"] = ContractValue.Integer(17) }));
        Assert.Throws<ArgumentException>(() => new ContractSession(Reply, new Dictionary<string, ContractValue>(inputs) { ["other"] = ContractValue.Integer(17) }));
        Assert.Throws<ArgumentException>(() => new ContractSession(Reply with { Steps = [] }, inputs));
    }

    [Fact]
    public void Values_have_one_written_form()
    {
        foreach (ContractValue v in new[] { ContractValue.Text(""), ContractValue.Text(" é\n"), ContractValue.Integer(long.MinValue), ContractValue.Boolean(false), ContractValue.Tokens([]), ContractValue.Tokens([0, 31999]) })
            Assert.Equal(v, ContractValue.Parse(v.Type, v.Written));
        foreach ((ContractType type, string written) in new[] { (ContractType.Integer, "+1"), (ContractType.Integer, "01"), (ContractType.Integer, "-0"), (ContractType.Integer, "9223372036854775808"),
            (ContractType.Boolean, "True"), (ContractType.Tokens, "1  2"), (ContractType.Tokens, " 1"), (ContractType.Tokens, "-1"), (ContractType.Tokens, "2147483648"), (ContractType.Text, "\ud800"), ((ContractType)9, "") })
            Assert.Throws<FormatException>(() => ContractValue.Parse(type, written));
        // The same written form in another type is another value.
        Assert.NotEqual(ContractValue.Text("1").Sha256(), ContractValue.Integer(1).Sha256());
        Assert.NotEqual(ContractValue.Integer(1).Sha256(), ContractValue.Tokens([1]).Sha256());
    }

    // Changing how contracts or records are hashed would orphan the ones that exist, so it needs a new format name.
    [Fact]
    public void Hashes_stay_the_same()
    {
        PlanContract fixedModel = WithTool(Draft with { Model = new ContractModel([.. Enumerable.Range(0, 32).Select(i => (byte)i)], 8) });
        Assert.Equal("ad560a62cb9eb69390b6be4bb40d27b9f90772dc264e0978c74d3dfae84eb740", ContractFormat.HashHex(fixedModel));
        var run = new ContractRun(ContractFormat.Hash(fixedModel), [ContractValue.Text("c-17").Sha256()],
            [new("find", ContractValue.Text("a record").Sha256(), 1_500), new("draft", ContractValue.Tokens([4]).Sha256(), 0, new byte[32])]);
        Assert.Equal("21c3d3914e5bc693d1355cf7a111bc42518b8843385644a2b73ac1c7fac1a1c3", ContractRunFormat.HashHex(run));
    }

    [Fact]
    public void Contract_files_round_trip_and_reject_changes()
    {
        string json = ContractFile.Write(Reply);
        Assert.Equal(ContractFormat.HashHex(Reply), ContractFormat.HashHex(ContractFile.Read(json)));
        Assert.Equal(json, ContractFile.Write(ContractFile.Read(json)));

        void Bad(string from, string to)
        {
            Assert.Contains(from, json);
            int at = json.IndexOf(from, StringComparison.Ordinal);
            Assert.Throws<InvalidDataException>(() => ContractFile.Read(json[..at] + to + json[(at + from.Length)..]));
        }
        Bad("\"max_cost_microusd\": 20000", "\"max_cost_microusd\": 20001");
        Bad("\"max_cost_microusd\": 20000,", "");
        Bad("\"max_cost_microusd\": 20000", "\"max_cost_microusd\": 1, \"max_cost_microusd\": 20000");
        Bad("\"max_sent\": \"internal\"", "\"max_sent\": \"Internal\"");
        Bad("\"max_sent\"", "\"note\": 1, \"max_sent\"");
        Bad("\"read\"", "\"read\", \"read\"");
        Bad("\"read\"", "\"delete\"");
        Bad("\"read\"", "null");
        Bad("\"input\": \"customer\"", "\"input\": \"customer\", \"step\": \"find\"");
        Bad("\"input\": \"customer\"", "\"input\": null");
        Bad("ops@example.com", "eve@example.com");
        Bad("ops@example.com", "\\ud800");
        Bad(ContractFormat.Format, "dotproof-contract/2");
        Bad("\"name\": \"reply\"", "\"name\": \"re\\u202eply\"");
        foreach (string text in new[] { "", "null", "[]", "{}", "{" }) Assert.Throws<InvalidDataException>(() => ContractFile.Read(text));
    }

    [Fact]
    public void Run_files_reject_changes()
    {
        string json = ContractFile.WriteRun(Key.Seal(RunReply().Run));
        foreach ((string from, string to) in new[]
        {
            ("\"cost_microusd\": 1500", "\"cost_microusd\": 1400"), ("\"cost_microusd\": 1500", "\"cost_microusd\": null"), ("\"step\": \"find\"", "\"step\": \"other\""),
            ("\"step\": \"find\"", "\"step\": null"), ("\"receipt_head\": \"", "\"receipt_head\": \"0"), (ContractRunFormat.Format, "dotproof-contract-run/2"),
            ("\"key_id\": \"", "\"key_id\": \"0"), ("\"ed25519_public_key\": \"", "\"ed25519_public_key\": \"AAAA"),
        })
        {
            Assert.Contains(from, json);
            Assert.Throws<InvalidDataException>(() => ContractFile.ReadRun(json.Replace(from, to)));
        }
        foreach (string text in new[] { "", "null", "[]", "{}" }) Assert.Throws<InvalidDataException>(() => ContractFile.ReadRun(text));
    }

    /// <summary>A contract, a run of it and the run's receipt, for the command-line tests.</summary>
    internal static (PlanContract Contract, SealedContractRun Run, SealedReceipt Receipt) Example(ReceiptSigningKey key)
    {
        (ContractRun run, SealedReceipt receipt) = RunReply();
        return (Reply, key.Seal(run), key.Seal(receipt.Chain));
    }
}
