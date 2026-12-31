using DotProof.Receipts;

namespace DotProof.Tools;

internal sealed partial class Commands
{
    private int CheckContract()
    {
        if (_options.Files.Count == 0) throw new ArgumentException("check-contract needs at least one contract file.");
        int failed = 0;
        foreach (string file in _options.Files)
        {
            PlanContract contract = ReadFile(file, ContractFile.Read);
            ContractReport report = ContractCheck.Check(contract);
            if (!report.Accepted)
            {
                failed++;
                _out.WriteLine($"FAIL {file}: {contract.Name}");
                foreach (string problem in report.Problems) _out.WriteLine($"  {problem}");
                continue;
            }
            _out.WriteLine($"PASS {file}: {contract.Name}, {contract.Steps.Count} step(s)");
            _out.WriteLine($"  costs at most {ContractFormat.Dollars(report.MaxCostMicroUsd)} (limit {ContractFormat.Dollars(contract.Policy.MaxCostMicroUsd)})");
            _out.WriteLine(report.Sent is { } sent
                ? $"  sends data up to {ContractFormat.SensitivityName(sent)} (limit {ContractFormat.SensitivityName(contract.Policy.MaxSent)})"
                : "  sends nothing");
            string[] declassifiers = [.. contract.Steps.Where(s => contract.Tools.First(t => t.Name == s.Tool).Effects.HasFlag(ToolEffects.Declassify)).Select(s => s.Id)];
            if (declassifiers.Length > 0) _out.WriteLine($"  trusts these steps to lower sensitivity: {string.Join(", ", declassifiers)}");
            _out.WriteLine($"  hash {ContractFormat.HashHex(contract)}");
            if (_options.Has("--verbose"))
                foreach (ContractStep s in contract.Steps) _out.WriteLine($"  step {s.Id}: {s.Tool}, result {ContractFormat.SensitivityName(report.StepSensitivity[s.Id])}");
        }
        return failed > 0 ? 1 : 0;
    }

    private int VerifyRun()
    {
        if (_options.Files is not [string file]) throw new ArgumentException("verify-run needs exactly one run record.");
        Need("--trust", "the public key you trust");
        PlanContract contract = ReadFile(Need("--contract", "the contract you expect"), ContractFile.Read);
        IReadOnlyList<ReceiptPublicKey> trusted = ResolveTrust(TrustedKey());
        var receipts = _options.List("--receipts").Select(f => ReadFile(f, ReceiptFile.Read)).ToList();
        VerifyResult result;
        SealedContractRun? run = null;
        string text = File.ReadAllText(file);
        try
        {
            run = ContractFile.ReadRun(text);
            result = ContractRunVerifier.Verify(run, contract, receipts, trusted);
        }
        catch (Exception e) when (IsBadContent(e)) { result = Failed("read", e.Message); }
        Report(file, result);
        if (!result.Passed) return 1;
        int calls = run!.Run.Calls.Count, steps = contract.Steps.Count;
        _out.WriteLine(calls == steps ? $"The run made all {steps} call(s) of {contract.Name}." : $"The run stopped after {calls} of {steps} call(s) of {contract.Name}.");
        if (receipts.Count > 0) _out.WriteLine($"{receipts.Count} model call(s) have valid receipts. No model was run: check them with dotproof verify.");
        return 0;
    }
}
