// Records and verifies a receipt with the installed DotProof package. Exits with 1 if anything is wrong.
//
//   dotnet run -c Release --project tests/DotProof.PackageTest -- [RECEIPT PUBLIC-KEY]
//
// With a receipt and its public key, also checks that this package accepts a receipt made earlier.

using DotProof.Kernels;
using DotProof.Model;
using DotProof.Model.Conformance;
using DotProof.Receipts;

bool ok = true;
void Check(string what, bool passed)
{
    Console.WriteLine($"{(passed ? "ok  " : "FAIL")} {what}");
    ok &= passed;
}

byte[] modelFile = SyntheticModel.ModelFile(seed: 1), tokenizerFile = SyntheticModel.TokenizerFile();
ReceiptModel model = ReceiptModel.FromFiles(modelFile, tokenizerFile);
int[] prompt = Tokenizer.Parse(tokenizerFile, SyntheticModel.Vocab).Encode("Once upon a time");
ReceiptSigningKey key = ReceiptSigningKey.Generate(), stranger = ReceiptSigningKey.Generate();

ReceiptChain chain = Recorder.Record(model, prompt, maxNewTokens: 24);
foreach (IsaPath path in Int8MatMul.SupportedPaths())
    Check($"{path} records the same receipt", Recorder.Record(model, prompt, maxNewTokens: 24, path: path).HeadHash().SequenceEqual(chain.HeadHash()));

SealedReceipt receipt = ReceiptFile.Read(ReceiptFile.Write(key.Seal(chain)));
Check("the receipt verifies with a full replay", Verifier.Verify(receipt, new VerifyOptions([key.PublicKey], model)).Passed);
Check("it is refused under a stranger's key", !Verifier.Verify(receipt, new VerifyOptions([stranger.PublicKey], model)).Passed);

// A false token, signed with the trusted key: only the replay can tell.
ReceiptStep last = chain.Steps[^1];
SealedReceipt lie = key.Seal(chain with { Steps = [.. chain.Steps.SkipLast(1), last with { Token = last.Token == 300 ? 301 : 300 }] });
Check("a false step passes the signature checks", Verifier.Verify(lie, new VerifyOptions([key.PublicKey], Replay: ReplayMode.None)).Passed);
Check("a false step is caught by the replay", !Verifier.Verify(lie, new VerifyOptions([key.PublicKey], model)).Passed);

if (args is [string receiptFile, string publicKeyFile])
{
    ReceiptPublicKey trusted = ReceiptFile.ReadPublicKey(File.ReadAllText(publicKeyFile));
    SealedReceipt earlier = ReceiptFile.Read(File.ReadAllText(receiptFile));
    Check("a receipt made earlier has valid signatures", Verifier.Verify(earlier, new VerifyOptions([trusted], Replay: ReplayMode.None)).Passed);
}

return ok ? 0 : 1;
