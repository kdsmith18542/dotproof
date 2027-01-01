# DotProof

Run a small language model and get a signed receipt that anyone can check by running it again.

DotProof runs Llama-type models and Qwen3 with integer arithmetic only, so every CPU gives exactly the same bits. A receipt records each step of a run. Someone with the same model files can recompute it on a different machine, and any difference means the receipt is wrong.

## Install

```sh
dotnet add package DotProof --prerelease
```

## Record and verify

This example uses [stories260K](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K), a 1 MB model. Download `stories260K.bin` and `tok512.bin` first.

```csharp
using DotProof.Model;
using DotProof.Receipts;

byte[] modelFile = File.ReadAllBytes("stories260K.bin");
byte[] tokenizerFile = File.ReadAllBytes("tok512.bin");
ReceiptModel model = ReceiptModel.FromFiles(modelFile, tokenizerFile);
Tokenizer tokenizer = Tokenizer.Parse(tokenizerFile, model.Model.Config.VocabSize);

// Run the model and sign what it did.
ReceiptSigningKey key = ReceiptSigningKey.Generate();
int[] prompt = tokenizer.Encode("Once upon a time");
SealedReceipt receipt = key.Seal(Recorder.Record(model, prompt, maxNewTokens: 64));
File.WriteAllText("story.receipt.json", ReceiptFile.Write(receipt));

// Check it: the signatures first, then every step, by running the model again.
SealedReceipt read = ReceiptFile.Read(File.ReadAllText("story.receipt.json"));
VerifyResult result = Verifier.Verify(read, new VerifyOptions([key.PublicKey], model));
Console.WriteLine(result.Passed ? "Verified" : result.FirstFailure!.Detail);
```

A real verifier gets the signer's public key separately, and trusts only that key. `ReceiptFile.WritePublicKey` and `ReadPublicKey` save and load it.

## What is in the package

| Namespace | What it does |
| --- | --- |
| `DotProof.Kernels` | integer matrix multiply, attention, softmax and the other operations, with fast paths for x64 and Arm64 |
| `DotProof.Model` | loads llama2.c weights, and Llama and Qwen3 weights from Hugging Face, runs them, and plans memory use |
| `DotProof.Receipts` | records, signs and verifies receipts for runs and for search vectors, model manifests, key rotations and revocations; checks contracts and their runs |

Receipts are signed with both ML-DSA-65 (post-quantum) and Ed25519, and both signatures must be valid.

## Limits

- This is a preview, so the API may change.
- The package supports .NET 10 and .NET 11. On .NET 10, CPUs with AVX-512 VNNI use a slower path. The results are the same.
- A receipt shows what the model computed for a prompt. It doesn't show who wrote the prompt.
- Signatures alone show who vouched for a run. Only running the model again shows that it is true.
- `ReceiptFile.WriteSigningKey` saves a signing key as plain text unless you give it a password.

The [repository](https://github.com/kdsmith18542/dotproof) has the full documentation, and the tests. The [DotProof.Tool](https://www.nuget.org/packages/DotProof.Tool) package has `dotproof`, a command-line tool that does the same without writing code. Apache License 2.0.
