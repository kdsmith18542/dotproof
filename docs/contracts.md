# Contracts

A contract is a plan of tool calls and the policy it must keep to: what it may cost, which effects its tools may have, and how sensitive the data that leaves the machine may be. The plan is checked before it runs. A run then leaves a signed record that names the contract, and each call of a DotProof model has a [receipt](receipts.md) that anyone can replay.

```text
F# plan ──compile──▶ contract ──run──▶ signed record + receipts ──▶ verifier
             │                                                          │
             └───────────── the same check of plan and policy ──────────┘
```

Contracts are written in F# with the [DotProof.Contracts](../src/DotProof.Contracts/README.md) package, whose README has a complete example. The files it writes are read and checked by the DotProof package and by [`dotproof`](command-line.md#check-contract), which don't need F#.

## Tools

| A tool declares | Meaning |
| --- | --- |
| Parameters and result | a name and type for each: `text`, `integer`, `boolean` or `tokens` |
| Result's sensitivity | `public`, `internal`, `personal` or `secret`, from least to most |
| Effects | `read` and `write` for state on this machine, `send` for passing its arguments off the machine, `declassify` for giving a result that is less sensitive than its arguments |
| Cost limit | the most one call may cost, in millionths of a US dollar |
| Call limit | the most steps that may call it |

Any web request sends its arguments, even if it only fetches a page.

## What is checked, and when

| When | Checked |
| --- | --- |
| F# compiles your code | each argument has the type that the tool takes, including types you define; costs are amounts of money |
| `Contract.compile`, before anything runs | the policy, for every possible run |
| While it runs | each result's type, each call's cost, and that a model call used the contract's model and prompt |
| `dotproof verify-run`, by someone else | the signature, the policy again, the order and cost of the calls, and the model calls' receipts |

A plan has no branches, and its loops go over lists that are known when it is compiled. Following each value through the steps once therefore covers every run:

- A result is at least as sensitive as each argument and as the tool says. A tool with `declassify` is the exception: its result is as sensitive as it says.
- A step that calls a tool with `send` is refused if one of its arguments is more sensitive than the policy's `max_sent`.
- The cost limits of all steps together must be within the policy's.
- Constants are written in the contract, so they count as public. Don't put secrets in them.

The policy has to allow `declassify` like any other effect. `check-contract` lists the steps that use it, because the check relies on them.

## Model steps

`Tool.model` declares a DotProof model as a tool. It takes the prompt's tokens and gives the tokens it generates, and it names the integer model's hash and a token limit.

```fsharp
let story = Tool.model "story" model.QuantizedSha256 64

// In the plan:       let! draft = Plan.call "draft" story prompt
// Among the handlers:
Handler.model story (fun prompt ->
    let chain = Recorder.Record(model, prompt, 64)
    chains.Add chain
    chain)
```

Seal and keep the chains, because a verifier needs them as receipts. For a model step, the verifier checks that the receipt is for the contract's model, that its prompt is exactly what the contract passes to the step, and that its tokens are what the next steps got.

Text has to become tokens in a tool of its own. That tool is trusted like any other.

## Verifying a run

```sh
# Is the plan itself acceptable, and what can it do?
dotproof check-contract reply.contract.json

# Did this run keep to it?
dotproof verify-run --trust keys/public-key.json --contract reply.contract.json \
  --receipts draft.receipt.json reply.run.json

# Did the model really produce these tokens?
dotproof verify --trust keys/public-key.json --model-dir models draft.receipt.json
```

Use a contract you have read and accepted, not one that arrives with the record. A contract isn't signed by itself.

## What a record doesn't show

- **That a tool was called, or what it did.** Effects, results and costs of tools other than models are the signer's word.
- **That a declaration is true.** A tool that sends data without declaring `send` passes every check.
- **What went wrong.** A run that stopped early has fewer calls than the contract has steps. The call that failed isn't in it, even if it had an effect or a cost.
- **The values.** The record holds hashes of inputs and results. Someone who can guess a short or predictable value, such as a customer number, can confirm it from the hash. Receipts of model steps hold their tokens in the clear.
- **When it ran, or that it is the only run.** You can [timestamp](receipts.md#timestamps) the record's file.

## Why it is built this way

- **F# is only for writing contracts.** .NET can't serialize F# unions in ahead-of-time compiled programs, so contracts are plain C# records with generated serializers. It is a separate package, so DotProof itself doesn't need FSharp.Core.
- **One checker.** The F# compiler and the verifier run the same C# code, so they can't disagree, and a verifier doesn't have to trust whoever compiled the contract.
- **Receipts don't change.** A record points to receipts, as [links](receipts.md#links) do. Existing receipts and their hashes stay valid.
- **Arguments aren't recorded.** The contract says where each one comes from, so a record can't describe a run that passed something else.

[File and hash formats](formats.md#contracts-and-runs) describes the files.
