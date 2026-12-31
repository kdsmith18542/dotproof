# DotProof.Contracts

Typed contracts for AI agents, in F#. Declare what each tool takes, gives, does and may cost, then write a plan that calls them. The plan is checked before it runs, and a run leaves a signed record.

```sh
dotnet add package DotProof.Contracts --prerelease
```

It works with .NET 10 and .NET 11, and brings the [DotProof](https://www.nuget.org/packages/DotProof) package with it.

```fsharp
open DotProof.Contracts
open DotProof.Receipts

// Types of your own keep one kind of text from being passed as another.
type CustomerId = CustomerId of string
let customerId = Kind.text |> Kind.map CustomerId (fun (CustomerId id) -> id)

let lookup =
    Tool.define "crm.lookup" (Params.one (param "customer" customerId)) Kind.text Sensitivity.Personal
    |> Tool.reads
    |> Tool.costs (usd 0.002m)

let redact =
    Tool.define "redact" (Params.one (param "text" Kind.text)) Kind.text Sensitivity.Internal
    |> Tool.declassifies

let post =
    Tool.define "ticket.post" (Params.one (param "body" Kind.text)) Kind.boolean Sensitivity.Public
    |> Tool.sends
    |> Tool.costs (usd 0.01m)

let customer = Input.define "customer" customerId Sensitivity.Personal

let policy =
    { MaxCost = usd 0.05m
      MaxSent = Sensitivity.Internal
      Allowed = [ ToolEffects.Read; ToolEffects.Send; ToolEffects.Declassify ] }

let contract =
    plan {
        let! who = Plan.input customer
        let! record = Plan.call "find" lookup who
        let! summary = Plan.call "clean" redact record
        let! _ = Plan.call "post" post summary
        return ()
    }
    |> Contract.compile "report" policy
```

`contract` is `Ok` here. Post `record` instead of `summary`, and it is an `Error`:

```text
step post sends body, which is personal; the policy lets nothing above internal leave
```

Passing `record` to `lookup` is caught even earlier: it is a `string`, not a `CustomerId`, so the F# compiler refuses it.

## Run a plan

Give each tool a handler, which returns the result and what the call cost:

```fsharp
let run (contract: PlanContract) (key: ReceiptSigningKey) =
    task {
        let! result =
            Run.start contract [ Input.value customer (CustomerId "c-17") ] [
                Handler.on lookup (fun (CustomerId id) -> $"Record of {id}", usd 0.001m)
                Handler.on redact (fun text -> text.Replace("c-17", "***"), usd 0m)
                Handler.on post (fun body -> true, usd 0.01m)
            ]

        System.IO.File.WriteAllText("report.contract.json", ContractFile.Write contract)
        System.IO.File.WriteAllText("report.run.json", ContractFile.WriteRun(key.Seal result.Run))
    }
```

Use `Handler.onTask` for a tool that waits for something. A tool that charges more than its contract allows ends the run with an exception and without a record.

`dotproof check-contract` and `dotproof verify-run`, from the DotProof.Tool package, check the two files. So does the DotProof package, from C#.

## What it doesn't do

- It trusts what you declare. If a tool sends data but isn't marked with `Tool.sends`, nothing notices.
- A signed record is the signer's word about what the tools did. Only the calls of a DotProof model (`Tool.model`) can be checked by running them again.
- Plans have no branches. Every step runs in order, until the end or until a tool fails.

This is a preview, so the API may change. The [documentation](https://github.com/kdsmith18542/dotproof/blob/main/docs/contracts.md) covers the rules, model steps and file formats. Apache License 2.0.
