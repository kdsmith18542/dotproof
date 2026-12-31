/// The F# library: that a plan compiles to the contract it describes, that a plan which breaks its policy doesn't compile,
/// and that a run gives a record which verifies.
module DotProof.Contracts.Tests.ContractLibraryTests

open System
open System.Threading.Tasks
open DotProof.Contracts
open DotProof.Receipts
open DotProof.Receipts.Conformance
open Xunit

type CustomerId = CustomerId of string
type EmailAddress = EmailAddress of string

let private customerId = Kind.text |> Kind.map CustomerId (fun (CustomerId id) -> id)
let private email = Kind.text |> Kind.map EmailAddress (fun (EmailAddress a) -> a)

let private customer = Input.define "customer" customerId Sensitivity.Personal

let private lookup =
    Tool.define "crm.lookup" (Params.one (param "customer" customerId)) Kind.text Sensitivity.Personal
    |> Tool.reads
    |> Tool.costs (usd 0.002m)

let private redact =
    Tool.define "redact" (Params.one (param "text" Kind.text)) Kind.text Sensitivity.Internal
    |> Tool.declassifies

let private send =
    Tool.define "email.send" (Params.two (param "to" email) (param "body" Kind.text)) Kind.boolean Sensitivity.Public
    |> Tool.sends
    |> Tool.costs (usd 0.01m)

let private support = Ref.constant email (EmailAddress "support@example.com")

let private policy =
    { MaxCost = usd 0.02m
      MaxSent = Sensitivity.Internal
      Allowed = [ ToolEffects.Read; ToolEffects.Send; ToolEffects.Declassify ] }

let private report =
    plan {
        let! who = Plan.input customer
        let! record = Plan.call "find" lookup who
        let! summary = Plan.call "clean" redact record
        let! _ = Plan.call "notify" send (support, summary)
        return ()
    }

let private accepted =
    function
    | Ok contract -> contract
    | Error(problems: string list) -> failwith (String.Join("; ", problems))

let private refused (text: string) result =
    match result with
    | Ok _ -> failwith $"Compiled, but expected: {text}"
    | Error(problems: string list) -> Assert.Contains(problems, fun p -> p.Contains(text, StringComparison.Ordinal))

let private handlers =
    [ Handler.on lookup (fun (CustomerId id) -> $"record of {id}", usd 0.001m)
      Handler.on redact (fun text -> text.Replace("c-17", "***"), usd 0m)
      Handler.onTask send (fun (EmailAddress _, body) ->
          task {
              do! Task.Yield()
              return body = "record of ***", usd 0.01m
          }) ]

[<Fact>]
let ``A plan compiles to the contract it describes`` () =
    let contract = report |> Contract.compile "report" policy |> accepted
    Assert.Equal<string>([ "crm.lookup"; "redact"; "email.send" ], contract.Tools |> Seq.map _.Name)
    Assert.Equal<string>([ "find"; "clean"; "notify" ], contract.Steps |> Seq.map _.Id)
    let check = ContractCheck.Check contract
    Assert.Equal(12_000L, check.MaxCostMicroUsd)
    Assert.Equal(Nullable Sensitivity.Internal, check.Sent)
    // Compiling again gives the same contract, and so does a round trip through its file.
    let hash = ContractFormat.HashHex contract
    Assert.Equal(hash, report |> Contract.compile "report" policy |> accepted |> ContractFormat.HashHex)
    Assert.Equal(hash, ContractFile.Write contract |> ContractFile.Read |> ContractFormat.HashHex)

[<Fact>]
let ``A plan that breaks its policy does not compile`` () =
    let leak =
        plan {
            let! who = Plan.input customer
            let! record = Plan.call "find" lookup who
            let! _ = Plan.call "notify" send (support, record)
            return ()
        }

    leak |> Contract.compile "leak" policy |> refused "step notify sends body, which is personal; the policy lets nothing above internal leave"
    report |> Contract.compile "report" { policy with MaxCost = usd 0.011999m } |> refused "the plan can cost $0.012; the policy's limit is $0.011999"
    report |> Contract.compile "report" { policy with Allowed = [ ToolEffects.Read; ToolEffects.Send ] } |> refused "whose effects the policy doesn't allow: declassify"

[<Fact>]
let ``A loop over a known list counts every step`` () =
    let notifyAll (addresses: string list) =
        plan {
            for i, a in List.indexed addresses do
                let! _ = Plan.call $"notify-{i}" (send |> Tool.calls 2) (Ref.constant email (EmailAddress a), Ref.constant Kind.text "hello")
                ()
        }

    let two = notifyAll [ "a@example.com"; "b@example.com" ] |> Contract.compile "all" policy |> accepted
    Assert.Equal(20_000L, ContractCheck.Check(two).MaxCostMicroUsd)

    let three = notifyAll [ "a@example.com"; "b@example.com"; "c@example.com" ] |> Contract.compile "all" policy
    three |> refused "calls email.send once more than its limit of 2"
    three |> refused "the plan can cost $0.03"

[<Fact>]
let ``Names that mean two things are refused`` () =
    let cheap = lookup |> Tool.costs 0L<microusd>
    let other = Input.define "customer" customerId Sensitivity.Public

    plan {
        let! a = Plan.input customer
        let! b = Plan.input other
        let! _ = Plan.call "one" lookup a
        let! _ = Plan.call "two" cheap b
        return ()
    }
    |> Contract.compile "names" policy
    |> fun result ->
        result |> refused "two different tools named crm.lookup"
        result |> refused "two different inputs named customer"

[<Fact>]
let ``A value of another plan is refused`` () =
    let mutable stolen = None

    plan {
        let! a = Plan.input customer
        stolen <- Some a
        let! _ = Plan.call "one" lookup a
        return ()
    }
    |> Contract.compile "first" policy
    |> accepted
    |> ignore

    plan {
        let! _ = Plan.input customer
        let! _ = Plan.call "one" lookup stolen.Value
        return ()
    }
    |> Contract.compile "second" policy
    |> refused "step one uses a value of another plan"

[<Fact>]
let ``A run gives a record that verifies`` () =
    task {
        let contract = report |> Contract.compile "report" policy |> accepted
        let! result = Run.start contract [ Input.value customer (CustomerId "c-17") ] handlers
        Assert.Equal(None, result.Failure)
        Assert.Equal<int64>([ 1_000L; 0L; 10_000L ], result.Run.Calls |> Seq.map _.CostMicroUsd)
        // The last tool got what the plan passes to it.
        Assert.Equal<byte>(ContractValue.Boolean(true).Sha256(), result.Run.Calls[2].OutputSha256)
        let key = ReceiptSigningKey.Generate()
        Assert.True(ContractRunVerifier.Verify(key.Seal result.Run, contract, [||], [| key.PublicKey |]).Passed)
    }

[<Fact>]
let ``A tool that fails stops the run and one that breaks the contract leaves no record`` () =
    task {
        let contract = report |> Contract.compile "report" policy |> accepted
        let inputs = [ Input.value customer (CustomerId "c-17") ]
        let replace (h: Handler) = h :: (handlers |> List.filter (fun x -> x.Handles.Name <> h.Handles.Name))

        let! stopped = Run.start contract inputs (replace (Handler.on redact (fun _ -> failwith "no redactor")))
        Assert.Equal("no redactor", stopped.Failure.Value.Message)
        Assert.Equal<string>([ "find" ], stopped.Run.Calls |> Seq.map _.Step)

        let dear = replace (Handler.on lookup (fun _ -> "", usd 0.003m))
        let! e = Assert.ThrowsAsync<ContractViolationException>(fun () -> Run.start contract inputs dear)
        Assert.Contains("crm.lookup cost $0.003, over its limit of $0.002", e.Message)
    }

[<Fact>]
let ``Inputs and handlers must fit before the first call`` () =
    task {
        let contract = report |> Contract.compile "report" policy |> accepted
        let input = Input.value customer (CustomerId "c-17")
        let never = Handler.on lookup (fun _ -> failwith "called")
        let rest = handlers.Tail

        let fails (text: string) inputs handlers =
            let e = Assert.Throws<ArgumentException>(fun () -> Run.start contract inputs handlers |> ignore)
            Assert.Contains(text, e.Message)

        fails "Input customer is missing" [] (never :: rest)
        fails "Input customer is given twice" [ input; input ] (never :: rest)
        fails "Tool crm.lookup has no handler" [ input ] rest
        fails "Tool crm.lookup has two handlers" [ input ] (never :: handlers)
        fails "declared differently" [ input ] (Handler.on (lookup |> Tool.costs (usd 1m)) (fun _ -> failwith "called") :: rest)
    }

[<Fact>]
let ``A model step leaves a receipt that can be replayed`` () =
    task {
        let model = Gate3Check.Synthetic
        let story = Tool.model "story" model.QuantizedSha256 8
        let prompt = Input.define "prompt" Kind.tokens Sensitivity.Public

        let contract =
            plan {
                let! p = Plan.input prompt
                let! first = Plan.call "draft" story p
                return first
            }
            |> Contract.compile "story" policy
            |> accepted

        let mutable chains = []

        let run (tokens: int[]) =
            let chain = Recorder.Record(model, tokens, 8)
            chains <- chain :: chains
            chain

        let! result = Run.start contract [ Input.value prompt [| 1; 5; 77 |] ] [ Handler.model story run ]
        let key = ReceiptSigningKey.Generate()
        let receipts = chains |> List.map key.Seal |> List.toArray
        Assert.True(ContractRunVerifier.Verify(key.Seal result.Run, contract, receipts, [| key.PublicKey |]).Passed)
        Assert.True(Verifier.Verify(receipts[0], VerifyOptions([| key.PublicKey |], model)).Passed)
        Assert.Throws<ArgumentException>(fun () -> Handler.on story (fun t -> t, usd 0m) |> ignore) |> ignore
    }

[<Fact>]
let ``Amounts are exact`` () =
    Assert.Equal(1L<microusd>, usd 0.000001m)
    Assert.Equal(2_000_000L<microusd>, usd 2m)
    Assert.Throws<ArgumentException>(fun () -> usd 0.0000001m |> ignore) |> ignore
