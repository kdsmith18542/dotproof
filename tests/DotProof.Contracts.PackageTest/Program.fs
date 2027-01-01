/// Compiles, runs and verifies a contract with the installed DotProof.Contracts package. Exits with 1 if anything is wrong.
///
///   dotnet run -c Release --project tests/DotProof.Contracts.PackageTest
module DotProof.Contracts.PackageTest

open DotProof.Contracts
open DotProof.Model.Conformance
open DotProof.Receipts

let mutable private ok = true

let private check (what: string) (passed: bool) =
    printfn "%s %s" (if passed then "ok  " else "FAIL") what
    ok <- ok && passed

type CustomerId = CustomerId of string

let private customerId = Kind.text |> Kind.map CustomerId (fun (CustomerId id) -> id)
let private customer = Input.define "customer" customerId Sensitivity.Personal

let private lookup =
    Tool.define "crm.lookup" (Params.one (param "customer" customerId)) Kind.tokens Sensitivity.Personal
    |> Tool.reads
    |> Tool.costs (usd 0.002m)

let private review =
    Tool.define "review" (Params.one (param "draft" Kind.tokens)) Kind.text Sensitivity.Internal
    |> Tool.declassifies

let private post =
    Tool.define "ticket.post" (Params.one (param "body" Kind.text)) Kind.boolean Sensitivity.Public
    |> Tool.sends
    |> Tool.costs (usd 0.01m)

let private policy =
    { MaxCost = usd 0.05m
      MaxSent = Sensitivity.Internal
      Allowed = [ ToolEffects.Read; ToolEffects.Send; ToolEffects.Declassify ] }

[<EntryPoint>]
let main _ =
    let model = ReceiptModel.FromFiles(SyntheticModel.ModelFile 1UL, SyntheticModel.TokenizerFile())
    let draft = Tool.model "draft" model.QuantizedSha256 8

    let report =
        plan {
            let! who = Plan.input customer
            let! prompt = Plan.call "find" lookup who
            let! text = Plan.call "draft" draft prompt
            let! reviewed = Plan.call "review" review text
            let! _ = Plan.call "post" post reviewed
            return ()
        }

    match report |> Contract.compile "report" { policy with MaxCost = usd 0.001m } with
    | Ok _ -> check "a plan over its budget is refused" false
    | Error problems -> check "a plan over its budget is refused" (problems |> List.exists _.Contains("the policy's limit"))

    match report |> Contract.compile "report" policy with
    | Error problems -> check $"the plan compiles: {problems}" false
    | Ok compiled ->
        let mutable chains = []

        let result =
            Run.start compiled [ Input.value customer (CustomerId "c-17") ] [
                Handler.on lookup (fun (CustomerId _) -> [| 1; 5; 77 |], usd 0.001m)
                Handler.model draft (fun prompt ->
                    let chain = Recorder.Record(model, prompt, 8)
                    chains <- chain :: chains
                    chain)
                Handler.on review (fun _ -> "approved", usd 0m)
                Handler.on post (fun body -> (body = "approved"), usd 0.01m)
            ]
            |> _.GetAwaiter().GetResult()

        check "the run finishes" result.Failure.IsNone
        let key, stranger = ReceiptSigningKey.Generate(), ReceiptSigningKey.Generate()

        // Through the files, as someone else would get them.
        let contract = ContractFile.Read(ContractFile.Write compiled)
        let run = ContractFile.ReadRun(ContractFile.WriteRun(key.Seal result.Run))
        let receipts = [| for c in chains -> ReceiptFile.Read(ReceiptFile.Write(key.Seal(c: ReceiptChain))) |]
        let verify (trusted: ReceiptSigningKey) receipts = ContractRunVerifier.Verify(run, contract, receipts, [| trusted.PublicKey |]).Passed
        check "the record verifies" (verify key receipts)
        check "it is refused under a stranger's key" (not (verify stranger receipts))
        check "it is refused without the model's receipt" (not (verify key [||]))
        check "the model's receipt verifies with a full replay" (Verifier.Verify(receipts[0], VerifyOptions([| key.PublicKey |], model)).Passed)

    if ok then 0 else 1
