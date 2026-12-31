namespace DotProof.Contracts

open System
open System.Collections.Generic
open System.Threading.Tasks
open DotProof.Receipts

/// What carries out the calls of one tool.
[<NoComparison; NoEquality>]
type Handler =
    internal
        { Handles: ContractTool
          Handle: ContractSession -> Task }

[<RequireQualifiedAccess>]
module Handler =

    let private values (tool: Tool<'Refs, 'Values, 'Out>) (session: ContractSession) = tool.Params.Values(List.ofSeq session.Arguments)

    /// Carries out a tool's calls with a function that gives the result and what the call cost.
    let onTask (tool: Tool<'Refs, 'Values, 'Out>) (f: 'Values -> Task<'Out * int64<microusd>>) : Handler =
        if not (isNull tool.Definition.Model) then
            invalidArg (nameof tool) $"{tool.Definition.Name} is a model; use Handler.model, which keeps the receipt."

        { Handles = tool.Definition
          Handle =
            fun session ->
                task {
                    let! output, cost = f (values tool session)
                    session.Complete(tool.Output.Encode output, int64 cost)
                } }

    /// As `onTask`, for a function that doesn't wait for anything.
    let on (tool: Tool<'Refs, 'Values, 'Out>) (f: 'Values -> 'Out * int64<microusd>) : Handler = onTask tool (f >> Task.FromResult)

    /// Carries out a model tool's calls. The function gets the prompt's tokens, records the run with `Recorder.Record` and
    /// gives its chain. Keep the chain: a verifier needs its sealed receipt.
    let model (tool: Tool<Ref<int[]>, int[], int[]>) (f: int[] -> ReceiptChain) : Handler =
        if isNull tool.Definition.Model then
            invalidArg (nameof tool) $"{tool.Definition.Name} is not a model; use Handler.on."

        { Handles = tool.Definition
          Handle =
            fun session ->
                session.Complete(f (values tool session))
                Task.CompletedTask }

/// How a run ended.
[<NoComparison; NoEquality>]
type RunResult =
    { /// The calls that were completed, ready to be sealed with `ReceiptSigningKey.Seal`.
      Run: ContractRun
      /// What a tool threw, if that stopped the run. `Run` then leaves that last call out, whatever it did before it failed.
      Failure: exn option }

[<RequireQualifiedAccess>]
module Run =

    /// Makes the contract's calls in order. Throws `ArgumentException` before the first call if an input or a handler is
    /// missing or doesn't fit, and `ContractViolationException` if a tool costs more than its contract says or a model's
    /// run is not the one the contract calls for; such a run has no record.
    let start (contract: PlanContract) (inputs: KeyValuePair<string, ContractValue> list) (handlers: Handler list) : Task<RunResult> =
        let given = Dictionary<string, ContractValue>()

        for i in inputs do
            if not (given.TryAdd(i.Key, i.Value)) then
                invalidArg (nameof inputs) $"Input {i.Key} is given twice."

        let session = ContractSession(contract, given)
        let byName = Dictionary<string, Handler>()

        for h in handlers do
            if not (byName.TryAdd(h.Handles.Name, h)) then
                invalidArg (nameof handlers) $"Tool {h.Handles.Name} has two handlers."

        for name in contract.Steps |> Seq.map _.Tool |> Seq.distinct do
            match byName.TryGetValue name with
            | false, _ -> invalidArg (nameof handlers) $"Tool {name} has no handler."
            | true, h ->
                if not (Definitions.same h.Handles (contract.Tools |> Seq.find (fun t -> t.Name = name))) then
                    invalidArg (nameof handlers) $"Tool {name}'s handler is for a tool that is declared differently."

        task {
            let mutable failure = None

            for step in contract.Steps do
                if failure.IsNone then
                    try
                        do! byName[step.Tool].Handle session
                    with e when not (e :? ContractViolationException) ->
                        failure <- Some e

            return { Run = session.Record(); Failure = failure }
        }
