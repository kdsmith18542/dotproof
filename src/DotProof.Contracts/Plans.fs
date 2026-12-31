namespace DotProof.Contracts

open System.Collections.Generic
open DotProof.Receipts

/// A value the plan is given when it runs.
[<NoComparison; NoEquality>]
type Input<'T> =
    internal
        { Declaration: ContractInput
          InputKind: Kind<'T> }

/// What a plan may do at most.
type Policy =
    { /// The most the whole plan may cost.
      MaxCost: int64<microusd>
      /// The most sensitive data that may reach a tool that sends.
      MaxSent: Sensitivity
      /// The effects its tools may have.
      Allowed: ToolEffects list }

/// What a plan has said so far, while it is compiled.
[<Sealed>]
type internal PlanBuilding() =
    member val Tools = List<ContractTool>()
    member val Inputs = List<ContractInput>()
    member val Steps = List<ContractStep>()
    member val Problems = List<string>()

    member b.Use(tool: ContractTool) =
        match b.Tools |> Seq.tryFind (fun t -> t.Name = tool.Name) with
        | None -> b.Tools.Add tool
        | Some known when obj.ReferenceEquals(known, tool) -> ()
        | Some known ->
            if not (Definitions.same known tool) then
                b.Problems.Add $"there are two different tools named {tool.Name}"

/// Whether two tools are declared alike.
and internal Definitions =
    static member same (a: ContractTool) (b: ContractTool) =
        // A definition that can't be hashed is reported by the check of the whole contract.
        try
            ContractFormat.ToolSha256 a = ContractFormat.ToolSha256 b
        with :? System.ArgumentException ->
            false

/// A plan, or part of one, that ends with a 'T. Write one with `plan { ... }`.
[<Struct; NoComparison; NoEquality>]
type Plan<'T> = internal Plan of (PlanBuilding -> 'T)

/// Builds plans. `let!` binds an input or a step's result, and `for` repeats steps over a list that is known when the plan
/// is compiled. A plan has no way to branch on a value it only gets when it runs.
[<Sealed>]
type PlanBuilder internal () =
    let run (Plan f) building = f building
    member _.Return(value: 'T) : Plan<'T> = Plan(fun _ -> value)
    member _.ReturnFrom(plan: Plan<'T>) : Plan<'T> = plan
    member _.Bind(plan: Plan<'A>, next: 'A -> Plan<'B>) : Plan<'B> = Plan(fun b -> run (next (run plan b)) b)
    member _.Zero() : Plan<unit> = Plan(fun _ -> ())
    member _.Delay(plan: unit -> Plan<'T>) : Plan<'T> = Plan(fun b -> run (plan ()) b)

    member _.Combine(first: Plan<unit>, second: Plan<'T>) : Plan<'T> =
        Plan(fun b ->
            run first b
            run second b)

    member _.For(items: seq<'A>, body: 'A -> Plan<unit>) : Plan<unit> =
        Plan(fun b ->
            for item in items do
                run (body item) b)

[<AutoOpen>]
module PlanBuilder =
    let plan = PlanBuilder()

[<RequireQualifiedAccess>]
module Input =

    /// Declares an input: its name, type and how sensitive it is.
    let define (name: string) (kind: Kind<'T>) (sensitivity: Sensitivity) : Input<'T> =
        { Declaration = ContractInput(name, kind.Type, sensitivity)
          InputKind = kind }

    /// The input's value, for one run.
    let value (input: Input<'T>) (value: 'T) : KeyValuePair<string, ContractValue> =
        KeyValuePair(input.Declaration.Name, input.InputKind.Encode value)

[<RequireQualifiedAccess>]
module Plan =

    /// Takes an input.
    let input (input: Input<'T>) : Plan<Ref<'T>> =
        Plan(fun b ->
            match b.Inputs |> Seq.tryFind (fun i -> i.Name = input.Declaration.Name) with
            | None -> b.Inputs.Add input.Declaration
            | Some known when known = input.Declaration -> ()
            | Some _ -> b.Problems.Add $"there are two different inputs named {input.Declaration.Name}"

            { Kind = input.InputKind
              Source = ContractSource.Input input.Declaration.Name
              Owner = Some b })

    /// Calls a tool. `id` names the step in the contract and in the run's record.
    let call (id: string) (tool: Tool<'Refs, 'Values, 'Out>) (arguments: 'Refs) : Plan<Ref<'Out>> =
        Plan(fun b ->
            b.Use tool.Definition
            let given = tool.Params.Arguments arguments

            if given |> List.exists (fun (_, owner) -> owner |> Option.exists (fun o -> not (obj.ReferenceEquals(o, b)))) then
                b.Problems.Add $"step {id} uses a value of another plan"

            b.Steps.Add(ContractStep(id, tool.Definition.Name, given |> List.map fst |> ResizeArray))

            { Kind = tool.Output
              Source = ContractSource.StepOutput id
              Owner = Some b })

[<RequireQualifiedAccess>]
module Contract =

    /// Compiles a plan to a contract that keeps to the policy, or gives every reason why it doesn't. Write the contract to a
    /// file with `ContractFile.Write`.
    let compile (name: string) (policy: Policy) (Plan build: Plan<'T>) : Result<PlanContract, string list> =
        let b = PlanBuilding()
        build b |> ignore

        let contract =
            PlanContract(
                name,
                ContractPolicy(int64 policy.MaxCost, policy.MaxSent, policy.Allowed |> List.fold (|||) ToolEffects.None),
                b.Tools,
                b.Inputs,
                b.Steps
            )

        match List.ofSeq b.Problems @ List.ofSeq (ContractCheck.Check(contract).Problems) with
        | [] -> Ok contract
        | problems -> Error problems
