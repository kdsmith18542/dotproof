namespace DotProof.Contracts

open DotProof.Receipts

/// One parameter of a tool.
[<NoComparison; NoEquality>]
type Param<'T> = internal { ParamName: string; ParamKind: Kind<'T> }

[<AutoOpen>]
module Param =

    /// A parameter's name, as the contract lists it, and its type.
    let param (name: string) (kind: Kind<'T>) : Param<'T> = { ParamName = name; ParamKind = kind }

/// A tool's parameters: 'Refs is what a plan passes for them, and 'Values what the tool gets when the plan runs.
[<NoComparison; NoEquality>]
type Params<'Refs, 'Values> =
    internal
        { List: ContractParameter list
          Arguments: 'Refs -> (ContractArgument * obj option) list
          Values: ContractValue list -> 'Values }

[<RequireQualifiedAccess>]
module Params =

    let private parameter (p: Param<_>) = ContractParameter(p.ParamName, p.ParamKind.Type)
    let private argument (p: Param<'T>) (r: Ref<'T>) = ContractArgument(p.ParamName, r.Source), r.Owner
    let private wrong () = invalidOp "The number of arguments differs from the tool's parameters."

    let none: Params<unit, unit> =
        { List = []
          Arguments = fun () -> []
          Values = fun _ -> () }

    let one (a: Param<'A>) : Params<Ref<'A>, 'A> =
        { List = [ parameter a ]
          Arguments = fun x -> [ argument a x ]
          Values =
            function
            | [ x ] -> a.ParamKind.Decode x
            | _ -> wrong () }

    let two (a: Param<'A>) (b: Param<'B>) : Params<Ref<'A> * Ref<'B>, 'A * 'B> =
        { List = [ parameter a; parameter b ]
          Arguments = fun (x, y) -> [ argument a x; argument b y ]
          Values =
            function
            | [ x; y ] -> a.ParamKind.Decode x, b.ParamKind.Decode y
            | _ -> wrong () }

    let three (a: Param<'A>) (b: Param<'B>) (c: Param<'C>) : Params<Ref<'A> * Ref<'B> * Ref<'C>, 'A * 'B * 'C> =
        { List = [ parameter a; parameter b; parameter c ]
          Arguments = fun (x, y, z) -> [ argument a x; argument b y; argument c z ]
          Values =
            function
            | [ x; y; z ] -> a.ParamKind.Decode x, b.ParamKind.Decode y, c.ParamKind.Decode z
            | _ -> wrong () }

    let four (a: Param<'A>) (b: Param<'B>) (c: Param<'C>) (d: Param<'D>) : Params<Ref<'A> * Ref<'B> * Ref<'C> * Ref<'D>, 'A * 'B * 'C * 'D> =
        { List = [ parameter a; parameter b; parameter c; parameter d ]
          Arguments = fun (x, y, z, w) -> [ argument a x; argument b y; argument c z; argument d w ]
          Values =
            function
            | [ x; y; z; w ] -> a.ParamKind.Decode x, b.ParamKind.Decode y, c.ParamKind.Decode z, d.ParamKind.Decode w
            | _ -> wrong () }

/// A tool's contract: what it takes and gives, as F# types, and what it does and may cost.
[<NoComparison; NoEquality>]
type Tool<'Refs, 'Values, 'Out> =
    internal
        { Definition: ContractTool
          Params: Params<'Refs, 'Values>
          Output: Kind<'Out> }

[<RequireQualifiedAccess>]
module Tool =

    /// A tool that has no effects, costs nothing and may be called by one step. The functions below change that.
    /// `sensitivity` is how sensitive its result is by itself; arguments that are more sensitive raise it.
    let define (name: string) (parameters: Params<'Refs, 'Values>) (output: Kind<'Out>) (sensitivity: Sensitivity) : Tool<'Refs, 'Values, 'Out> =
        { Definition = ContractTool(name, ResizeArray parameters.List, output.Type, sensitivity, ToolEffects.None, 0L, 1)
          Params = parameters
          Output = output }

    let private withDefinition definition tool = { tool with Definition = definition }

    let private withEffect effect (tool: Tool<'R, 'V, 'O>) =
        let d = tool.Definition
        tool |> withDefinition (ContractTool(d.Name, d.Parameters, d.Output, d.OutputSensitivity, d.Effects ||| effect, d.MaxCostMicroUsd, d.MaxCalls, d.Model))

    /// It reads files, databases or other state on this machine.
    let reads tool = withEffect ToolEffects.Read tool

    /// It changes state on this machine.
    let writes tool = withEffect ToolEffects.Write tool

    /// It passes its arguments to something off this machine. Any web request does.
    let sends tool = withEffect ToolEffects.Send tool

    /// Its result is only as sensitive as it says, even if an argument is more so. Redaction is an example.
    let declassifies tool = withEffect ToolEffects.Declassify tool

    /// The most one call may cost.
    let costs (atMost: int64<microusd>) (tool: Tool<'R, 'V, 'O>) =
        let d = tool.Definition
        tool |> withDefinition (ContractTool(d.Name, d.Parameters, d.Output, d.OutputSensitivity, d.Effects, int64 atMost, d.MaxCalls, d.Model))

    /// The most steps of a plan that may call it.
    let calls (atMost: int) (tool: Tool<'R, 'V, 'O>) =
        let d = tool.Definition
        tool |> withDefinition (ContractTool(d.Name, d.Parameters, d.Output, d.OutputSensitivity, d.Effects, d.MaxCostMicroUsd, atMost, d.Model))

    /// A DotProof model, named by its integer weights' hash (`ReceiptModel.QuantizedSha256`). It takes the prompt's tokens
    /// and gives those it generates, `maxNewTokens` at most. Each call leaves a receipt that anyone can replay.
    let model (name: string) (quantizedSha256: byte[]) (maxNewTokens: int) : Tool<Ref<int[]>, int[], int[]> =
        let parameters = Params.one (param "prompt" Kind.tokens)

        { Definition =
            ContractTool(name, ResizeArray parameters.List, ContractType.Tokens, Sensitivity.Public, ToolEffects.None, 0L, 1, ContractModel(Array.copy quantizedSha256, maxNewTokens))
          Params = parameters
          Output = Kind.tokens }
