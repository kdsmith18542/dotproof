namespace DotProof.Contracts

open System
open DotProof.Receipts

/// Millionths of a US dollar. Costs carry this unit, so a plain number can't be taken for one.
[<Measure>]
type microusd

[<AutoOpen>]
module Money =

    /// An amount in dollars: `usd 0.25m`. Fails for a fraction of a millionth of a dollar, which it would have to round.
    let usd (dollars: decimal) : int64<microusd> =
        let micros = dollars * 1_000_000m
        if micros <> Math.Truncate micros then invalidArg (nameof dollars) $"{dollars} dollars is not a whole number of micro-dollars."
        LanguagePrimitives.Int64WithMeasure<microusd>(Decimal.ToInt64 micros)

/// How values of an F# type are written in contracts and records.
[<NoComparison; NoEquality>]
type Kind<'T> =
    internal
        { Type: ContractType
          Encode: 'T -> ContractValue
          Decode: ContractValue -> 'T }

[<RequireQualifiedAccess>]
module Kind =

    let text: Kind<string> =
        { Type = ContractType.Text
          Encode = ContractValue.Text
          Decode = _.AsText() }

    let integer: Kind<int64> =
        { Type = ContractType.Integer
          Encode = ContractValue.Integer
          Decode = _.AsInteger() }

    let boolean: Kind<bool> =
        { Type = ContractType.Boolean
          Encode = ContractValue.Boolean
          Decode = _.AsBoolean() }

    /// Token ids, which model tools take and give.
    let tokens: Kind<int[]> =
        { Type = ContractType.Tokens
          Encode = fun ids -> ContractValue.Tokens ids
          Decode = _.AsTokens() }

    /// A type of your own that is written as another one. With `type EmailAddress = EmailAddress of string`,
    /// `Kind.text |> Kind.map EmailAddress (fun (EmailAddress a) -> a)` keeps any other text from being passed as an address.
    let map (wrap: 'A -> 'B) (unwrap: 'B -> 'A) (kind: Kind<'A>) : Kind<'B> =
        { Type = kind.Type
          Encode = unwrap >> kind.Encode
          Decode = kind.Decode >> wrap }

/// A value that a plan will have when it runs: a constant, an input or an earlier step's result.
[<NoComparison; NoEquality>]
type Ref<'T> =
    internal
        { Kind: Kind<'T>
          Source: ContractSource
          /// The compilation the value belongs to, or None for a constant, which fits any.
          Owner: obj option }

[<RequireQualifiedAccess>]
module Ref =

    /// A value written in the contract, where anyone who has the contract can read it. It counts as public.
    let constant (kind: Kind<'T>) (value: 'T) : Ref<'T> =
        { Kind = kind
          Source = ContractSource.Constant(kind.Encode value)
          Owner = None }
