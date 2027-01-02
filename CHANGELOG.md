# Changelog

## Unreleased

### New

- The README shows how to [check a real run](https://github.com/kdsmith18542/dotproof#check-a-real-run) of SmolLM2-135M without having the model. Its tiles, manifest and receipt are on [dotproof.smitech.cc](https://dotproof.smitech.cc/).

### Changed

- `record`, `verify` and `verify-manifest` download up to eight tiles at once from an https address, before the run starts. The downloads stay within `--memory`, and fewer run at once when a server or connection can't keep up. See [Tiles from a web server](https://github.com/kdsmith18542/dotproof/blob/main/docs/tiles.md#tiles-from-a-web-server).

## 0.1.0-preview.6

Signed receipts for search vectors, and tiles from a web server.

```sh
dotnet tool update --global DotProof.Tool --prerelease
dotnet add package DotProof --prerelease
dotnet add package DotProof.Contracts --prerelease
```

Existing receipts, manifests, keys and hashes don't change, and everything DotProof has written still reads.

### New

- `dotproof embed --receipt FILE --key FILE` also writes a signed receipt for the vectors. `dotproof verify-vectors` checks a file of vectors against it, by making all of them again, some picked at random, or none. See [Receipts for vectors](https://github.com/kdsmith18542/dotproof/blob/main/docs/receipts.md#receipts-for-vectors).
- The library has the same as `VectorReceipt`, `VectorReceiptFile` and `VectorVerifier`. `Embedder.EmbedAll` makes the vectors of many texts on several threads, and `Embedder.Cut` cuts a text's tokens as `embed --max-tokens` does.
- `--tiles` takes an https address as well as a directory, for `record`, `verify` and `verify-manifest`. Each tile is checked against its hash, downloaded once and kept on disk; `--download-dir` picks where. See [Tiles from a web server](https://github.com/kdsmith18542/dotproof/blob/main/docs/tiles.md#tiles-from-a-web-server).

### Changed

- When a file of texts uses an id twice, `dotproof embed` names the line, and no longer prints the id.

## 0.1.0-preview.5

Vectors for search and Hugging Face models in tiles, both from the command line.

```sh
dotnet tool update --global DotProof.Tool --prerelease
dotnet add package DotProof --prerelease
dotnet add package DotProof.Contracts --prerelease
```

Receipts, manifests, keys and hashes don't change, and everything DotProof has written still reads.

### New

- `dotproof tiles` splits Hugging Face models too, with `--config`, so they can run within a memory budget from the command line. `record --manifest` reads their `tokenizer.json`. See [Hugging Face models](https://github.com/kdsmith18542/dotproof/blob/main/docs/tiles.md#hugging-face-models).
- `dotproof embed` turns texts into vectors for search with a model such as Qwen3-Embedding-0.6B. The same files and options give the same output, byte for byte, on every machine. See [embed](https://github.com/kdsmith18542/dotproof/blob/main/docs/command-line.md#embed).
- `HuggingFaceTokenizer.EndTokens` gives the tokens that a `tokenizer.json` adds after a text.

## 0.1.0-preview.4

The first signed release, commands to sign and check NuGet packages, and exact vectors for search.

```sh
dotnet tool update --global DotProof.Tool --prerelease
dotnet add package DotProof --prerelease
dotnet add package DotProof.Contracts --prerelease
```

Receipts, manifests, keys and hashes don't change, and everything DotProof has written still reads.

### New

- `dotproof seal-release` signs a list of a release's NuGet packages and every file in them, with both ML-DSA-65 and Ed25519. `dotproof verify-release` checks packages against it, also after nuget.org has added its own signature. This is the first DotProof release with such a seal. See [Release seals](https://github.com/kdsmith18542/dotproof/blob/main/docs/releases.md).
- `Embedder` turns a text's tokens into a vector for search, with the same integers on every machine. It is made for models such as Qwen3-Embedding-0.6B, which kept its search quality within 1 point of recall@10 in [a test](https://github.com/kdsmith18542/dotproof/blob/main/tools/DotProof.Embed/README.md). It is only in the library: there is no command for it, and receipts don't cover vectors.
- Weight files whose tensor names lack the `model.` at the start, as Qwen3-Embedding's do, now load.

## 0.1.0-preview.3

Fixes from an outside review. Update if you use revocation lists: earlier versions ignore a damaged one without saying so, and keep trusting the keys it lists.

```sh
dotnet tool update --global DotProof.Tool --prerelease
dotnet add package DotProof --prerelease
dotnet add package DotProof.Contracts --prerelease
```

Receipts, manifests, keys and hashes don't change, and everything DotProof has written still reads.

### Now refused

- A revocation list that has an invalid seal, or isn't from the `--trust` root, stops the command with exit code 1. Before, it was ignored, so the key it was meant to revoke stayed trusted. The library's `KeyRotationVerifier.Resolve` still ignores such a list.
- Receipts, manifests, keys, rotations, revocation lists and links with a field that is there twice. Contracts and runs already were.
- Files over a size limit: 128 MiB for receipts and manifests, 16 MiB for keys, rotations, revocation lists, links, contracts and runs. The limits apply to the `dotproof` commands, not to the library.
- A `config.json` with a `partial_rotary_factor` other than 1.
- `BudgetPlanner.PlanFor` throws for a run that makes no sense, as `Plan` does, and says that a prompt longer than the context doesn't fit.

### Fixed

- `upgrade` no longer writes through a symbolic link at `FILE.ots.part`, and doesn't read more than 1 MiB of a proof.
- `--force` and `upgrade` write where a symbolic link with a relative target leads. Before, `--force` could write to another place if the link was given by its bare name, such as `link.json`, or had `..` in its target.
- On Linux, `--force` no longer follows another user's symbolic link in a shared folder such as `/tmp`. Such a link could make it overwrite one of your files.
- A command that is given revocation lists warns about keys that are trusted only through a revoked key.
- The documentation gives the error of `RmsNorm` for sparse vectors, which can be far more than 0.5 steps.

## 0.1.0-preview.2

More models: Qwen3, weights split over several files, and the tokenizers of Llama 2 and Llama 3.

```sh
dotnet tool update --global DotProof.Tool --prerelease
dotnet add package DotProof --prerelease
dotnet add package DotProof.Contracts --prerelease
```

Receipts, manifests and keys from 0.1.0-preview.1 still work, and their formats and hashes don't change. The other way round has a limit: 0.1.0-preview.1 can't verify receipts from Qwen3 models, or from Llama models with a head size of their own.

### New

- Qwen3 models can be used. Qwen3-0.6B is tested; the larger dense ones have the same design but aren't.
- Llama models whose `head_dim` isn't dim / heads can be used.
- Hugging Face models with weights split over several `.safetensors` files can be used: pass `model.safetensors.index.json` as `--model`, or open it with `ISafetensors.Open`.
- The tokenizers of Llama 2, TinyLlama, Code Llama, Yi and Llama 3 are supported, besides SmolLM2's and Qwen3's. Llama 3.1 and later models still aren't, because they use scaled rotary embeddings.
- A model that shares its output matrix with the embedding may store a second copy of it, if the values are the same.

### Changes that can break code

The `dotproof` commands and their options haven't changed. Code that uses the library must be recompiled, and may need these changes:

- `ByteLevelTokenizer` is now called `HuggingFaceTokenizer`. Its `Encode` adds a start token if the tokenizer's file asks for one, as Llama 2's and Llama 3's do. SmolLM2's doesn't.
- `TileLayout.FirstTensorOfLayer` now takes the model's configuration, because Qwen3's layers have two more tensors.
- Methods that took a `SafetensorsFile` now take an `ISafetensors`, which `SafetensorsFile` implements.

## 0.1.0-preview.1

The first preview of DotProof. It runs small Llama-type language models with integer arithmetic, so every CPU gives the same bits, and signs a receipt that anyone can check by running the model again.

| Package | What it is |
| --- | --- |
| [DotProof](https://www.nuget.org/packages/DotProof) | the library: run models, record, sign and verify receipts |
| [DotProof.Tool](https://www.nuget.org/packages/DotProof.Tool) | the `dotproof` command, which does the same without code |
| [DotProof.Contracts](https://www.nuget.org/packages/DotProof.Contracts) | typed contracts in F#: check what a plan of tool calls can cost and send before it runs |

```sh
dotnet tool install --global DotProof.Tool --prerelease
dotnet add package DotProof --prerelease
dotnet add package DotProof.Contracts --prerelease
```

- All three support .NET 10 and .NET 11, on x64 and Arm64.
- Models: stories260K, SmolLM2-135M, and other llama2.c and Hugging Face Llama models with weights in one file. See [Models](https://github.com/kdsmith18542/dotproof/blob/main/docs/models.md).
- Receipts carry both an ML-DSA-65 (post-quantum) and an Ed25519 signature. Keys can be encrypted, rotated and revoked, and receipts can be linked and timestamped.
- Models can be split into hashed tiles and run within a memory budget.

This is a preview: commands, options and the API may change. The [limitations](https://github.com/kdsmith18542/dotproof#limitations) list what isn't supported yet.
