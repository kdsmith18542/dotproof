# Changelog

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
