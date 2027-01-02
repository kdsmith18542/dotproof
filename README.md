# DotProof

[![CI](https://img.shields.io/github/actions/workflow/status/kdsmith18542/dotproof/gate0.yml?branch=main&label=CI)](https://github.com/kdsmith18542/dotproof/actions/workflows/gate0.yml?query=branch%3Amain)
[![License](https://img.shields.io/github/license/kdsmith18542/dotproof)](LICENSE)
[![.NET 10 and 11](https://img.shields.io/badge/.NET-10%20%7C%2011-512BD4)](https://dotnet.microsoft.com/download)

Run a small language model and get a signed receipt that anyone can check by running it again.

DotProof runs Llama-type models and Qwen3 with integer arithmetic only, so x64, Arm64 and WebAssembly all produce exactly the same bits. A receipt records every step of a run in a signed hash chain. Anyone with the same model files can recompute the run on a different machine, and any difference means the receipt is wrong.

- **Bit-exact inference.** Integer kernels with vector paths for x64, Arm64 and WebAssembly, all giving identical results.
- **Signed receipts.** Each receipt carries both an ML-DSA-65 (post-quantum) and an Ed25519 signature, and both must be valid.
- **Replay verification.** Recompute a whole run, a few chosen steps, or check the signatures alone.
- **Runs within a memory budget.** Models can be split into hashed tiles and streamed, with a signed manifest that pins every byte. The tiles can come from any web server.
- **Exact vectors for search.** Turn texts into vectors that anyone can recompute, bit for bit, with a [signed receipt](docs/receipts.md#receipts-for-vectors) to check them against.
- **Contracts for tool calls.** Plan an agent's tool calls in F#, and check what they can cost and send before anything runs.
- **Key management and timestamps.** Encrypted keys, key rotation, revocation, linked receipts and OpenTimestamps proofs.

DotProof is a command-line tool, `dotproof`, and a library, both for .NET 10 and .NET 11. It is in preview: options and the API may change. The [changelog](CHANGELOG.md) lists what each version has.

## Install

You need the [.NET SDK](https://dotnet.microsoft.com/download), version 10 or 11. Install the `dotproof` command:

```sh
dotnet tool install --global DotProof.Tool --prerelease
```

Or add a library to your project:

```sh
# Run models, and record and verify receipts
dotnet add package DotProof --prerelease

# Write contracts for tool calls in F#
dotnet add package DotProof.Contracts --prerelease
```

If you want the latest code, [build the packages](docs/development.md#packages) from this repository.

## Quick start

Make and check a first receipt with a small built-in test model. Its weights are random, so its text has no meaning.

```sh
# Create a signing key and its public key
dotproof keygen --out keys

# Run the model and write a signed receipt
dotproof record --key keys/signing-key.json --synthetic --prompt "Once upon a time" --steps 16 --out first.receipt.json

# Check the signatures and recompute every step
dotproof verify --trust keys/public-key.json --synthetic first.receipt.json
```

Then try stories260K, a 1 MB model that writes short stories:

```sh
# Download the model and its tokenizer into models/
curl -L --create-dirs -o models/stories260K.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/stories260K.bin
curl -L -o models/tok512.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/tok512.bin

dotproof record --key keys/signing-key.json --model-dir models --prompt "Once upon a time" --out story.receipt.json
dotproof verify --trust keys/public-key.json --model-dir models story.receipt.json
```

Keep `keys/signing-key.json` private. Give `keys/public-key.json` to the people who will verify your receipts. The [command-line reference](docs/command-line.md) lists every command and option.

To use DotProof from C#, see the [library example](src/DotProof/README.md#record-and-verify). To write contracts for tool calls in F#, see [DotProof.Contracts](src/DotProof.Contracts/README.md).

## Check a real run

You can check someone else's run without having the model. This one is 64 tokens from [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), and its files are on [dotproof.smitech.cc](https://dotproof.smitech.cc/). In an empty folder:

```sh
# Download the receipt, the list of the model's tiles and the public key that signed both
curl -LO https://dotproof.smitech.cc/smollm2-135m/gravity.receipt.json
curl -LO https://dotproof.smitech.cc/smollm2-135m/smollm2.manifest.json
curl -LO https://dotproof.smitech.cc/smollm2-135m/public-key.json

# Download the model's tiles (136 MB) and recompute every step
dotproof verify --trust public-key.json --manifest smollm2.manifest.json \
  --tiles https://dotproof.smitech.cc/smollm2-135m/tiles --download-dir tiles gravity.receipt.json
```

It ends with `All 1 receipt(s) verified: every step was recomputed.` The download can take a minute or more. Run the command again and it uses the tiles in `tiles/`, which you can delete when you're done.

The key comes from the same server as the receipt, so the signatures don't tell you who made this run. The replay shows that the model in the manifest really produced these tokens. For a receipt that matters, get the signer's key another way. [Tiles from a web server](docs/tiles.md#tiles-from-a-web-server) explains what the server sees and how to publish a model yourself.

## Supported models

| Model | Files | Notes |
| --- | --- | --- |
| [stories260K](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K) | `stories260K.bin` and `tok512.bin` | 260K parameters; used in the examples |
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | `model.safetensors`, `config.json` and `tokenizer.json` | 135M parameters, general purpose |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | `model.safetensors`, `config.json` and `tokenizer.json` | 0.6B parameters, chat |
| [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | `model.safetensors`, `config.json` and `tokenizer.json` | 0.6B parameters, vectors for search with [`dotproof embed`](docs/command-line.md#embed) |
| Other llama2.c models | a legacy (version 0) float32 checkpoint and its tokenizer | |
| Other Hugging Face Llama models | `.safetensors` weights in one or several files, `config.json` and `tokenizer.json` | the tokenizer must be [a supported kind](docs/models.md#hugging-face-tokenizers), such as Llama 2's or Llama 3's |

See [Models](docs/models.md) for the details, and [Accuracy and speed](docs/performance.md) for measurements.

## What a receipt proves

| A receipt shows | How it is checked |
| --- | --- |
| Who vouched for the run | both signatures, against a public key the verifier already trusts |
| That the records are complete and in order | the hash chain |
| That the model really produced these tokens from this prompt | replaying the run with the same model files |
| By when the receipt existed | an optional [timestamp](docs/receipts.md#timestamps) |

Signatures alone show who vouched for a run. Only a replay shows that the run is true. A receipt doesn't show who wrote the prompt or what happened to the text afterwards.

## Limitations

- Models must be Llama-type or dense Qwen3. Of the Qwen3 models, only 0.6B has been tested.
- Four kinds of Hugging Face tokenizer are supported: SmolLM2's, Llama 2's, Llama 3's and Qwen3's. Scaled rotary embeddings, which Llama 3.1 and later use, aren't.
- Splitting a model into tiles needs memory for the whole int8 model. Running it from them doesn't.
- A web server with tiles [sees which ones you download](docs/tiles.md#tiles-from-a-web-server).
- Revocation lists are files you pass to the verifier. DotProof doesn't fetch or expire them.

## Documentation

| Page | Contents |
| --- | --- |
| [Command-line reference](docs/command-line.md) | every command and option of `dotproof` |
| [Models](docs/models.md) | model files, settings, tokenizers and stop tokens |
| [Receipts](docs/receipts.md) | what a receipt holds, verification, links and timestamps |
| [Contracts](docs/contracts.md) | plans of tool calls, their policies and the records of their runs |
| [Keys](docs/keys.md) | encrypted keys, rotation and revocation |
| [Release seals](docs/releases.md) | checking DotProof's packages, and sealing your own |
| [Tiles and memory budgets](docs/tiles.md) | tiles, manifests, the planner and the tile cache |
| [Arithmetic](docs/arithmetic.md) | number formats, kernels, rounding and exactness bounds |
| [File and hash formats](docs/formats.md) | format names, versions, hashes and seals |
| [Accuracy and speed](docs/performance.md) | measurements with SmolLM2-135M and Qwen3-0.6B |
| [Development](docs/development.md) | building, testing, WebAssembly and packaging |

## Security

Please report vulnerabilities privately. The [security policy](SECURITY.md) explains how.

## License

Apache License 2.0. See [LICENSE](LICENSE).
