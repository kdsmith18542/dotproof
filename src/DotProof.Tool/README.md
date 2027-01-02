# DotProof.Tool

The `dotproof` command runs a small language model and writes a signed receipt that anyone can check by running the model again.

DotProof runs Llama-type models and Qwen3 with integer arithmetic only, so every CPU gives exactly the same bits. A receipt records each step of a run. Someone with the same model files can recompute it on a different machine, and any difference means the receipt is wrong.

## Install

You need the .NET SDK, version 10 or 11.

```sh
dotnet tool install --global DotProof.Tool --prerelease
```

## A first receipt

This uses a small built-in test model, so there is nothing to download. Its weights are random, so its text has no meaning.

```sh
dotproof keygen --out keys
dotproof record --key keys/signing-key.json --synthetic --prompt "Once upon a time" --steps 16 --out first.receipt.json
dotproof verify --trust keys/public-key.json --synthetic first.receipt.json
```

Keep `keys/signing-key.json` private. Give `keys/public-key.json` to the people who will verify your receipts.

## A real model

[stories260K](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K) is a 1 MB model that writes short stories. Download its two files into a folder named `models`:

```sh
curl -L --create-dirs -o models/stories260K.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/stories260K.bin
curl -L -o models/tok512.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/tok512.bin
```

`dotproof` checks both files by SHA-256 before it uses them.

```sh
dotproof record --key keys/signing-key.json --model-dir models --prompt "Once upon a time" --out story.receipt.json
dotproof verify --trust keys/public-key.json --model-dir models story.receipt.json
```

Other llama2.c models work with `--model` and `--tokenizer`, and Llama and Qwen3 models from Hugging Face with `--model`, `--config` and `--tokenizer`. See [Models](https://github.com/kdsmith18542/dotproof/blob/main/docs/models.md) for what is supported.

## Commands

| Command | What it does |
| --- | --- |
| `keygen` | creates a signing key and its public key |
| `record` | runs a model and writes a signed receipt |
| `verify` | checks receipts by running the model again |
| `embed` | turns texts into vectors for search, the same on every machine, with a signed receipt if you want one |
| `verify-vectors` | checks vectors against their receipt by making them again |
| `rotate`, `revoke` | hand trust from one key to another, or withdraw it |
| `link` | states that one receipt follows another |
| `stamp`, `upgrade` | timestamp a file with OpenTimestamps |
| `check-contract`, `verify-run` | check a plan of tool calls, and the signed record of its run |
| `seal-release`, `verify-release` | sign the NuGet packages of a release, and check downloaded ones |
| `tiles`, `plan`, `verify-manifest` | split a model into hashed tiles, to run it within a memory budget |

`dotproof COMMAND --help` lists a command's options. The [command-line reference](https://github.com/kdsmith18542/dotproof/blob/main/docs/command-line.md) has more examples.

`record`, `embed`, `rotate`, `revoke`, `link`, `tiles` and `seal-release` don't overwrite an existing receipt, manifest or other output file unless you add `--force`.

The exit code is 0 for success, 1 if a check failed, a run doesn't fit its budget or a timestamp isn't finished, and 2 if the command couldn't run.

## Limits

- This is a preview, so commands and options may change.
- Signatures alone show who vouched for a run. Only running the model again shows that it is true, so `--replay none` proves less than a replay.
- A receipt shows what the model computed for a prompt. It doesn't show who wrote the prompt.
- A signing key is saved as plain text unless you encrypt it with `--password-env`.
- Only `stamp`, `upgrade` and `--tiles` with an https address use the network. A server of tiles sees which ones you download, and so which model you use.

Apache License 2.0. The package includes BouncyCastle; see `THIRD-PARTY-NOTICES.txt`.
