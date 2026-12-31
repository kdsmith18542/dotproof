# Command-line reference

The command-line runners are projects under `tools/`. Run them from the root of the repository:

```sh
dotnet run -c Release --project tools/<runner> -- [command] [options]
```

| Runner | Use |
| --- | --- |
| [`DotProof.Gate2`](#dotproofgate2-run-a-model) | download stories260K and run any supported model |
| [`DotProof.Gate3`](#dotproofgate3-receipts-and-keys) | create keys, record and verify receipts, rotate and revoke keys, link and timestamp receipts |
| [`DotProof.Gate4`](#dotproofgate4-tiles-and-manifests) | split a model into tiles, sign manifests, plan memory use, record and verify from tiles |
| [`DotProof.SmolLM2`](#dotproofsmollm2-smollm2-135m) | download and run SmolLM2-135M |
| `DotProof.Gate0`, `DotProof.Gate1` | conformance checks for the kernels; see [Development](development.md#conformance-runners) |

Run without a command, `DotProof.Gate3` and `DotProof.Gate4` perform their conformance checks, which are also described in [Development](development.md#conformance-runners).

## Conventions

- `BYTES` is a number with an optional `k`, `m` or `g` suffix (powers of 1024).
- Lists such as `F1,F2` are separated by commas without spaces.
- `--path` picks a CPU path by name: `Scalar`, `Avx2`, `AvxVnni`, `Avx512Vnni`, `AdvSimd`, `ArmDot` or `PackedSimd`. By default the runner picks a vector path when the machine has one. Every path gives the same result.
- `--threads` defaults to 1. The thread count never changes a result.
- An unknown option, a repeated option or an option without its value stops the runner with exit code 2. A failed verification gives exit code 1.

## DotProof.Gate2: run a model

```sh
# Download stories260K and its tokenizer into models/, and check their SHA-256
dotnet run -c Release --project tools/DotProof.Gate2 -- --fetch --fetch-only

# Run a llama2.c model
dotnet run -c Release --project tools/DotProof.Gate2 -- --model other.bin --tokenizer tok.bin --prompt "Hi" --steps 64

# Print a Hugging Face model's shape, settings and hashes
dotnet run -c Release --project tools/DotProof.Gate2 -- --model model.safetensors --config config.json

# Run a Hugging Face model
dotnet run -c Release --project tools/DotProof.Gate2 -- --model model.safetensors --config config.json \
  --tokenizer tokenizer.json --prompt "Gravity is" --steps 64
```

| Option | Meaning |
| --- | --- |
| `--fetch` | download stories260K's files if they are missing |
| `--fetch-only` | with `--fetch`, stop after downloading |
| `--model-dir DIR` | where stories260K's files are (default: `models`) |
| `--model FILE` | run this model instead of stories260K: a llama2.c checkpoint, or a `.safetensors` file with `--config` |
| `--config FILE` | the Hugging Face model's `config.json` |
| `--tokenizer FILE` | the model's tokenizer |
| `--prompt TEXT`, `--steps N` | the prompt and the number of tokens to generate (default: 64) |
| `--activations 8\|16` | [activation rounding](arithmetic.md#activation-rounding) (default: 16 with `--config`, otherwise 8) |
| `--compare-float N` | compare N greedy steps with the float model |

With `--model`, the runner generates greedily on every CPU path the machine supports and checks that they agree.

## DotProof.Gate3: receipts and keys

### Choosing a model

`record` needs one of these. `verify` needs one too, unless `--replay none` is given.

| Options | Model |
| --- | --- |
| `--model-dir DIR` | stories260K, as downloaded by `DotProof.Gate2` |
| `--model FILE --tokenizer FILE` | a llama2.c model |
| `--model FILE --config FILE --tokenizer FILE` | a Hugging Face Llama |
| `--synthetic` | a small built-in test model, which needs no download |

### keygen

Creates `signing-key.json` and `public-key.json` in a directory. It never overwrites an existing key.

```sh
dotnet run -c Release --project tools/DotProof.Gate3 -- keygen --out keys
```

| Option | Meaning |
| --- | --- |
| `--out DIR` | where to write the two files |
| `--password-env VAR` | encrypt the signing key under the password in environment variable `VAR` |

Every command that reads a signing key also takes `--password-env`. See [Encrypted signing keys](keys.md#encrypted-signing-keys).

### record

Runs a model and writes a sealed receipt.

```sh
dotnet run -c Release --project tools/DotProof.Gate3 -- record --key keys/signing-key.json --model-dir models \
  --prompt "Once upon a time" --out story.receipt.json

dotnet run -c Release --project tools/DotProof.Gate3 -- record --key keys/signing-key.json \
  --model model.safetensors --config config.json --tokenizer tokenizer.json \
  --prompt "Gravity is" --steps 64 --out gravity.receipt.json
```

| Option | Meaning |
| --- | --- |
| `--key FILE`, `--out FILE` | the signing key and the receipt to write |
| `--prompt TEXT` or `--tokens "1 2 3"` | the prompt, as text or as token ids |
| `--steps N` | the most tokens to generate (default: 256) |
| `--temperature-q16 N` | sampling temperature times 65536 (default: 0, greedy) |
| `--seed N` | the sampler's seed; required, and not 0, when the temperature is above 0 |
| `--stop-tokens 0,2` | stop at these token ids instead of the model's own |
| `--no-stop-at-bos` | don't stop at any token |
| `--activations 8\|16` | activation rounding (default: 16 for Hugging Face models, otherwise 8) |
| `--path P`, `--threads N` | the CPU path and the number of threads |

### verify

Checks one or more receipts against a trusted public key. See [Verification](receipts.md#verification).

```sh
# Recompute every step
dotnet run -c Release --project tools/DotProof.Gate3 -- verify --trust keys/public-key.json --model-dir models story.receipt.json

# Recompute the first step, step 17 and the last step
dotnet run -c Release --project tools/DotProof.Gate3 -- verify --trust keys/public-key.json --model-dir models \
  --replay steps --at 0,17,-1 story.receipt.json

# Check the signatures and the chain only
dotnet run -c Release --project tools/DotProof.Gate3 -- verify --trust keys/public-key.json --replay none story.receipt.json
```

| Option | Meaning |
| --- | --- |
| `--trust FILE` | the signer's public key |
| `--replay full\|steps\|none` | how much to recompute (default: `full`) |
| `--at 0,5,-1` | with `--replay steps`, the steps to recompute; negative numbers count from the end |
| `--rotations F1,F2` | [key rotations](keys.md#key-rotation) that extend trust from the `--trust` key |
| `--revocations F1,F2` | [revocation lists](keys.md#revocation) from the `--trust` key |
| `--links F1,F2` | [links](receipts.md#links) between the receipts, in the same order as the receipts |
| `--timestamps F1,F2`, `--blocks FILE` | [timestamp proofs](receipts.md#timestamps) and the block headers to check them against |
| `--min-difficulty N` | the least Bitcoin difficulty a block header must show (default: 10 trillion) |
| `--path P`, `--threads N` | the CPU path and the number of threads |
| `--verbose` | list every check, not only the failures |

### rotate

Hands trust from one signing key to another. Both keys sign the statement.

```sh
dotnet run -c Release --project tools/DotProof.Gate3 -- keygen --out newkeys
dotnet run -c Release --project tools/DotProof.Gate3 -- rotate --old-key keys/signing-key.json \
  --new-key newkeys/signing-key.json --out rotation.json
```

If both key files are encrypted, they must use the same password.

### revoke

Writes a list of revoked key ids, signed by the key that issues it. `keygen` and `record` print key ids.

```sh
dotnet run -c Release --project tools/DotProof.Gate3 -- revoke --key keys/signing-key.json --revoke <key-id> --out revocation.json
```

`--revoke` takes several ids separated by commas.

### link

States that one receipt follows another.

```sh
dotnet run -c Release --project tools/DotProof.Gate3 -- link --key keys/signing-key.json \
  --previous first.receipt.json --next second.receipt.json --out link.json
```

### stamp and upgrade

`stamp` sends a hash to public OpenTimestamps calendars and writes `FILE.ots` next to each file. `upgrade` completes the proof once it is in a Bitcoin block, usually some hours later. It exits with code 1 while any proof is still waiting.

```sh
dotnet run -c Release --project tools/DotProof.Gate3 -- stamp story.receipt.json
dotnet run -c Release --project tools/DotProof.Gate3 -- upgrade story.receipt.json.ots
```

`--calendars URL,URL` names the calendars to use. These two commands need network access and don't run on WebAssembly.

## DotProof.Gate4: tiles and manifests

[Tiles and memory budgets](tiles.md) explains the concepts. Create keys with `DotProof.Gate3`'s `keygen`.

### tiles

Splits a model into tiles and, with `--key`, writes a signed manifest. The model is `--model-dir DIR`, `--model FILE --tokenizer FILE` (llama2.c only) or `--synthetic`.

```sh
dotnet run -c Release --project tools/DotProof.Gate4 -- tiles --model-dir models --tile-bytes 4096 \
  --key keys/signing-key.json --manifest story.manifest.json --out tiles
```

| Option | Meaning |
| --- | --- |
| `--out DIR` | where to write the tiles |
| `--tile-bytes N` | the largest tile, in bytes, from 64 to 67108864 (default: 262144) |
| `--key FILE`, `--manifest FILE` | the signing key and the manifest to write |
| `--activations 8\|16` | the activation rounding the manifest fixes for every run (default: 8) |

### plan

Shows what a run would need under a budget. It exits with code 1 if the run doesn't fit.

```sh
dotnet run -c Release --project tools/DotProof.Gate4 -- plan --manifest story.manifest.json --prompt-tokens 5 --steps 48 --memory 200k
```

| Option | Meaning |
| --- | --- |
| `--manifest FILE` | the model's manifest; its signatures are not checked here |
| `--prompt-tokens N` or `--tokens "1 2 3"` | the length of the prompt |
| `--steps N` | the most tokens to generate (default: 256) |
| `--memory BYTES` | the memory budget |
| `--max-macs N` | the most multiply-adds the run may do |
| `--sampling` | plan for a temperature above 0 |
| `--threads N` | the number of threads |

### verify-manifest

Checks a manifest's signatures and layout, and every tile when `--tiles` is given.

```sh
dotnet run -c Release --project tools/DotProof.Gate4 -- verify-manifest --trust keys/public-key.json --tiles tiles story.manifest.json
```

It also takes `--tile-cache`, `--rotations`, `--revocations` and `--verbose`.

### record

Records a receipt from tiles. The receipt is the same as one recorded from the model file.

```sh
dotnet run -c Release --project tools/DotProof.Gate4 -- record --key keys/signing-key.json \
  --manifest story.manifest.json --tiles tiles --tokenizer models/tok512.bin \
  --prompt "Once upon a time" --steps 48 --memory 200k --out story.receipt.json
```

It takes the same `--steps`, `--temperature-q16`, `--seed`, `--stop-tokens`, `--no-stop-at-bos`, `--path` and `--threads` as [`DotProof.Gate3`'s `record`](#record), and these:

| Option | Meaning |
| --- | --- |
| `--manifest FILE`, `--tiles DIR` | the manifest and the tiles to run from |
| `--prompt TEXT --tokenizer FILE` or `--tokens "1 2 3"` | the prompt, as text or as token ids |
| `--trust FILE` | the public key that must have signed the manifest (default: the `--key` key) |
| `--memory BYTES` | the memory budget (default: no limit) |
| `--tile-cache BYTES` | keep recently used tiles in memory, up to this size |
| `--rotations F1,F2`, `--revocations F1,F2` | resolve trust in the manifest's key |

### verify

Verifies receipts against a manifest and its tiles.

```sh
# Recompute every step within a memory budget
dotnet run -c Release --project tools/DotProof.Gate4 -- verify --trust keys/public-key.json \
  --manifest story.manifest.json --tiles tiles --memory 200k story.receipt.json

# Recompute random steps
dotnet run -c Release --project tools/DotProof.Gate4 -- verify --trust keys/public-key.json \
  --manifest story.manifest.json --tiles tiles --replay spot story.receipt.json
```

| Option | Meaning |
| --- | --- |
| `--trust FILE` | the public key that must have signed the manifest and the receipts |
| `--manifest FILE`, `--tiles DIR` | the manifest and the tiles to run from |
| `--replay full\|spot\|steps\|none` | how much to recompute (default: `full`); `spot` picks random steps |
| `--at 0,5,-1` | with `--replay steps`, the steps to recompute |
| `--spot-macs N` | with `--replay spot`, the most multiply-adds to spend (default: a quarter of the whole run's) |
| `--spot-seed N` | with `--replay spot`, the seed that picks the steps (default: random) |
| `--memory BYTES`, `--tile-cache BYTES` | as for `record` |
| `--rotations F1,F2`, `--revocations F1,F2` | resolve trust in the signing keys |
| `--path P`, `--threads N`, `--verbose` | as for `DotProof.Gate3`'s `verify` |

## DotProof.SmolLM2: SmolLM2-135M

Runs one fixed prompt, "Gravity is", for 64 tokens on every CPU path the machine supports, then seals and verifies the receipt.

```sh
# Download the model (270 MB) into models/smollm2-135m and run it
dotnet run -c Release --project tools/DotProof.SmolLM2 -- --fetch

# Measure accuracy against the float model
dotnet run -c Release --project tools/DotProof.SmolLM2 -- --accuracy tests/DotProof.Kernels.Tests/smollm2-accuracy.txt --weights-only
```

| Option | Meaning |
| --- | --- |
| `--fetch`, `--fetch-only` | download the files that are missing; stop after downloading |
| `--model-dir DIR` | where the files are (default: `models/smollm2-135m`) |
| `--activations 8\|16` | activation rounding (default: 16) |
| `--receipt-out DIR` | write the sealed receipt and its public key to a directory |
| `--accuracy FILE` | compare with the float model on the texts in a file, separated by lines holding only `===` |
| `--weights-only` | with `--accuracy`, also measure the loss from rounding the weights alone |

To use your own prompt with SmolLM2, pass its downloaded files to `DotProof.Gate2` or `DotProof.Gate3` with `--model`, `--config` and `--tokenizer`.
