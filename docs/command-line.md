# Command-line reference

`dotproof` is a .NET tool for .NET 10 and .NET 11. The [README](../README.md#install) shows how to install it.

```sh
dotproof COMMAND [options]
```

| Command | Use |
| --- | --- |
| [`keygen`](#keygen) | create a signing key and its public key |
| [`record`](#record) | run a model and write a signed receipt |
| [`verify`](#verify) | check receipts by running the model again |
| [`embed`](#embed) | turn texts into vectors for search, with a signed receipt if you want one |
| [`verify-vectors`](#verify-vectors) | check vectors against their receipt by making them again |
| [`rotate`](#rotate) | hand trust from one signing key to another |
| [`revoke`](#revoke) | write a signed list of keys that must no longer be trusted |
| [`link`](#link) | state that one receipt follows another |
| [`stamp`, `upgrade`](#stamp-and-upgrade) | timestamp a file |
| [`tiles`](#tiles) | split a model into tiles and sign a manifest |
| [`plan`](#plan) | show what a run from tiles needs |
| [`verify-manifest`](#verify-manifest) | check a manifest and its tiles |
| [`check-contract`](#check-contract) | check a plan of tool calls against its policy |
| [`verify-run`](#verify-run) | check the signed record of a contract's run |
| [`seal-release`](#seal-release) | sign the packages of a release |
| [`verify-release`](#verify-release) | check downloaded packages against a release's seal |

`dotproof --help` lists the commands, `dotproof COMMAND --help` a command's options, and `dotproof --version` shows the version.

## Conventions

- `BYTES` is a number with an optional `k`, `m` or `g` suffix (powers of 1024).
- Lists such as `F1,F2` are separated by commas without spaces.
- `--path` picks a CPU path by name: `Scalar`, `Avx2`, `AvxVnni`, `Avx512Vnni`, `AdvSimd` or `ArmDot`. By default `dotproof` picks a vector path when the machine has one. Every path gives the same result.
- `record`, `embed`, `rotate`, `revoke`, `link`, `tiles` and `seal-release` don't overwrite an existing output file: they stop with exit code 2 before they do anything. Add `--force` to overwrite it. `keygen` and `stamp` never overwrite a file, so they have no `--force`.
- A receipt, manifest, file of texts or NuGet package can be up to 128 MiB, a timestamp proof up to 1 MiB, and a key, rotation, revocation list, link, contract, run or release seal up to 16 MiB. The files in a package can be up to 1 GiB together. Larger files are refused. A file of vectors can have any size, with up to 16 MiB on a line.
- `--threads` defaults to 1. The thread count never changes a result.

### Exit codes

| Code | Meaning |
| --- | --- |
| 0 | success |
| 1 | a check failed, a run doesn't fit its budget, or a timestamp isn't finished |
| 2 | the command couldn't run: a wrong option or value, a file that can't be read, or an output file that already exists |

An option that is unknown, repeated or without its value gives code 2. So does one that would have no effect, such as `--memory` without `--manifest`.

## Choosing a model

`record` and `verify` need exactly one of these. `verify --replay none` runs no model, so it takes none. `tiles` takes all but `--manifest`. [`embed`](#embed) and [`verify-vectors`](#verify-vectors) take only a Hugging Face model or `--synthetic`, and `verify-vectors --replay none` takes none.

| Options | Model |
| --- | --- |
| `--model-dir DIR` | [stories260K](models.md#llama2c-models), from a directory that holds `stories260K.bin` and `tok512.bin`; both are checked by SHA-256 |
| `--model FILE --tokenizer FILE` | a llama2.c model |
| `--model FILE --config FILE --tokenizer FILE` | a Hugging Face Llama or Qwen3: a `.safetensors` file, or the `model.safetensors.index.json` of [weights in several files](models.md#weights-in-several-files) |
| `--synthetic` | a small built-in test model with random weights, which needs no download |
| `--manifest FILE --tiles DIR\|URL` | a model split with [`tiles`](#tiles), from a directory or an [https address](tiles.md#tiles-from-a-web-server) |

With `--manifest`, these also apply:

| Option | Meaning |
| --- | --- |
| `--memory BYTES` | the memory budget (default: no limit) |
| `--download-dir DIR` | with an address, where to [keep downloaded tiles](tiles.md#tiles-from-a-web-server) (default: `dotproof/tiles` in your cache directory) |
| `--tile-cache BYTES` | keep recently used tiles in memory, up to this size |

[Tiles and memory budgets](tiles.md) explains the concepts.

## keygen

Creates `signing-key.json` and `public-key.json` in a directory. It never overwrites an existing key.

```sh
dotproof keygen --out keys
```

| Option | Meaning |
| --- | --- |
| `--out DIR` | where to write the two files |
| `--password-env VAR` | encrypt the signing key under the password in environment variable `VAR` |

Every command that reads a signing key also takes `--password-env`. See [Encrypted signing keys](keys.md#encrypted-signing-keys).

## record

Runs a model and writes a sealed receipt.

```sh
# From model files
dotproof record --key keys/signing-key.json --model-dir models \
  --prompt "Once upon a time" --out story.receipt.json

dotproof record --key keys/signing-key.json \
  --model model.safetensors --config config.json --tokenizer tokenizer.json \
  --prompt "Gravity is" --steps 64 --out gravity.receipt.json

# From tiles, within a memory budget
dotproof record --key keys/signing-key.json --manifest story.manifest.json --tiles tiles --memory 200k \
  --tokenizer models/tok512.bin --prompt "Once upon a time" --steps 48 --out tiled.receipt.json
```

| Option | Meaning |
| --- | --- |
| `--key FILE`, `--out FILE` | the signing key and the receipt to write |
| `--force` | overwrite the receipt if it already exists |
| `--prompt TEXT` or `--tokens "1 2 3"` | the prompt, as text or as token ids; with `--manifest`, text also needs `--tokenizer FILE` |
| `--steps N` | the most tokens to generate (default: 256) |
| `--temperature-q16 N` | sampling temperature times 65536 (default: 0, greedy) |
| `--seed N` | the sampler's seed; required, and not 0, when the temperature is above 0 |
| `--stop-tokens 0,2` | stop at these token ids instead of the model's own |
| `--no-stop-at-bos` | don't stop at any token |
| `--activations 8\|16` | [activation rounding](arithmetic.md#activation-rounding) (default: 16 for Hugging Face models, otherwise 8); a manifest already fixes it |
| `--path P`, `--threads N` | the CPU path and the number of threads |
| `--trust FILE` | with `--manifest`, the public key that must have signed it (default: the `--key` key) |
| `--rotations F1,F2`, `--revocations F1,F2` | with `--manifest`, resolve trust in the manifest's key |

A receipt recorded from tiles is the same as one recorded from the model file.

## verify

Checks one or more receipts against a trusted public key. See [Verification](receipts.md#verification).

```sh
# Recompute every step
dotproof verify --trust keys/public-key.json --model-dir models story.receipt.json

# Recompute the first step, step 17 and the last step
dotproof verify --trust keys/public-key.json --model-dir models --replay steps --at 0,17,-1 story.receipt.json

# Recompute random steps from tiles, within a memory budget
dotproof verify --trust keys/public-key.json --manifest story.manifest.json --tiles tiles --memory 200k \
  --replay spot tiled.receipt.json

# Check the signatures and the chain only
dotproof verify --trust keys/public-key.json --replay none story.receipt.json
```

| Option | Meaning |
| --- | --- |
| `--trust FILE` | the signer's public key; with `--manifest`, it must have signed the manifest too |
| `--replay full\|spot\|steps\|none` | how much to recompute (default: `full`); `spot` picks random steps |
| `--at 0,5,-1` | with `--replay steps`, the steps to recompute; negative numbers count from the end |
| `--spot-macs N` | with `--replay spot`, the most multiply-adds to spend (default: a quarter of the whole run's) |
| `--spot-seed N` | with `--replay spot`, the seed that picks the steps (default: random) |
| `--rotations F1,F2` | [key rotations](keys.md#key-rotation) that extend trust from the `--trust` key |
| `--revocations F1,F2` | [revocation lists](keys.md#revocation) from the `--trust` key |
| `--links F1,F2` | [links](receipts.md#links) between the receipts, in the same order as the receipts |
| `--timestamps F1,F2`, `--blocks FILE` | [timestamp proofs](receipts.md#timestamps) and the block headers to check them against |
| `--min-difficulty N` | the least Bitcoin difficulty a block header must show (default: 10 trillion) |
| `--path P`, `--threads N` | the CPU path and the number of threads |
| `--verbose` | list every check, not only the failures |

Every receipt must come from the model given, so verify receipts from different models separately. `--synthetic` covers all of DotProof's built-in test models.

## embed

Turns texts into vectors for search. It needs a model made for that, such as [Qwen3-Embedding-0.6B](models.md#qwen3-embedding-06b).

```sh
# The texts to search, one JSON object on each line: {"id": "a1", "text": "..."}
dotproof embed --model model.safetensors --config config.json --tokenizer tokenizer.json \
  --texts passages.jsonl --max-tokens 2048 --threads 4 --out vectors.jsonl

# A search query, in the form this model expects
dotproof embed --model model.safetensors --config config.json --tokenizer tokenizer.json \
  --text $'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:how do I check a signature' \
  --out query.jsonl

# With a signed receipt for the vectors
dotproof embed --model model.safetensors --config config.json --tokenizer tokenizer.json \
  --texts passages.jsonl --max-tokens 2048 --threads 4 --out vectors.jsonl \
  --key keys/signing-key.json --receipt vectors.receipt.json
```

| Option | Meaning |
| --- | --- |
| `--out FILE` | the file to write |
| `--receipt FILE`, `--key FILE` | also write a [receipt for the vectors](receipts.md#receipts-for-vectors), sealed with this signing key |
| `--force` | overwrite the vectors and the receipt if they already exist |
| `--texts FILE` or `--text TEXT` | the texts, or a single one; ids must be different, and other fields are ignored |
| `--max-tokens N` | cut longer texts to N tokens, keeping the token that ends them; without it, a text that is too long for the model is an error |
| `--activations 8\|16` | [activation rounding](arithmetic.md#activation-rounding) (default: 16 for Hugging Face models, otherwise 8) |
| `--path P`, `--threads N` | the CPU path and the number of threads; each thread works on a text of its own |

The output has a line for each text, in the same order:

```json
{"id":"a1","tokens":212,"vector":[-71804,20515,...]}
```

- **Numbers.** The vector holds the model's values times 65536, as whole numbers. It isn't scaled to length 1, so compare vectors by cosine similarity.
- **Checking.** The same model files, texts and options give the same file, byte for byte, on every machine. `embed` prints its SHA-256, so you can run the command again and compare. To let others check your vectors, write a receipt and give them that, the vectors, the texts and your public key. They run [`verify-vectors`](#verify-vectors).
- **Comparing.** Only compare vectors made with the same model and the same `--activations`. `embed` prints the integer model's hash, which covers both.
- **Memory.** Besides the model, each thread needs room for its longest text. With Qwen3-Embedding-0.6B that is about 0.5 GB for 2,048 tokens, so set `--max-tokens` if some texts are very long.
- **Many texts.** A receipt takes about 350 bytes for each text, so one can cover roughly 300,000. `embed --receipt` refuses more before it runs the model. Split them into several files.

## verify-vectors

Checks a file of vectors against its receipt. See [Receipts for vectors](receipts.md#receipts-for-vectors).

```sh
# Recompute every vector
dotproof verify-vectors --trust keys/public-key.json \
  --model model.safetensors --config config.json --tokenizer tokenizer.json \
  --texts passages.jsonl --vectors vectors.jsonl --threads 4 vectors.receipt.json

# Recompute 50 random ones
dotproof verify-vectors --trust keys/public-key.json \
  --model model.safetensors --config config.json --tokenizer tokenizer.json \
  --texts passages.jsonl --vectors vectors.jsonl --replay spot --spot-texts 50 vectors.receipt.json

# Check only the signatures, and that the vectors are the receipt's
dotproof verify-vectors --trust keys/public-key.json --replay none --vectors vectors.jsonl vectors.receipt.json
```

| Option | Meaning |
| --- | --- |
| `--trust FILE` | the signer's public key |
| `--vectors FILE` | the vectors: all of the receipt's, in the same order |
| `--texts FILE` or `--text TEXT` | the texts, as `embed` got them; optional with `--replay none`, which then checks them too |
| `--replay full\|spot\|none` | how much to recompute (default: `full`); `spot` picks random vectors |
| `--spot-texts N` | with `--replay spot`, how many vectors to recompute (default: 20) |
| `--spot-seed N` | with `--replay spot`, the seed that picks them (default: random) |
| `--rotations F1,F2`, `--revocations F1,F2` | [key rotations](keys.md#key-rotation) and [revocation lists](keys.md#revocation), as for [`verify`](#verify) |
| `--timestamps FILE`, `--blocks FILE` | a [timestamp proof](receipts.md#timestamps) for the receipt and the block headers to check it against |
| `--min-difficulty N` | the least Bitcoin difficulty a block header must show (default: 10 trillion) |
| `--path P`, `--threads N` | the CPU path and the number of threads |
| `--verbose` | list every check, not only the failures |

- **Order of the checks.** The signatures, the vectors and the texts are checked first. The model is loaded only if they pass, so a wrong file fails quickly.
- **Settings.** The receipt says which `--max-tokens` and `--activations` were used, so they aren't options here.
- **Spacing.** The lines of the vector file may be spaced differently from what `embed` writes. A line with any other field than `id`, `tokens` and `vector` fails, because the receipt says nothing about it.

## rotate

Hands trust from one signing key to another. Both keys sign the statement.

```sh
dotproof keygen --out newkeys
dotproof rotate --old-key keys/signing-key.json --new-key newkeys/signing-key.json --out rotation.json
```

If both key files are encrypted, they must use the same password.

## revoke

Writes a list of revoked key ids, signed by the key that issues it. The new list doesn't include the ids of an earlier one, so give each list its own file. `keygen` and `record` print key ids.

```sh
dotproof revoke --key keys/signing-key.json --revoke <key-id> --out revocation.json
```

`--revoke` takes several ids separated by commas.

## link

States that one receipt follows another.

```sh
dotproof link --key keys/signing-key.json --previous first.receipt.json --next second.receipt.json --out link.json
```

## stamp and upgrade

`stamp` sends a hash to public OpenTimestamps calendars and writes `FILE.ots` next to each file. `upgrade` completes the proof once it is in a Bitcoin block, usually some hours later. It exits with code 1 while any proof is still waiting.

```sh
dotproof stamp story.receipt.json
dotproof upgrade story.receipt.json.ots
```

`--calendars URL,URL` names calendars. `stamp` uses them instead of the public ones. `upgrade` asks them as well as the public ones, but only if the timestamp waits for them. Besides these two commands, only [`--tiles` with an address](tiles.md#tiles-from-a-web-server) uses the network.

`upgrade` sends each request once and at most 32 for each file, because a file from someone else can name any number of them. A timestamp made by `stamp` needs four. Calendars named with `--calendars` count towards the 32 and are asked first. `upgrade` says how many requests it skipped.

## tiles

Splits a model into tiles and, with `--key`, writes a signed manifest.

```sh
dotproof tiles --model-dir models --tile-bytes 4096 \
  --key keys/signing-key.json --manifest story.manifest.json --out tiles

# A Hugging Face model
dotproof tiles --model model.safetensors --config config.json --tokenizer tokenizer.json \
  --key keys/signing-key.json --manifest model.manifest.json --out model-tiles
```

The manifest also keeps the model's own [stop tokens](models.md#stop-tokens). The whole int8 model must fit in memory while it is split.

| Option | Meaning |
| --- | --- |
| `--out DIR` | where to write the tiles |
| `--tile-bytes N` | the largest tile, in bytes, from 64 to 67108864 (default: 262144) |
| `--key FILE`, `--manifest FILE` | the signing key and the manifest to write |
| `--force` | overwrite the manifest if it already exists; a directory of tiles can be used again without it |
| `--activations 8\|16` | the activation rounding the manifest fixes for every run (default: 16 for Hugging Face models, otherwise 8) |

## plan

Shows what a run would need under a budget. It exits with code 1 if the run doesn't fit.

```sh
dotproof plan --manifest story.manifest.json --prompt-tokens 5 --steps 48 --memory 200k
```

| Option | Meaning |
| --- | --- |
| `--manifest FILE` | the model's manifest; its signatures are not checked here |
| `--prompt-tokens N` or `--tokens "1 2 3"` | the length of the prompt |
| `--steps N` | the most tokens to generate (default: 256) |
| `--memory BYTES` | the memory budget |
| `--max-macs N` | the most multiply-adds the run may do |
| `--sampling` | plan for a temperature above 0 |
| `--threads N` | the number of threads (default: 1); each needs a little memory, so give the same as for the run |

## verify-manifest

Checks a manifest's signatures and layout, and every tile when `--tiles` is given, with a directory or an [https address](tiles.md#tiles-from-a-web-server).

```sh
dotproof verify-manifest --trust keys/public-key.json --tiles tiles story.manifest.json
```

It also takes `--download-dir`, `--tile-cache`, `--rotations`, `--revocations` and `--verbose`.

## check-contract

Checks that a [contract](contracts.md) keeps to its own policy, and shows the most a run can cost and send. It exits with code 1 if the contract doesn't.

```sh
dotproof check-contract reply.contract.json
```

`--verbose` also lists each step, the tool it calls and how sensitive its result is.

## verify-run

Checks the signed record of a contract's run. See [Verifying a run](contracts.md#verifying-a-run).

```sh
dotproof verify-run --trust keys/public-key.json --contract reply.contract.json \
  --receipts draft.receipt.json reply.run.json
```

| Option | Meaning |
| --- | --- |
| `--trust FILE` | the public key that must have signed the record and the receipts |
| `--contract FILE` | the contract you expect |
| `--receipts F1,F2` | the receipts of the run's model calls, in any order; each must belong to a call |

It also takes `--rotations`, `--revocations` and `--verbose`. It runs no model, so check the receipts with [`verify`](#verify) too.

## seal-release

Signs a list of NuGet packages and everything in them. See [Release seals](releases.md).

```sh
dotproof seal-release --key release-key/signing-key.json --out Example.1.0.0.release.json \
  Example.1.0.0.nupkg Example.Tool.1.0.0.nupkg
```

| Option | Meaning |
| --- | --- |
| `--key FILE`, `--out FILE` | the signing key and the seal to write |
| `--force` | overwrite the seal if it already exists |

Give the packages as they were built, before nuget.org adds its signature. They must have the same version and name the same commit. The command prints that commit, and each package's SHA-256.

## verify-release

Checks packages against a release's seal. It exits with code 1 if the seal isn't valid or a package isn't a sealed one.

```sh
dotproof verify-release --trust release-public-key.json --seal Example.1.0.0.release.json example.1.0.0.nupkg
```

| Option | Meaning |
| --- | --- |
| `--trust FILE` | the public key of the release's signer |
| `--seal FILE` | the release seal |
| `--version V` | fail unless the release is this version, with its build metadata if it has any |
| `--commit HASH` | fail unless the release is from this commit, given as the full hash |
| `--all` | fail unless every package of the release is given |

It also takes `--rotations`, `--revocations` and `--verbose`. Packages downloaded from nuget.org pass with the signature that it adds, but that signature [isn't checked](releases.md#what-is-checked).
