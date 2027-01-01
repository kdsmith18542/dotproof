# File and hash formats

This page lists DotProof's formats and the rules that decide which version applies.

## Arithmetic versions

The arithmetic's name is part of the model hash, and of every receipt and manifest.

| Name | Meaning |
| --- | --- |
| `dotproof-int/1` | 8-bit activations with llama2.c's [settings](models.md#model-settings) |
| `dotproof-int/2` | 8-bit activations with any other settings |
| `dotproof-int/3` | 16-bit activations with any settings |

`dotproof-int/1` and `dotproof-int/2` use the same arithmetic. The second name says that the settings are listed.

## Receipt and manifest versions

| Format | Used when |
| --- | --- |
| `dotproof-receipt/1` | the arithmetic is `dotproof-int/1` and the run stops at BOS or at no token |
| `dotproof-receipt/2` | any other run; the header lists the settings and the stop tokens |
| `dotproof-manifest/1` | the arithmetic is `dotproof-int/1` and the model stops at BOS |
| `dotproof-manifest/2` | any other model; adds the settings, the head size and the stop tokens |

A run or model fits exactly one version, and a file that claims another is rejected.

- Stop tokens are listed in ascending order without repeats. The list can be empty.
- `dotproof-receipt/1` gives `bos` as the stop reason, and `dotproof-receipt/2` gives `stop_token`.
- A head size other than dim / heads, and a true `qk_norm`, need `dotproof-int/2` or `/3`. DotProof 0.1.0-preview.1 refuses both, because it can't run them.
- Activation bits aren't listed, because the arithmetic's name determines them.

## Other files

| Format | File |
| --- | --- |
| `dotproof-vector-receipt/1` | [receipt for vectors](receipts.md#receipts-for-vectors) |
| `dotproof-public-key/1` | public key |
| `dotproof-signing-key/1` | signing key, plain text |
| `dotproof-signing-key-encrypted/1` | [encrypted signing key](keys.md#encrypted-signing-keys) |
| `dotproof-key-rotation/1` | [key rotation](keys.md#key-rotation) |
| `dotproof-key-revocations/1` | [revocation list](keys.md#revocation) |
| `dotproof-receipt-link/1` | [receipt link](receipts.md#links) |
| `dotproof-contract/1` | [contract](contracts.md) |
| `dotproof-contract-run/1` | [record of a contract's run](contracts.md#verifying-a-run) |
| `dotproof-release/1` | [release seal](releases.md) |

## Record hashes

Every record hash is SHA-256 over a binary encoding. The encoding starts with a tag that names the record and its version, such as `dotproof/receipt/1/step`. Integers are little-endian, tags, names, byte strings and lists have a 32-bit length in front, and SHA-256 digests are written as their 32 bytes.

A step's logits are hashed as little-endian int32 values in Q16.16, one per vocabulary entry.

## Checkpoint hash

Receipts and manifests record the SHA-256 of the checkpoint file as `model_sha256`. For [weights in several files](models.md#weights-in-several-files), it is the SHA-256 of a list with one line per shard, sorted by name in ASCII order: the shard's SHA-256 in lower-case hex, two spaces, its name and a line feed. In a folder that holds only that model, this prints the same hash on Linux:

```sh
LC_ALL=C; sha256sum model-*.safetensors | sha256sum
```

The index isn't part of the hash, because each shard lists its own tensors.

## Model hash

The model hash is SHA-256 over these parts in order, all little-endian:

1. For `dotproof-int/2` and `/3` only: the arithmetic's name in ASCII.
2. Eight int32: dim, hidden dim, layers, heads, key/value heads, vocabulary size, context length, and 1 if the classifier shares the embedding, otherwise 0.
3. For `dotproof-int/2` and `/3` only: the head size, rotary base, pair layout (0 interleaved, 1 half) and QK norm (0 or 1) as int32, then ε in Q32.32 as int64.
4. The tensors: `embedding`; then for each layer `attention_norm`, `wq`, `wk`, `wv`, `wo`, with query and key norms `q_norm` and `k_norm`, `ffn_norm`, `w1`, `w2`, `w3`; then `final_norm` and `classifier`. A matrix is its int8 values followed by its int64 row scales. A norm is its int32 gains.

The tiles hold the same tensor bytes in the same order, so the hash can be recomputed from the tiles alone. Stop tokens aren't part of the model hash.

## Seals

A seal signs a tag, the signer's key id and the hash of the statement, with both ML-DSA-65 and Ed25519. ML-DSA-65 uses hedged signing. Each kind of statement has its own tag and ML-DSA context, so a seal for one can't be used for another.

| Statement | Tag | ML-DSA context |
| --- | --- | --- |
| Receipt | `dotproof/receipt/1/seal` | `dotproof-receipt/1` |
| Manifest | `dotproof/manifest/1/seal` | `dotproof-manifest/1` |
| Rotation | `dotproof/rotation/1/seal` | `dotproof-rotation/1` |
| Revocation | `dotproof/revocation/1/seal` | `dotproof-revocation/1` |
| Link | `dotproof/receipt-link/1/seal` | `dotproof-receipt-link/1` |
| Contract run | `dotproof/contract-run/1/seal` | `dotproof-contract-run/1` |
| Release | `dotproof/release/1/seal` | `dotproof-release/1` |
| Receipt for vectors | `dotproof/vector-receipt/1/seal` | `dotproof-vector-receipt/1` |

Version 2 receipts and manifests use the same seal tags and contexts, because the hash they sign already differs.

## Receipts for vectors

The hash of a receipt for vectors uses the encoding under [Record hashes](#record-hashes), with the tag `dotproof/vector-receipt/1/body`. Its contents are, in this order:

1. The arithmetic's name in ASCII, with its length in front.
2. SHA-256 of the checkpoint, of the tokenizer and of the integer model.
3. The settings: rotary base as int32, pair layout as one byte (0 interleaved, 1 half), ε in Q32.32 as int64, and QK norm as one byte (0 or 1).
4. `max_tokens` and `dimensions` as int32. `max_tokens` is 0 if there was no limit.
5. The number of texts as 32 bits, then for each text: its id in UTF-8 with the length in front, SHA-256 of the text, the number of tokens as int32, SHA-256 of the tokens and SHA-256 of the vector.

The file holds this hash as `receipt_sha256`, and the seal signs it. The hashes of a text's parts have no tag and no length in front:

- **Text.** The whole text in UTF-8, also if it was cut. A text that isn't valid Unicode is refused.
- **Tokens.** The tokens the model got, each a little-endian int32. They include the ones the tokenizer adds.
- **Vector.** The numbers, each a little-endian int32 in Q16.16, as logits are hashed in receipts for runs.

A receipt has at least one text, every id is different, and every text has at least one token and no more than `max_tokens`, unless that is 0. The settings must belong to the arithmetic named. A file that breaks a rule is refused.

## Contracts and runs

These use the encoding under [Record hashes](#record-hashes). Types are numbered `text` 0, `integer` 1, `boolean` 2, `tokens` 3. Sensitivities are numbered `public` 0, `internal` 1, `personal` 2, `secret` 3. Effects are the sum of `read` 1, `write` 2, `send` 4, `declassify` 8. Each of these is one byte, amounts are 64-bit, and counts and limits are 32-bit.

| Hash | Tag | Contents |
| --- | --- | --- |
| Value | `dotproof/contract/1/value` | type; the written form in UTF-8 |
| Tool | `dotproof/contract/1/tool` | name; parameters (name, type); result's type and sensitivity; effects; cost limit; call limit; 0, or 1 with the model's hash and token limit |
| Contract | `dotproof/contract/1/body` | name; policy (cost limit, most sensitive data sent, effects); tool hashes; inputs (name, type, sensitivity); steps (id, tool, arguments) |
| Run | `dotproof/contract-run/1/body` | contract hash; input hashes; calls (step, result's hash, cost, and 0, or 1 with the receipt's head) |

- An argument is the parameter's name, then 0 with a constant's type and written form, 1 with an input's name, or 2 with a step's id.
- A value's written form is the text itself, a decimal number, `true` or `false`, or token ids separated by single spaces.
- Names are 1 to 64 of `a-z`, `0-9`, dot, hyphen and underscore.
- A contract has at most 256 tools, 256 inputs and 1024 steps, and a tool has at most 16 parameters. Amounts go up to a billion dollars.

## Releases

A release's hash uses the encoding under [Record hashes](#record-hashes), with the tag `dotproof/release/1/body`. Its contents are the version, the commit, and the packages (id, size, SHA-256, files). A file is its path, size and SHA-256. Sizes are 64-bit.

- A package's size and SHA-256 are those of the `.nupkg` file without NuGet's `.signature.p7s`. Without it means: the signature's data, at the end of the archive's files, and its entry, at the end of the directory, are taken out, and the end record gets the directory's new position, size and number of entries. That gives the file as it was before it was signed. The signature is refused if its entry or its header has a comment or an extra field, or if the two disagree.
- Files are listed with their uncompressed size and contents. Every file in the archive is listed.
- Packages are in ascending order of their ids and files in ascending order of their paths, both compared as ASCII. Two that differ only in case are refused.
- A version is the one in the package's `.nuspec`, up to 128 characters, with its build metadata if it has any, such as `1.0.0+build5`.
- A commit is 40 or 64 lowercase hex digits. Paths are relative, up to 1024 printable ASCII characters, with `/` between folders.
- A release has at most 256 packages, and a package at most 10,000 files.

## Encrypted signing keys

The file holds the KDF name, the salt, the iteration count, the nonce, the ciphertext, the tag and the key id. The key id is also the AES-GCM associated data. Iteration counts above 5,000,000 are refused.
