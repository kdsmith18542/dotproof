# Receipts

This page is about receipts for runs, which generate text. [Receipts for vectors](#receipts-for-vectors) have a section of their own.

A receipt records one generation run as a hash chain. A seal signs the chain's last hash, called the head. Because DotProof's arithmetic is bit-exact, anyone with the model files, the signer's public key and the receipt can recompute the run and must get the same logits and tokens.

## Contents

| Record | What it holds |
| --- | --- |
| Header | the arithmetic version; SHA-256 of the checkpoint, the tokenizer and the integer model; the model's settings; temperature and seed; stop tokens; the token limit; the prompt's tokens |
| Step, one per generated token | the step's index and position, the input token, SHA-256 of the step's logits, and the token picked |
| End | the number of steps, and why the run stopped: a stop token, the token limit or a full context |

Each step and the end record also cover the hash of the record before them, so changing, adding, removing or reordering a record changes the head. Receipts are JSON files. Reading one recomputes every hash and rejects the file if a hash differs, or if a field is unknown or there twice.

[File and hash formats](formats.md) describes the encoding and the format versions.

## Signatures

A seal is two signatures over the same message: ML-DSA-65 (FIPS 204) and Ed25519 (RFC 8032). A receipt verifies only if both are valid, so a forger would have to break both. ML-DSA-65 protects receipts against quantum computers.

Signing and verifying use [BouncyCastle](https://www.bouncycastle.org/) and need no operating system support. The signatures add about 3.4 KB to a receipt, and the public keys about 2 KB.

## Verification

The verifier trusts only the public keys it is given. The key inside a receipt is never trusted by itself. Every verification checks the key, both signatures and the structure of the chain: positions, inputs, step count and stop reason. A replay then checks the model files, the settings and the integer model against the header, and recomputes steps:

| Mode | Cost | What it catches |
| --- | --- | --- |
| `none` | needs no model | changes by anyone without the signing key |
| `steps` | one pass over the preceding tokens for each chosen step | a false step among those chosen, even if the signer lied |
| `full` | the same arithmetic as the original run, in batches | a false step anywhere, even if the signer lied |

For spot checks, choose steps the signer can't predict. [`--replay spot`](command-line.md#verify) picks random ones.

A full replay already knows every token, so it runs up to 128 of them per pass instead of one at a time. This doesn't weaken the check: steps are compared in order, and a position's logits don't depend on later tokens, so a false token fails at its own step.

## What a receipt doesn't show

- Where the prompt came from, or what happened to the text afterwards.
- When the run happened. A [timestamp](#timestamps) can show by when the receipt existed.
- That it is the signer's only receipt, or where it falls in a sequence. [Links](#links) can state an order.

## Receipts for vectors

[`dotproof embed`](command-line.md#embed) can write a receipt for the vectors it makes. It states which vector the model gave for each text. The same arithmetic makes those vectors the same on every machine, so [`dotproof verify-vectors`](command-line.md#verify-vectors) can make them again and compare them bit for bit.

```sh
dotproof embed --model model.safetensors --config config.json --tokenizer tokenizer.json \
  --texts passages.jsonl --out vectors.jsonl --key keys/signing-key.json --receipt vectors.receipt.json

dotproof verify-vectors --trust keys/public-key.json --model model.safetensors --config config.json --tokenizer tokenizer.json \
  --texts passages.jsonl --vectors vectors.jsonl vectors.receipt.json
```

| Part | What it holds |
| --- | --- |
| Header | the arithmetic version; SHA-256 of the checkpoint, the tokenizer and the integer model; the model's settings; the token limit that longer texts were cut to; how many numbers a vector has |
| Each text, in order | its id, the number of tokens, and SHA-256 of the whole text, of its tokens and of its vector |

One hash covers all of it, and the seal signs that hash with the same two [signatures](#signatures). The seal is of its own kind, so it can't be used for a run or the other way round.

| Mode | Needs | What it catches |
| --- | --- | --- |
| `none` | the vectors, and the texts if you want them checked | changes by anyone without the signing key |
| `spot` | also the texts and the model | a false vector among those picked, even if the signer lied |
| `full` | also the texts and the model | a false vector anywhere, even if the signer lied |

Every mode checks that all the vectors are the receipt's, in number, order and value.

**Chance of a miss.** A spot check finds a signer's false vectors only if it picks one of them. If a share p of the vectors is false, picking n of them misses all with a chance of about (1 - p)^n. With the default of 20, that is 36% if 5% are false, and 1.2% if 20% are. With 100, it is 0.6% if 5% are. A single false vector among many is likely to be missed, so use `full` if one matters.

What such a receipt doesn't show:

- **Whether the vectors are any good.** It shows which model made them, not that they suit your search.
- **Where the texts came from**, or that the list is complete.
- **When they were made.** A [timestamp](#timestamps) works for these receipts too, with `verify-vectors --timestamps`.

**Privacy.** The receipt holds ids and hashes, not the texts. That doesn't make the texts secret: anyone can hash a guess and compare, which is easy for a short text such as a name or a yes or no. The ids can be read as they are.

## Links

A link statement states that one receipt follows another. It holds both receipts' heads and is sealed like a receipt. The receipts themselves don't change, so existing ones can be linked.

```sh
dotproof link --key keys/signing-key.json \
  --previous first.receipt.json --next second.receipt.json --out link.json
dotproof verify --trust keys/public-key.json --links link.json \
  --model-dir models first.receipt.json second.receipt.json
```

`verify --links` requires one link between each consecutive pair of receipts, in the order given, each sealed by a trusted key. That key can differ from the one that signed the receipts.

A link shows that its signer asserted this order. It doesn't show when the receipts were made, and the signer can also seal a different sequence.

## Timestamps

An [OpenTimestamps](https://opentimestamps.org/) proof shows that a receipt file existed before a certain Bitcoin block was mined. It is a separate `.ots` file next to the receipt, which doesn't change.

```sh
# Writes story.receipt.json.ots
dotproof stamp story.receipt.json

# Some hours later: completes the proof and names the block
dotproof upgrade story.receipt.json.ots

dotproof verify --trust keys/public-key.json --model-dir models \
  --timestamps story.receipt.json.ots --blocks blocks.txt story.receipt.json
```

A timestamp covers the file's exact bytes. Saving the receipt again with other spacing or line endings breaks the match.

### Block headers

`blocks.txt` holds the headers of the blocks the proofs name, one per line: the height, then the header in hex. With a Bitcoin Core node, this adds block `$H`:

```sh
echo "$H $(bitcoin-cli getblockheader $(bitcoin-cli getblockhash $H) false)" >> blocks.txt
```

The verifier trusts this list as it trusts the public key. Take the headers from your own node, or compare two independent sources, and prefer blocks with at least six more on top. As a safeguard, a header must show a difficulty of at least 10 trillion. `--min-difficulty` changes that limit.

### What a timestamp proves

| Question | Answer |
| --- | --- |
| What does it prove? | This exact file, with its signatures, existed by the block's time, which is accurate to about two hours. |
| What doesn't it prove? | The earliest time: an old receipt can be stamped today. To show that a run is new, have the verifier choose something unpredictable for its prompt. A timestamp also says nothing about who made the file. |
| What if a signing key is stolen? | A thief can sign new receipts, but can't place them in a block that is already mined. |
| Who must be trusted? | Whoever supplied the block headers. The calendar servers can lose or delay an unfinished proof, but can't make a false one. |
| Is it safe against quantum computers? | A proof relies on SHA-256 and proof of work, not on signatures. Fitting another file to an existing block would still take about 2^128 steps. |

### Compatibility and privacy

- The files are standard `.ots` files, so other OpenTimestamps clients can create, complete and check them. `stamp` works on any file.
- SHA-256 is the only hash DotProof accepts in a proof.
- With `--timestamps`, every receipt must have a finished proof, and every proof must belong to one of the receipts.
- `stamp` posts a hash of the file's hash and a random number to four public calendars. `upgrade` contacts only those calendars' operators, and calendars named with `--calendars`. `verify` works offline.
