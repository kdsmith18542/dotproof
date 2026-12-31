# DotProof

Bit-exact integer LLM kernels for .NET 11, with signed receipts that anyone can re-run to check a result.

DotProof runs quantized model layers using integer arithmetic only. Integer addition gives the same answer in any order, so every CPU (x64, Arm64) and WebAssembly produces the same bits. Because of that, a receipt for any decode step can be recomputed and checked on a different machine.

Built so far: integer kernels, a conformance harness, a budget planner and tile store, hash-chained receipts signed with both ML-DSA-65 (post-quantum) and Ed25519, and a verifier. Planned but not started: an F# contract compiler for typed plan and tool contracts.

## Status

| Gate | Goal | State |
| --- | --- | --- |
| 0 | int8 matmul bit-identical across ISAs | Done |
| 1 | Fixed-point RMSNorm, softmax, SiLU, RoPE | Done |
| 2 | One small model end to end, identical tokens on x64 and Arm64 | Done, for stories260K and SmolLM2-135M |
| 3 | Receipts and verifier | Done |
| 4 | Budget planner, tile store, signed manifests | Done, with tiles in a local directory or memory |

Added since Gate 4: [model settings and stop tokens](#model-settings-and-stop-tokens) in hashes, manifests and receipts, [Hugging Face Llama weights](#hugging-face-models) from safetensors files, [16-bit activations](#16-bit-activations), [SmolLM2's tokenizer](#hugging-face-tokenizer), [SmolLM2-135M end to end](#smollm2-135m), a [tile cache](#gate-4), [encrypted signing keys](#encrypted-signing-keys), [key rotation](#key-rotation), [revocation](#revocation), [receipt links](#receipt-links) and [timestamps](#timestamps).

Not built yet:

- the F# contract compiler
- Hugging Face tokenizers other than SmolLM2's kind
- tiles and manifests for a Hugging Face model from the Gate 4 runner; the Gate 3 runner records and verifies its receipts
- checkpoints split over several safetensors files, and formats other than safetensors and llama2.c's legacy float32 one
- a network tile store and prefetching
- any way to fetch or expire a revocation list, or to use its date
- a tagged release or published packages

## Gate 0

`Int8MatMul` computes `C[M,N] = A[M,K] x B[K,N]` with int8 inputs and exact int32 outputs on seven paths:

| Path | Hardware | Method |
| --- | --- | --- |
| Scalar | any | reference loop |
| Avx2 | x64 | sign-extend to int16, then `vpmaddwd` (avoids the saturating `vpmaddubsw`) |
| AvxVnni | x64 with AVX-VNNI | `vpdpbusd` on `x XOR 0x80`, minus a `128 x sum(y)` correction |
| AdvSimd | Arm64 | widening multiply, pairwise widening add |
| ArmDot | Arm64 with dot product | `sdot` |
| Avx512Vnni | x64 with AVX-512 VNNI, .NET 11 or later | 512-bit `vpdpbusd`, same offset and correction as AvxVnni; the last partial 64-byte step is done in-vector with the already-counted bytes of A zeroed |
| PackedSimd | WebAssembly with SIMD128 (on by default for browser-wasm) | sign-extend to int16, then `i32x4.dot_i16x8_s`; relaxed SIMD's int8 dot product is not used, because engines may give different results for it |

Results are exact for K up to 131,071 (`K x 128 x 128 < 2^31`).

The vector paths work in blocks: each step computes a 2 x 4 tile of C from 4 KiB slices of K, so rows are loaded once per tile instead of once per output and stay in cache. `Multiply` has an overload with `maxThreads` that splits C into tiles across up to that many threads (the default is the calling thread only; small multiplies stay on one thread). Each output is computed whole by one thread, and integer sums are exact, so the result is bit-identical to Scalar for any thread count and any scheduling. Scalar stays the plain reference loop.

`tests/DotProof.Kernels.Tests/gate0-golden.json` holds SHA-256 hashes of the scalar results. CI runs every supported path on x64 Linux, Arm64 Linux, macOS (Intel) and Windows, and on .NET for WebAssembly under Node.js (once interpreted, once compiled ahead of time), and checks each one against the same hashes. Each CI machine must have the paths its architecture always has (`--require`), and a final job checks that all seven paths ran somewhere. AVX-VNNI and AVX-512 VNNI depend on which x64 CPU the runner gets, so if no runner had one of them, that job warns instead of failing. A separate nightly run repeats the machine checks on Apple silicon, outside pull requests.

```sh
dotnet run -c Release --project tools/DotProof.Gate0           # hashes per path + throughput
dotnet run -c Release --project tools/DotProof.Gate0 -- --require Scalar,Avx2   # fail if a path is missing here
dotnet run -c Release --project tools/DotProof.Gate0 -- --golden   # regenerate golden hashes
dotnet test -c Release
```

The test runner doesn't run on WebAssembly, so the WebAssembly jobs run the Gate 0 runner with `--check` (compare every path with the golden hashes) and `--sweep` (the same length, extreme-value and blocking checks the tests make). `tools/DotProof.Gate0.Wasm` builds that runner for browser-wasm, and needs the `wasm-tools` workload; it is not in the solution, so `dotnet build` and `dotnet test` don't need the workload.

```sh
dotnet workload install wasm-tools
dotnet publish tools/DotProof.Gate0.Wasm -c Release -o artifacts/wasm        # add -p:RunAOTCompilation=true for AOT
node artifacts/wasm/wwwroot/run.mjs -in tests/DotProof.Kernels.Tests/gate0-golden.json=/work/golden.json \
  -- --require Scalar,PackedSimd --check /work/golden.json --sweep
```

## Gate 1

Fixed-point versions of the other operations in a Llama-style layer. They use integer arithmetic only, with no floating point anywhere, so every CPU gives the same bits.

| Format | Type | Value | Used for |
| --- | --- | --- | --- |
| Q16.16 | `int` | raw / 2^16, range ±32768, step about 1.5e-5 | activations in and out of RMSNorm, SiLU and RoPE; RMSNorm gains; softmax logits |
| Q2.30 | `int` | raw / 2^30 (1.0 is 2^30) | softmax probabilities |
| Q32.32 | `long` | raw / 2^32 | the RMSNorm epsilon (1e-5 is 42950) |

| Operation | Method | Max error vs double |
| --- | --- | --- |
| `RmsNorm.Apply` | exact 128-bit sum of squares, exact integer square root, one 32-bit reciprocal per vector | 0.5 Q16.16 steps |
| `Softmax.Apply` | subtract the max, e^x from a 256-entry table of 2^(j/256) plus a cubic, divide by the sum | 0.52 Q30 steps |
| `Silu.Apply` | x · 1/(1 + e^-x) with the same e^x | 0.5 Q16.16 steps |
| `Rope.Apply` | angle = position × frequency modulo 2^64 turns (exact wrap), cos/sin from a 1024-entry Q40 table plus a Taylor step | 0.5 Q16.16 steps |

Every result is rounded half up (add half a step, then shift right) and clamped to the int32 range. `RopeTable` holds the frequencies base^(-2i/d) for one head size and base, and supports both pair layouts (`Interleaved`, as in the original Llama code, and `Half`, as in Hugging Face Llama and Qwen).

The lookup tables (2^(j/256), cos and sin, RoPE frequencies) are built at startup with 128-bit `BigInteger` arithmetic, so they are the same everywhere; tests also check that the 2^(j/256) table is correctly rounded and that the cos and sin tables have their exact symmetries. These operations are linear in their input, so they have one scalar implementation and no per-ISA paths.

`tests/DotProof.Kernels.Tests/gate1-golden.json` holds SHA-256 hashes of 31 cases (the tables, normal inputs, zeros, int32 extremes, positions up to 2^31 − 1). CI runs them on every machine, and checks each operation against a double-precision reference, with limits just above the errors in the table: 0.51 Q16.16 steps, and 1 Q30 step for softmax.

```sh
dotnet run -c Release --project tools/DotProof.Gate1                  # hashes, accuracy, timings
dotnet run -c Release --project tools/DotProof.Gate1 -- --check tests/DotProof.Kernels.Tests/gate1-golden.json
dotnet run -c Release --project tools/DotProof.Gate1 -- --golden      # regenerate golden hashes
```

## Gate 2

One small model end to end: [stories260K](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K), a 260K-parameter Llama 2 trained on TinyStories (dim 64, 5 layers, 8 heads with 4 KV heads, 512-token vocabulary, 512-token context), with its tokenizer `tok512.bin`. Both are MIT licensed and small (about 1 MB), so CI downloads them from Hugging Face and checks each file by SHA-256 instead of storing them in the repository.

`src/DotProof.Model` runs it with integer arithmetic only:

| Step | How |
| --- | --- |
| Load | llama2.c's legacy float32 checkpoint (version 0); the RoPE tables in the file are skipped and computed by Gate 1 |
| Weights | int8 per output row: q = round(127 · w / max\|w\|), half away from zero, and a scale max\|w\| / 127 kept as an int64 with 48 fraction bits, all computed exactly from the float bits. Norm gains become Q16.16 |
| Activations | Q16.16. Before each matrix multiply, every row is quantized to int8 against its own max\|x\|, so batching rows never changes a result. Models with [16-bit activations](#16-bit-activations) round each row more finely |
| Matrix multiply | `Int8MatMul` on the chosen path; each int32 sum is rescaled with one 64 × 64-bit multiply and a rounded division |
| Attention | exact q·k, scaled by 1/sqrt(head size), Gate 1 softmax, exact sum of p·v; both sums on the chosen path (see [Attention](#attention)) |
| Other | Gate 1 RMSNorm, RoPE, SiLU · gate, saturating residual adds. ε, the rotary base and the pair layout are [model settings](#model-settings-and-stop-tokens); llama2.c models use 1e-5, 10000 and interleaved pairs |
| Tokenizer | llama2.c's byte-pair encoding and decoding, with merge scores compared through integer keys made from their float bits |
| Sampling | greedy (lowest token id on a tie), or temperature sampling: Gate 1 softmax and llama2.c's xorshift generator, all in integers |

`tests/DotProof.Kernels.Tests/gate2-golden.json` holds, for five cases (greedy, two sampled, an empty prompt, and a run to the full 512-token context), the tokens, the decoded text and a SHA-256 of every step's logits. The Gate 2 runner checks every supported path against it, plus a threaded run and a prompt run one token at a time, and reports how far the integer logits are from the float model's (run in double precision); that comparison is informational, because the float model is not bit-exact across machines. A small synthetic model with pinned hashes is built in, so the tests cover the whole pipeline even where the model can't be downloaded.

```sh
dotnet run -c Release --project tools/DotProof.Gate2 -- --fetch --check tests/DotProof.Kernels.Tests/gate2-golden.json --compare-float 128
dotnet run -c Release --project tools/DotProof.Gate2 -- --golden      # regenerate the golden file
DOTPROOF_MODEL_DIR=$PWD/models dotnet test -c Release                # include the real model in the tests
dotnet run -c Release --project tools/DotProof.Gate2 -- --model other.bin --tokenizer tok.bin --prompt "Hi" --steps 64   # any legacy llama2.c model
```

`tools/DotProof.Gate2.Wasm` builds the same runner for WebAssembly, as for Gate 0. It can't download, so pass the files in with `-in`.

### 16-bit activations

Rounding each activation row to int8 costs far more accuracy than rounding the weights does. `dotproof-int/3` rounds activations to 16 bits instead and keeps everything else: the same int8 weights, the same int8 multiply on every path, the same fixed-point steps.

1. **Round.** x (Q16.16) becomes X = round(x / 2^s), half up, with the smallest s from 0 that keeps \|X\| at most 32,639 across the row. A row with every value under 0.498 isn't rounded at all; in any other the largest \|X\| is at least 16,320, where int8 has 127.
2. **Split.** X = 256 · high + low exactly, with both halves in int8. 32,639 is 127 · 256 + 127, the largest value that leaves both halves at most 127.
3. **Multiply.** The two halves are two neighbouring rows of one int8 multiply, so the weights are read once for both. acc = 256 · Σ w · high + Σ w · low is exactly Σ w · X.
4. **Rescale.** y = acc · 2^s · scale, rounded half up to Q16.16 and clamped to int32.

- **Exact for any input.** Each half is an ordinary int8 row, so its sums fit in int32 up to the same K of 131,071. acc is below 2^40 and acc · scale below 2^103, inside the 128 bits it is computed in. The tests compare every path with big-integer arithmetic, including the widest row at the largest values.
- **Speed.** It does twice the multiply-adds in the matrices. Because the step is a power of two, it needs none of the 8-bit form's divisions, which wins most of that time back on CPUs with int8 dot products; see [SmolLM2-135M](#smollm2-135m) for timings. The planner counts the extra work and buffers.
- **Who uses it.** Hugging Face models, unless told otherwise; llama2.c models keep 8 bits, so nothing about them changes. `--activations 8` or `16` picks either one in the Gate 2 runner (with `--model`), Gate 3's `record`, Gate 4's `tiles` and the SmolLM2 runner. In the library it is an argument of `HuggingFaceLlama.ParseConfig`, or `QuantizedModel.WithActivationBits`.
- **Receipts.** The arithmetic's name says which rounding a run used, and the model hash starts with that name, so [neither can pass as the other](#model-settings-and-stop-tokens). Gate 3's `verify` replays each receipt in the arithmetic it names; `--verbose` shows it.

### Attention

Attention's work grows with the text, so at long context it is most of a run. `Attention` computes its two sums, q·k for each position and Σ p·v, on the same paths as `Int8MatMul`, and gives the same bits on each. Scalar is the reference, plain loops over 128-bit sums. The vector paths multiply int32 pairs into int64 lanes (`vpmuldq`, `smlal` or `i64x2.extmul`), at 256 bits for Avx2 and AvxVnni, 512 for Avx512Vnni and 128 for the others.

- **q·k.** Products of Q16.16 values can overflow a 64-bit sum, though only for activations far larger than a model produces. The vector loop tracks the largest key it reads, and if that bound allows an overflow it computes the scores again with each key split into 16-bit halves, which can't overflow.
- **p·v.** Softmax's weights add up to about 1, so this sum always fits in 64 bits, at any context length.
- **Threads.** Heads don't depend on each other, so `maxThreads` also splits attention by head, and a prompt batch by rows as well. Each thread holds its own scores and weights (8 bytes per position), which the planner counts.

The tests compare every path with Scalar at every width up to 40, on values up to the int32 limits, on sums at ±2^63, on one head of 131,070 elements and on 2^20 positions. The WebAssembly jobs run the same comparison through the Gate 0 runner's `--sweep`.

## Gate 3

Receipts and a verifier, in `src/DotProof.Receipts`. A receipt records one generation run as a hash chain, and a seal signs the chain's last hash. Anyone with the model, the signer's public key and the receipt can recompute every step on their own machine, and because the arithmetic is bit-exact, the logits and tokens they get must match the receipt exactly.

| Record | What it holds |
| --- | --- |
| Header | the arithmetic version (`dotproof-int/1`, or `dotproof-int/2` or `/3` with the model's settings), SHA-256 of the checkpoint, the tokenizer and the integer model built from it, temperature (Q16.16), seed, the tokens that stop the run (BOS for a llama2.c model), the token limit and the prompt tokens |
| Step (one per generated token) | the previous record's hash, step index, position, input token, SHA-256 of that step's logits (int32, as Gate 2 hashes them) and the token picked |
| End | the previous record's hash, the step count and why the run stopped: a stop token, the token limit or a full context |

Each record's hash is SHA-256 over a fixed binary encoding that starts with a tag naming the record (`dotproof/receipt/1/step` and so on), so changing, adding, removing or reordering any record changes the end record's hash, the head. Receipts are written as JSON with every hash stored next to its record; reading a receipt recomputes them all and rejects the file if any differs, if a field is unknown, or if the format isn't `dotproof-receipt/1` or `dotproof-receipt/2` (see [Model settings and stop tokens](#model-settings-and-stop-tokens)).

**Signatures.** The seal is two signatures over the same message (a seal tag, the key id and the head): ML-DSA-65 (FIPS 204, hedged, with context `dotproof-receipt/1`) and Ed25519 (RFC 8032). A receipt verifies only if both are valid, so forging one means breaking both: ML-DSA-65 keeps receipts safe from a future quantum computer, and Ed25519 keeps them safe if a flaw turns up in the much newer ML-DSA. The key id is SHA-256 over both public keys, so neither half can be swapped out. Both run in managed code ([BouncyCastle](https://www.bouncycastle.org/) for .NET, MIT licensed), because .NET's own ML-DSA needs OpenSSL 3.5 or recent Windows, is missing on macOS and WebAssembly, and .NET has no Ed25519. The tests pin known answers from fixed seeds that two other libraries (dilithium-py and pyca/cryptography) agree with. The two signatures add about 3.4 KB to a receipt, and the two public keys about 2 KB.

**Verifying.** The verifier trusts only public keys it is given; the key inside a receipt is checked against them and never trusted by itself. It checks the key, both signatures and the chain's structure (positions, inputs, step count and stop reason must be what a real run writes), then that the model files, settings and integer model match the header, and then replays:

| Mode | Cost | Catches |
| --- | --- | --- |
| `none` | no model needed | any change by someone without the signing key |
| `steps` | one forward pass over the prefix per chosen step | a false step among those chosen, even if the signer lied |
| `full` | the original run's arithmetic, but in batches, so less time (see below) | a false step anywhere, even if the signer lied |

Signatures alone show who vouched for a run; only replay shows the run is true. Spot checks are cheap enough to pick a few random steps from each receipt.

**Full replay in batches.** A run has to finish one token before it can start the next. A verifier already has every token, so a full replay feeds the receipt's own tokens through the model up to 128 at a time and computes the logits at each generated token's position. That is as strict as generating the run again:

- **Each step stands on checked ones.** Steps are compared in order, logits hash first, then the sampler's pick. If every step before one matched, its input is exactly what a real run would have had there, so its logits and token are the real run's.
- **Later tokens can't help a false one.** Attention only looks back, so a position's logits don't depend on the tokens after it in the batch. A false token fails at its own step, even if the signer computed every later step honestly from it. The failure names the same first false step as before.
- **Sampling and stopping are checked too.** The sampler starts from the receipt's seed and draws once per step, as in the run. The structure check has already made sure that the run stops where the receipt says and why: no earlier stop token, within the token limit and the context.
- **Same bits, little memory.** Batching never changes a bit. Logits are computed one position at a time, so a replay holds one row of them, as a run does. Its smallest memory budget is the same as the run's.

The tests falsify every step of five runs in three ways (the token, the logits hash, and the token with all later steps recomputed from it) and compare each verdict and message with those of a verifier that generates the run again.

**What Gate 3 doesn't cover yet.** A receipt proves what the model computed for a prompt, not where the prompt came from or what happened to the text afterwards. A receipt holds no time itself, but a proof next to it can show by when it existed (see [Timestamps](#timestamps)). Key rotation and revocation (below) can add and remove trust, but only a pinned root can revoke. A signing key file is plain text unless keygen encrypts it (see Encrypted signing keys below), so keep a plain one private (keygen makes it readable only by you on Unix; on Windows there is no such protection). Receipts don't chain by themselves, though sealed link statements can chain them (see Receipt links). Budget plans and manifests are Gate 4.

The Gate 3 runner records receipts for three synthetic models (one with its own settings and stop tokens, and that one again with 16-bit activations) and every Gate 2 case on every supported path, checks they are identical and match `tests/DotProof.Kernels.Tests/gate3-golden.json`, verifies each in all three modes, and checks that 44 kinds of tampered receipt are rejected, including false receipts re-signed with the trusted key. In CI every machine (x64, Arm64, macOS, Windows, WebAssembly) uploads its receipts, and three other runners replay all of them.

```sh
dotnet run -c Release --project tools/DotProof.Gate3 -- --check tests/DotProof.Kernels.Tests/gate3-golden.json   # model from the Gate 2 runner's --fetch
dotnet run -c Release --project tools/DotProof.Gate3 -- --golden        # regenerate the golden file
dotnet run -c Release --project tools/DotProof.Gate3 -- keygen --out keys
dotnet run -c Release --project tools/DotProof.Gate3 -- record --key keys/signing-key.json --model-dir models --prompt "Once upon a time" --out story.receipt.json
dotnet run -c Release --project tools/DotProof.Gate3 -- verify --trust keys/public-key.json --model-dir models story.receipt.json
dotnet run -c Release --project tools/DotProof.Gate3 -- verify --trust keys/public-key.json --model-dir models --replay steps --at 0,17,-1 story.receipt.json
```

`tools/DotProof.Gate3.Wasm` builds the same runner for WebAssembly; its `run.mjs` also takes `-outdir` to copy the receipts out.

## Gate 4

A tile store, signed manifests and a budget planner, in `src/DotProof.Model` and `src/DotProof.Receipts`. Together they let a machine with less memory than the model run it, bit for bit, and let anyone check that the weights it streamed are the ones the publisher signed.

**Tiles.** A model is cut into tiles of at most a chosen size (256 KiB by default; the conformance runs use 1 KiB and 4 KiB so small models still have many). Each matrix becomes tiles of whole int8 rows followed by tiles of its int64 row scales, and each norm becomes tiles of int32 gains. A tile's id is the SHA-256 of its bytes, so a store can only lose or damage a tile, never swap in another: every tile read is checked against its id and expected length. Tensors appear in a fixed order (`embedding`, then `layers.{l}.attention_norm`, `wq`, `wk`, `wv`, `wo`, `ffn_norm`, `w1`, `w2`, `w3` for each layer, `final_norm`, `classifier`), and the integer model's Gate 3 hash can be recomputed from the tiles alone.

**Manifests.** A manifest (`dotproof-manifest/1`, or `/2` for a model with [its own settings or stop tokens](#model-settings-and-stop-tokens)) lists the model config, the tile size, the checkpoint, tokenizer and integer-model hashes, and every tensor's shape and tile ids in order. It is sealed exactly like a receipt, with both ML-DSA-65 and Ed25519 and the same keys, but over its own tag (`dotproof/manifest/1/seal`) and ML-DSA context (`dotproof-manifest/1`), so a receipt seal can never pass as a manifest seal or the other way round. Verifying a manifest checks the trusted key, both signatures and that the layout is the one DotProof writes for that config; given a tile store it also reads every tile and checks the integer-model hash. Receipt files are unchanged from Gate 3: a receipt recorded from tiles is byte-identical to one recorded from the checkpoint, and the verifier can replay it from tiles.

**Planner.** Given a manifest, a run (prompt length, tokens to generate, sampling or not, threads) and a budget (bytes and, optionally, multiply-adds), the planner keeps as many layers in memory as fit, then batches as many prompt tokens per forward pass as fit, and sizes the key/value cache to the positions the run can actually reach. Layers that don't fit are streamed through one layer-sized buffer. It predicts exactly the bytes held, the multiply-adds done and the bytes read from the store, and the tests check those numbers against what the run really allocates and reads. A verifier's full replay is planned the same way, except that generated tokens share batches too, so streamed layers are read once per batch instead of once per token. If nothing fits it says how much memory the smallest plan needs; with a compute limit it says how many tokens fit. Every plan gives the same bits. The planner also picks spot-check steps for a verifier: random steps (from the verifier's own seed) until a compute budget is used up.

**Cache.** A `CachingTileStore` wraps any store with a byte-bounded in-memory LRU cache: a tile read through it — the pass that hashes the integer model, each streamed layer load, a later receipt checked in the same process — is served from memory instead of the store, and the least recently used tile is evicted first. The planner's predicted reads are unchanged, because the `TileReader` still counts every tile it is handed, cache hits included; the cache reports how many tiles and bytes it actually fetched underneath. The Gate 4 runner's `--tile-cache BYTES` turns it on for `record`, `verify` and `verify-manifest`, sharing one cache across every receipt an invocation checks. A tile larger than the cache, or larger than the caller's buffer, is never cached, and a missing tile is never counted or cached. A cached tile is still checked against its manifest id by the `TileReader` on every use, so a cache cannot change the bits either; the tests check that two runs through one cache give the pinned receipt head while the second reads nothing from the underlying store.

Memory counts DotProof's own large arrays, not the .NET runtime or the tokenizer. A tile cache isn't counted either: its bytes come on top of the budget.

**What Gate 4 doesn't cover yet.** A manifest says which weights a key vouched for, not that the weights are any good or where the checkpoint came from. Tiles are fetched from a local directory or memory; there is no network store or prefetching. The in-memory cache (above) can save re-reading streamed layers from the underlying store within a process, but when two or more layers are streamed, each is still loaded into the layer buffer on every forward pass.

The Gate 4 runner tiles the three synthetic models and stories260K, checks the manifests match `tests/DotProof.Kernels.Tests/gate4-golden.json`, runs and replays every resident-layer count and several batch sizes on every supported path and checks the logits, memory, multiply-adds and store reads, sweeps budgets to check the planner picks the largest plan that fits, rejects 31 kinds of tampered manifest and damaged store, and records receipts from tiles at the smallest budget that must equal Gate 3's. In CI every machine uploads its signed manifests and receipts, and three other runners verify them all against tiles they build themselves.

```sh
dotnet run -c Release --project tools/DotProof.Gate4 -- --check tests/DotProof.Kernels.Tests/gate4-golden.json   # model from the Gate 2 runner's --fetch
dotnet run -c Release --project tools/DotProof.Gate4 -- tiles --model-dir models --tile-bytes 4096 --key keys/signing-key.json --manifest story.manifest.json --out tiles
dotnet run -c Release --project tools/DotProof.Gate4 -- plan --manifest story.manifest.json --prompt-tokens 5 --steps 48 --memory 200k   # stories260K needs 166 KB this way, streaming every layer
dotnet run -c Release --project tools/DotProof.Gate4 -- verify-manifest --trust keys/public-key.json --tiles tiles story.manifest.json
dotnet run -c Release --project tools/DotProof.Gate4 -- record --key keys/signing-key.json --manifest story.manifest.json --tiles tiles --tokenizer models/tok512.bin --prompt "Once upon a time" --steps 48 --memory 200k --out story.receipt.json
dotnet run -c Release --project tools/DotProof.Gate4 -- verify --trust keys/public-key.json --manifest story.manifest.json --tiles tiles --memory 200k --replay spot story.receipt.json
dotnet run -c Release --project tools/DotProof.Gate4 -- verify --trust keys/public-key.json --manifest story.manifest.json --tiles tiles --memory 200k --tile-cache 1m story.receipt.json   # tiles served from an in-memory cache
dotnet run -c Release --project tools/DotProof.Gate4 -- verify-manifest --trust keys/public-key.json --rotations rotation.json --revocations revocation.json --tiles tiles story.manifest.json   # trust resolved from the pinned root through rotations, minus revocations
```

Keys come from the Gate 3 runner's `keygen`. `tools/DotProof.Gate4.Wasm` builds the same runner for WebAssembly; its `run.mjs` takes `-outdir` to copy the manifests out.

Every runner stops with exit code 2 on an option its command doesn't take, an option given twice or an option without its value, so a mistyped `--revocations` can't pass as a check that was made. `--links` belongs to the Gate 3 runner's `verify`; the Gate 4 runner rejects it.

## Model settings and stop tokens

Some settings change what a model computes but show up in none of its tensors. The model's hash has to cover them, or the same weights run two ways would look like one model.

| Setting | llama2.c models | SmolLM2-135M |
| --- | --- | --- |
| Rotary base | 10000 | 100000 |
| RoPE pair layout | interleaved | half, as in Hugging Face files |
| RMSNorm ε | 42950 / 2^32 (1e-5) | 42950 / 2^32 (1e-5) |
| Stop tokens | 1 (BOS) | 0 |

There are two versions of the receipt and manifest formats and of the model hash, and which one applies follows from the model and the run:

| | Version 1 | Version 2 |
| --- | --- | --- |
| Arithmetic and model hash | `dotproof-int/1`: llama2.c's settings, which the name stands for | `dotproof-int/2`: any other settings, hashed with the weights. `dotproof-int/3`: [16-bit activations](#16-bit-activations) with any settings, hashed the same way |
| Receipt | `dotproof-receipt/1`: `dotproof-int/1`, stopping at BOS or at no token | `dotproof-receipt/2`: any other run; the header lists the settings and the stop tokens |
| Manifest | `dotproof-manifest/1`: `dotproof-int/1`, stopping at BOS | `dotproof-manifest/2`: any other model; adds the settings, head size and stop tokens |

Version 1 is unchanged, so every existing hash, receipt and manifest stays valid, and llama2.c models still get version 1. The arithmetic itself is the same in `dotproof-int/1` and `/2`; `/3` differs in how it rounds activations. A model or run fits exactly one version and one name, and a file that claims another is rejected. The version is part of the tag on every hashed record and at the start of the model hash, so a hash or seal for one never fits the other. Verifiers built before version 2 reject its files, and those built before `dotproof-int/3` reject receipts and manifests that name it.

- **Model hash.** `dotproof-int/2` hashes the ASCII bytes `dotproof-int/2`, the same eight int32 sizes as version 1, then the head size, rotary base, pair layout (0 interleaved, 1 half) and QK norm (0) as int32 and ε in Q32.32 as int64, then the tensors as before. All are little-endian. `dotproof-int/3` is the same with its own name in front, so the same weights have a different hash in each arithmetic.
- **Activation bits.** The name stands for them, so no file lists them separately and nothing can contradict it. The weights are the same integers either way, and so are the tiles.
- **Stop tokens.** A list of token ids in ascending order without repeats, or empty. They don't affect the logits, so they are not in the model hash. The receipt records the list the run used and gives `stop_token` as the reason when it stopped at one; the manifest records the model's own list, which `record` uses unless told otherwise.
- **Kept for later models.** The head size must be dim / heads and `qk_norm` must be false for now. They are in the formats because Qwen3 needs both, so supporting it won't need a third version.

[Hugging Face models](#hugging-face-models) carry their settings in `config.json`. A llama2.c checkpoint doesn't record its settings, so the library takes them as an argument (`QuantizedModel.FromCheckpoint(checkpoint, settings)`), and the runners assume llama2.c's. `record` takes `--stop-tokens 0,2` in both runners.

The tests check that each setting changes the model hash and the logits, that Hugging Face's row order with half-split pairs gives the same bits as the original order with interleaved ones, that the checked-in Gate 3 receipt still verifies and is written back unchanged, and that changing any setting, the version or the stop tokens is caught.

## Hugging Face models

`QuantizedModel.FromSafetensors(file, config)` loads a Llama model as Hugging Face publishes it: the weights from one `.safetensors` file (BF16 or F32), the shape, settings and stop tokens from its `config.json`.

```csharp
HuggingFaceLlama llama = HuggingFaceLlama.ParseConfig(File.ReadAllBytes("config.json"));
using SafetensorsFile file = SafetensorsFile.Open("model.safetensors");
QuantizedModel model = QuantizedModel.FromSafetensors(file, llama.Config);   // file.Sha256() is the checkpoint hash for a receipt
```

- **Memory.** Only the header is read at first, then about a megabyte of weights at a time, so the file can be larger than 2 GB or than memory. The int8 model does have to fit.
- **Same bits.** A model has the same integer hash whichever format its weights come from. BF16 widens to float32 exactly, and everything after that is the arithmetic of [Gate 2](#gate-2). Hugging Face files use half-split rotary pairs, so these models are never `dotproof-int/1`: they are `dotproof-int/3`, or `dotproof-int/2` with `--activations 8`.
- **Broken files.** The header must be strict JSON of at most 100 MB with no repeated name, each tensor's size must match its shape, and the tensors must cover the rest of the file exactly, with no gap, overlap or leftover. NaN and infinity are refused.
- **Other models.** The file must hold exactly the tensors the config describes. A config that asks for something DotProof doesn't compute is refused, not approximated: another model type or activation, biases, scaled rotary embeddings, a head size other than dim / heads, or quantized weights.

The Gate 2 runner loads such a model and prints its shape, settings and hashes. Given the model's `tokenizer.json` as well, it runs a prompt on every supported path and checks they agree.

```sh
dotnet run -c Release --project tools/DotProof.Gate2 -- --model model.safetensors --config config.json
dotnet run -c Release --project tools/DotProof.Gate2 -- --model model.safetensors --config config.json --tokenizer tokenizer.json --prompt "Gravity is" --steps 64
```

Add `--compare-float N` to compare N greedy steps with the float model. The Gate 3 runner's `record` and `verify` take the same three files, and `record` stops at the model's own stop tokens unless told otherwise:

```sh
dotnet run -c Release --project tools/DotProof.Gate3 -- record --key keys/signing-key.json --model model.safetensors --config config.json --tokenizer tokenizer.json --prompt "Gravity is" --steps 64 --out gravity.receipt.json
dotnet run -c Release --project tools/DotProof.Gate3 -- verify --trust keys/public-key.json --model model.safetensors --config config.json --tokenizer tokenizer.json gravity.receipt.json
```

The tests and the Gate 2 runner load the synthetic model with its own settings from safetensors files and check it against the pinned hashes, on every machine CI has.

## Hugging Face tokenizer

`ByteLevelTokenizer` reads the `tokenizer.json` that comes with SmolLM2 and gives the token ids Hugging Face's own tokenizers library gives.

```csharp
ByteLevelTokenizer tokenizer = ByteLevelTokenizer.Parse(File.ReadAllBytes("tokenizer.json"), llama.Config.VocabSize);
int[] prompt = tokenizer.Encode("Gravity is");   // no start token is added, as in Hugging Face's library
string text = tokenizer.Decode(prompt);          // special tokens are left out unless asked for
```

- **Rules.** Special tokens written in the text become their own ids, each digit stands alone, GPT-2's pattern splits the rest, and each piece is merged from its UTF-8 bytes in the order the file lists. Text from someone you don't trust can therefore contain special tokens, as it can with Hugging Face's library.
- **Characters without a token.** SmolLM2's vocabulary has no token for six control characters (U+0004, U+0006, U+0013, U+0014, U+0016, U+001D) or for anything in planes 4 to 11, which Unicode hasn't assigned. Hugging Face's library drops them silently; DotProof refuses the text, so a prompt is never shortened unnoticed.
- **Unicode.** .NET 11 sorts every character into letter, number, space or other exactly as tokenizers 0.22.1 does, and a test pins that. Library versions differ among themselves on characters newly added to Unicode: 1.0.1 counts 336 more as numbers, all in rare scripts.
- **Other tokenizers.** A file that is broken, or that asks for anything else (a normalizer, another way of splitting, dropout, an unknown token), is refused, because it would give other ids.

Receipts record token ids, not text, so the tokenizer decides what a prompt means but can't make a true receipt fail.

The test cases in `tests/DotProof.Kernels.Tests/byte-level-cases.json` come from Hugging Face's library (`byte-level-cases.py` makes them), for a small tokenizer in SmolLM2's format. With SmolLM2's own `tokenizer.json`, 38,843 texts (a million tokens, 42,788 different ids) gave the same ids as Hugging Face's library in a one-time check.

## SmolLM2-135M

The first general-purpose model DotProof runs: [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) (Apache 2.0), a 135M-parameter Llama (dim 576, 30 layers, 9 heads with 3 KV heads, 49,152-token vocabulary). `tools/DotProof.SmolLM2` downloads its three files (270 MB) from one pinned revision and checks each by SHA-256.

It runs with [16-bit activations](#16-bit-activations) unless told otherwise. `tests/DotProof.Kernels.Tests/smollm2-int3-golden.json` pins one greedy run, 64 tokens after "Gravity is": the integer model's hash, the tokens and the head of the receipt, which covers every step's logits. `smollm2-golden.json` pins the same run with 8-bit activations (`dotproof-int/2`), as it was before 16-bit ones existed. CI runs both on x64 and Arm64 Linux, on every path each has. All give the same receipts, each of which is then sealed with a throwaway key, verified by full replay and kept as a build artifact. The other jobs, WebAssembly included, stay on stories260K.

```sh
dotnet run -c Release --project tools/DotProof.SmolLM2 -- --fetch --check tests/DotProof.Kernels.Tests/smollm2-int3-golden.json
dotnet run -c Release --project tools/DotProof.SmolLM2 -- --activations 8 --check tests/DotProof.Kernels.Tests/smollm2-golden.json
dotnet run -c Release --project tools/DotProof.SmolLM2 -- --accuracy tests/DotProof.Kernels.Tests/smollm2-accuracy.txt --weights-only
dotnet run -c Release --project tools/DotProof.SmolLM2 -- --golden   # regenerate the golden file (add --activations 8 for the other one)
```

**Accuracy.** The third command feeds the same text to both integer models and to the original float weights in double precision, and asks each for the next token after every token. Hugging Face's transformers gives the same loss for the float weights to four decimals on every piece. The text is six short pieces written for this test: two essays, a story, instructions, Python code and arithmetic, 1,779 predictions in all.

| | Float weights | Only the weights rounded to int8 | DotProof, 16-bit activations (default) | DotProof, 8-bit activations |
| --- | --- | --- | --- | --- |
| Same top token as the float model | | 96.7% | 96.7% | 88.8% |
| Loss per token, nats | 2.2950 | 2.3011 | 2.3013 | 2.3695 |
| Perplexity | 9.92 | 9.99 | 9.99 | 10.69 |
| Next token right | 867 | 862 | 863 | 863 |

With 16-bit activations about one top choice in thirty differs from the float model, instead of one in nine, and perplexity rises 0.6% instead of 7.7%. What is left comes from rounding the weights to int8. Neither rounding much changes how often the model gets the text's next token right.

**Speed.** Tokens generated per second on GitHub's four-CPU runners, 8-bit → 16-bit activations, on ordinary text, best of two runs. The x64 machine was a Xeon 6975P-C with AVX-512 VNNI and the Arm64 one a Neoverse V3; other runners differ.

| Tokens already read | x64, 1 thread | x64, 4 threads | Arm64, 1 thread | Arm64, 4 threads |
| --- | --- | --- | --- | --- |
| 16 | 89 → 81 | 105 → 108 | 124 → 123 | 142 → 140 |
| 512 | 59 → 57 | 76 → 72 | 75 → 72 | 109 → 103 |
| 1,700 | 35 → 35 | 51 → 51 | 39 → 38 | 69 → 68 |

CPUs without int8 dot products lose more, older Arm64 ones most: 57 → 53 with Avx2 and 91 → 61 with AdvSimd (1 thread, 16 tokens read). 16-bit activations also need more scratch memory, about 1 MB for batches of 128 tokens.

**Verifying.** Seconds for a full check of a receipt, signatures included, [replayed in batches](#gate-3), 8-bit → 16-bit activations. Same machines, a 3-token prompt.

| Tokens in the receipt | x64, 1 thread | x64, 4 threads | Arm64, 1 thread | Arm64, 4 threads |
| --- | --- | --- | --- | --- |
| 64 | 0.39 → 0.38 | 0.34 → 0.29 | 0.37 → 0.41 | 0.25 → 0.21 |
| 512 | 3.7 → 3.6 | 2.8 → 2.5 | 3.9 → 4.2 | 2.2 → 1.9 |
| 1,700 | 18 → 18 | 12 → 11 | 22 → 23 | 9.9 → 9.0 |

## Encrypted signing keys

A signing key file can be encrypted under a password instead of stored in plain text (`dotproof-signing-key-encrypted/1`): PBKDF2-HMAC-SHA256 with 600,000 iterations and a random 32-byte salt derives an AES-256 key, and AES-GCM encrypts the two seeds with a random nonce. The salt, iteration count, nonce, tag and key id are in the file; the key id is also the GCM associated data, so editing any of them fails decryption, as does a wrong password, and an absurd iteration count in a tampered file is refused before any derivation. Derived keys and plaintext seeds are zeroed after use. Plain `dotproof-signing-key/1` files still read exactly as before, and a password supplied for one is ignored, so `--password-env` is safe to pass either way. Receipts and manifests are unchanged: the same key seals the same bytes whether its file was encrypted or not. The tests pin an encryption of the fixed Gate 3 key against ciphertext computed with Node's OpenSSL, and check that tampered salt, nonce, ciphertext, tag, key id, KDF name and iteration count are all rejected.

`keygen` encrypts only when asked, and the password is read from an environment variable, never from the command line (which shell history and process lists keep), so `--password-env` names the variable:

```sh
export DOTPROOF_SIGNING_KEY_PASSWORD='...'   # keep it secret, and keep it somewhere other than next to the key file
dotnet run -c Release --project tools/DotProof.Gate3 -- keygen --out keys --password-env DOTPROOF_SIGNING_KEY_PASSWORD
dotnet run -c Release --project tools/DotProof.Gate3 -- record --key keys/signing-key.json --password-env DOTPROOF_SIGNING_KEY_PASSWORD --model-dir models --prompt "Once upon a time" --out story.receipt.json
dotnet run -c Release --project tools/DotProof.Gate4 -- tiles --model-dir models --key keys/signing-key.json --password-env DOTPROOF_SIGNING_KEY_PASSWORD --manifest story.manifest.json --out tiles
```

Encryption protects a key file at rest only. The password's strength bounds it (PBKDF2 slows guessing, but a weak password can still be brute-forced offline from the file), and it is not key rotation or revocation: a password known to anyone who can read the running process's environment does not protect the key while it is in use.

## Key rotation

A signer can hand trust to a new key with a signed rotation statement (`dotproof-key-rotation/1`): the old key seals the new key's public keys and key id, and the new key co-seals the same statement, proving its holder cooperates. Both seals are ML-DSA-65 + Ed25519 in their own domain (`dotproof-rotation/1`), so no seal can be passed off as a receipt or manifest seal. A verifier pins a root key with `--trust` and passes rotation files with `--rotations`; trust resolves from the root through any chain of valid rotations, in any order, to a fixpoint — a receipt sealed by a rotated-to key then verifies exactly like one sealed by the root. A tampered rotation, one signed by an unpinned key, or one co-signed by the wrong key extends no trust. The tests check chains of three keys, receipts and manifests sealed by rotated keys, and every one of those tamperings.

```sh
dotnet run -c Release --project tools/DotProof.Gate3 -- keygen --out newkeys
dotnet run -c Release --project tools/DotProof.Gate3 -- rotate --old-key keys/signing-key.json --new-key newkeys/signing-key.json --out rotation.json
dotnet run -c Release --project tools/DotProof.Gate3 -- verify --trust keys/public-key.json --rotations rotation.json --model-dir models story.receipt.json
```

## Revocation

A pinned root can also revoke keys with a signed revocation list (`dotproof-key-revocations/1`): the root seals the key ids it revokes, in its own domain (`dotproof-revocation/1`), and a verifier passing the file with `--revocations` drops exactly those keys from the resolved trust set. Only a pinned root's revocation counts — a rotated-to or stranger key cannot revoke its root or anyone else, and a revocation with a broken seal changes nothing. Two uses are worth separating: revoking a compromised rotated-to key (its receipts stop verifying even though a rotation to it exists), and a root revoking itself as it retires in favour of its successor (the successor stays trusted; the retired root's own seals stop verifying). Revoking a root does not cascade: keys rotated-to from it stay trusted, so dropping a whole subtree means revoking each key in it, or unpinning the root. A compromised root can of course revoke the legitimate successor, or rotate to an attacker's key, indistinguishably from genuine statements — pin roots carefully, and treat anything a key you no longer control signs as no better than that key. The tests check both uses above, non-root and broken-seal revocations having no effect, and file tampering.

```sh
dotnet run -c Release --project tools/DotProof.Gate3 -- revoke --key keys/signing-key.json --revoke <compromised-key-id> --out revocation.json
dotnet run -c Release --project tools/DotProof.Gate3 -- verify --trust keys/public-key.json --rotations rotation.json --revocations revocation.json --model-dir models story.receipt.json
```

A revocation list is a snapshot a verifier must be given; DotProof does not fetch, date or expire one, so a revoked key's receipts still verify for any verifier that never sees (or ignores) the list. The mechanism proves who said what, not that everyone heard it. A list is a file, so `stamp` can already timestamp one (see [Timestamps](#timestamps)), but no verifier uses that time yet.

## Receipt links

Receipts can be chained without changing them: a link statement (`dotproof-receipt-link/1`) binds one receipt's head hash to the next receipt's, sealed by a signer in its own domain (`dotproof-receipt-link/1` — again, no seal crosses domains). The Gate 3 runner's `verify --links` checks, for the receipts in the order given, that there is one trusted-sealed link between each consecutive pair and that every link's heads are exactly those receipts' heads. The linking key need not be the receipts' signer — a pinned root, or a key resolved from it through rotations, can link receipts sealed by its successor. Old receipts link as well as new, since nothing in them changed.

```sh
dotnet run -c Release --project tools/DotProof.Gate3 -- link --key keys/signing-key.json --previous first.receipt.json --next second.receipt.json --out link.json
dotnet run -c Release --project tools/DotProof.Gate3 -- verify --trust keys/public-key.json --links link.json --model-dir models first.receipt.json second.receipt.json
```

A link proves the linking signer asserted this ordering — no one without that key can forge a link or quietly re-order a chained sequence. It does not prove when the receipts were issued ([timestamps](#timestamps) do that), and the signer could seal a competing link elsewhere; chaining makes a sequence tamper-evident, not the signer's only sequence. The tests check three-receipt chains, rotated linkers, wrong order, missing and self links, untrusted linkers, swapped heads, broken and cross-domain seals.

## Timestamps

A signer can write any time it likes, so a time inside a receipt would prove only what the signer claimed. Instead, a receipt file can have an [OpenTimestamps](https://opentimestamps.org/) proof next to it: steps that lead from the file's SHA-256 to the header of a Bitcoin block. The file must have existed before that block was mined. Nothing in a receipt changes, so every existing receipt can be timestamped, and still verifies without.

```sh
dotnet run -c Release --project tools/DotProof.Gate3 -- stamp story.receipt.json            # writes story.receipt.json.ots
dotnet run -c Release --project tools/DotProof.Gate3 -- upgrade story.receipt.json.ots      # some hours later: finishes it and names the block
dotnet run -c Release --project tools/DotProof.Gate3 -- verify --trust keys/public-key.json --model-dir models \
  --timestamps story.receipt.json.ots --blocks blocks.txt story.receipt.json
```

`blocks.txt` holds the headers of the blocks the proofs name, one per line: the height, then the header in hex. With a Bitcoin Core node, `echo "$H $(bitcoin-cli getblockheader $(bitcoin-cli getblockhash $H) false)" >> blocks.txt` adds block `$H`. The list is a trust input, like the public key: take it from your own node, or compare two sources that don't depend on each other. Prefer blocks with at least six more on top.

| Question | Answer |
| --- | --- |
| What does it prove? | This exact file, with its signatures, existed by the block's time. Miners set that time, so read it as good to about two hours. |
| What doesn't it prove? | The earliest time: an old receipt can be stamped today. To show that a run is new, have the verifier choose something unpredictable for its prompt. It also says nothing about who made the file; the seal does that. |
| What if a signing key is stolen? | A thief can sign new receipts, but can't get them into a block that is already mined. |
| Who must be trusted? | Whoever supplied the block headers. The calendar servers that collect hashes aren't trusted: they can lose a proof that isn't finished or delay it, but not make a false one. |
| Does it survive quantum computers? | A proof holds no signatures, only SHA-256 steps and the block's proof of work. A quantum computer would still need about 2^128 steps to fit another file to an existing block. |

That last row is why DotProof uses this and not an RFC 3161 time-stamp authority. An authority answers at once and to the second, but its answer is one organization's signature. The public ones we looked at sign with classical keys (DigiCert's responders use RSA-4096), so whoever breaks such a key, with a quantum computer or by theft, can backdate anything. The cost is waiting a few hours for a block.

**Details.** The files are the standard `.ots` format, so other OpenTimestamps clients can make, finish and check them too, and `stamp` works on any file. DotProof reads them strictly: SHA-256 is the only hash it accepts, though the format also allows SHA-1 and RIPEMD-160. A timestamp is over the file's exact bytes, so keep the receipt as it is; saving it again with other spacing or line endings breaks the match. With `--timestamps`, every receipt must have a finished proof and every proof must belong to one of the receipts. A header must also carry a real block's proof of work: a difficulty of at least 10 trillion, where Bitcoin's was about 127 trillion in December 2026. Inventing one would cost real mining, even for someone who fooled you about the source. `--min-difficulty` changes that, for test chains.

`stamp` and `upgrade` are the only commands that send anything over the network because of a receipt. `stamp` posts a hash of the file's hash and a random number to four public calendars (free, without an account, run by three parties); `upgrade` asks only calendars on those parties' domains, or ones named with `--calendars`, because an `.ots` file from someone else could name any address. `verify` stays offline. Only the Gate 3 runner has these commands, and they don't run on WebAssembly, where `verify --timestamps` does.

The tests check a proof made by OpenTimestamps' own Python library for a receipt that was already in this repository, follow real steps to the real header of Bitcoin's block 1, change every byte of the proof, and run `stamp` and `upgrade` against a stand-in calendar. They don't contact the public calendars.

## Building

The projects target `net11.0`. To build with only the .NET 10 SDK, add `-p:DotProofTfm=net10.0`.

## Package

`src/DotProof` packs `DotProof.Kernels`, `DotProof.Model` and `DotProof.Receipts` as one NuGet package, DotProof. It isn't published yet. Every other project is marked as not packable, so packing the solution gives only that one. The version is set once, in `Directory.Build.props`.

```sh
dotnet pack -c Release -o artifacts/packages
dotnet run -c Release --project tests/DotProof.PackageTest     # records and verifies a receipt with only the package installed
```

CI does both and checks the package's contents. NuGet keeps an unpacked copy in `artifacts/package-cache`; delete that folder before testing the same version again.

## License

Apache License 2.0. See [LICENSE](LICENSE).
