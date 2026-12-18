# DotProof

Bit-exact integer LLM kernels for .NET 11, with signed receipts that anyone can re-run to check a result.

DotProof runs quantized model layers using integer arithmetic only. Integer addition gives the same answer in any order, so every CPU (x64, Arm64) and WebAssembly produces the same bits. Because of that, a receipt for any decode step can be recomputed and checked on a different machine.

Planned components: integer kernels, a conformance harness, a budget planner and tile store, an F# contract compiler for typed plan and tool contracts, hash-chained receipts signed with both ML-DSA-65 (post-quantum) and Ed25519, and a verifier.

## Status

| Gate | Goal | State |
| --- | --- | --- |
| 0 | int8 matmul bit-identical across ISAs | In progress |
| 1 | Fixed-point RMSNorm, softmax, SiLU, RoPE | In progress |
| 2 | One small model end to end, identical tokens on x64 and Arm64 | In progress |
| 3 | Receipts and verifier | In progress |
| 4 | Budget planner, tile store, signed manifests | Not started |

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

`tests/DotProof.Kernels.Tests/gate0-golden.json` holds SHA-256 hashes of the scalar results. CI runs every supported path on x64 Linux, Arm64 Linux, macOS (Apple silicon) and Windows, and on .NET for WebAssembly under Node.js (once interpreted, once compiled ahead of time), and checks each one against the same hashes. Each CI machine must have the paths its architecture always has (`--require`), and a final job checks that all seven paths ran somewhere. AVX-VNNI and AVX-512 VNNI depend on which x64 CPU the runner gets, so if no runner had one of them, that job warns instead of failing.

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

`tests/DotProof.Kernels.Tests/gate1-golden.json` holds SHA-256 hashes of 31 cases (the tables, normal inputs, zeros, int32 extremes, positions up to 2^31 − 1). CI runs them on every machine, and checks each operation against a double-precision reference within the bounds above.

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
| Activations | Q16.16. Before each matrix multiply, every row is quantized to int8 against its own max\|x\|, so batching rows never changes a result |
| Matrix multiply | `Int8MatMul` on the chosen path; the int32 sums are rescaled with one 128-bit multiply and a rounded division |
| Attention | exact 128-bit q·k, scaled by 1/sqrt(head size), Gate 1 softmax, exact 128-bit sum of p·v |
| Other | Gate 1 RMSNorm (ε = 1e-5), interleaved RoPE with base 10000, SiLU · gate, saturating residual adds |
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

## Gate 3

Receipts and a verifier, in `src/DotProof.Receipts`. A receipt records one generation run as a hash chain, and a seal signs the chain's last hash. Anyone with the model, the signer's public key and the receipt can recompute every step on their own machine, and because the arithmetic is bit-exact, the logits and tokens they get must match the receipt exactly.

| Record | What it holds |
| --- | --- |
| Header | the arithmetic version (`dotproof-int/1`), SHA-256 of the checkpoint, the tokenizer and the integer model built from it, temperature (Q16.16), seed, whether BOS stops the run, the token limit and the prompt tokens |
| Step (one per generated token) | the previous record's hash, step index, position, input token, SHA-256 of that step's logits (int32, as Gate 2 hashes them) and the token picked |
| End | the previous record's hash, the step count and why the run stopped: BOS, the token limit or a full context |

Each record's hash is SHA-256 over a fixed binary encoding that starts with a tag naming the record (`dotproof/receipt/1/step` and so on), so changing, adding, removing or reordering any record changes the end record's hash, the head. Receipts are written as JSON with every hash stored next to its record; reading a receipt recomputes them all and rejects the file if any differs, if a field is unknown, or if the format isn't `dotproof-receipt/1`.

**Signatures.** The seal is two signatures over the same message (a seal tag, the key id and the head): ML-DSA-65 (FIPS 204, hedged, with context `dotproof-receipt/1`) and Ed25519 (RFC 8032). A receipt verifies only if both are valid, so forging one means breaking both: ML-DSA-65 keeps receipts safe from a future quantum computer, and Ed25519 keeps them safe if a flaw turns up in the much newer ML-DSA. The key id is SHA-256 over both public keys, so neither half can be swapped out. Both run in managed code ([BouncyCastle](https://www.bouncycastle.org/) for .NET, MIT licensed), because .NET's own ML-DSA needs OpenSSL 3.5 or recent Windows, is missing on macOS and WebAssembly, and .NET has no Ed25519. The tests pin known answers from fixed seeds that two other libraries (dilithium-py and pyca/cryptography) agree with. The two signatures add about 3.4 KB to a receipt, and the two public keys about 2 KB.

**Verifying.** The verifier trusts only public keys it is given; the key inside a receipt is checked against them and never trusted by itself. It checks the key, both signatures and the chain's structure (positions, inputs, step count and stop reason must be what a real run writes), then that the model files and integer model match the header, and then replays:

| Mode | Cost | Catches |
| --- | --- | --- |
| `none` | no model needed | any change by someone without the signing key |
| `steps` | one forward pass over the prefix per chosen step | a false step among those chosen, even if the signer lied |
| `full` | the same as the original run | a false step anywhere, even if the signer lied |

Signatures alone show who vouched for a run; only replay shows the run is true. Spot checks are cheap enough to pick a few random steps from each receipt.

**What Gate 3 doesn't cover yet.** A receipt proves what the model computed for a prompt, not where the prompt came from or what happened to the text afterwards. There is no timestamp, key rotation or revocation; the signing key file is not encrypted, so keep it private (keygen makes it readable only by you on Unix). Receipts don't chain to one another. Budget plans and manifests are Gate 4.

The Gate 3 runner records receipts for the synthetic model and every Gate 2 case on every supported path, checks they are identical and match `tests/DotProof.Kernels.Tests/gate3-golden.json`, verifies each in all three modes, and checks that 24 kinds of tampered receipt are rejected, including false receipts re-signed with the trusted key. In CI every machine (x64, Arm64, macOS, Windows, WebAssembly) uploads its receipts, and three other runners replay all of them.

```sh
dotnet run -c Release --project tools/DotProof.Gate3 -- --check tests/DotProof.Kernels.Tests/gate3-golden.json   # model from the Gate 2 runner's --fetch
dotnet run -c Release --project tools/DotProof.Gate3 -- --golden        # regenerate the golden file
dotnet run -c Release --project tools/DotProof.Gate3 -- keygen --out keys
dotnet run -c Release --project tools/DotProof.Gate3 -- record --key keys/signing-key.json --model-dir models --prompt "Once upon a time" --out story.receipt.json
dotnet run -c Release --project tools/DotProof.Gate3 -- verify --trust keys/public-key.json --model-dir models story.receipt.json
dotnet run -c Release --project tools/DotProof.Gate3 -- verify --trust keys/public-key.json --model-dir models --replay steps --at 0,17,-1 story.receipt.json
```

`tools/DotProof.Gate3.Wasm` builds the same runner for WebAssembly; its `run.mjs` also takes `-outdir` to copy the receipts out.

## Building

The projects target `net11.0`. To build with only the .NET 10 SDK, add `-p:DotProofTfm=net10.0`.

## License

Apache License 2.0. See [LICENSE](LICENSE).
