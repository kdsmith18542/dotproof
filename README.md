# DotProof

Bit-exact integer LLM kernels for .NET 11, with signed receipts that anyone can re-run to check a result.

DotProof runs quantized model layers using integer arithmetic only. Integer addition gives the same answer in any order, so every CPU (x64, Arm64, and later WebAssembly) produces the same bits. Because of that, a receipt for any decode step can be recomputed and checked on a different machine.

Planned components: integer kernels, a conformance harness, a budget planner and tile store, an F# contract compiler for typed plan and tool contracts, hash-chained receipts signed with ML-DSA (Ed25519 where post-quantum crypto isn't available), and a verifier.

## Status

| Gate | Goal | State |
| --- | --- | --- |
| 0 | int8 matmul bit-identical across ISAs | In progress |
| 1 | Fixed-point RMSNorm, softmax, SiLU, RoPE | Not started |
| 2 | One small model end to end, identical tokens on x64 and Arm64 | Not started |
| 3 | Receipts and verifier | Not started |
| 4 | Budget planner, tile store, signed manifests | Not started |

## Gate 0

`Int8MatMul` computes `C[M,N] = A[M,K] x B[K,N]` with int8 inputs and exact int32 outputs on five paths:

| Path | Hardware | Method |
| --- | --- | --- |
| Scalar | any | reference loop |
| Avx2 | x64 | sign-extend to int16, then `vpmaddwd` (avoids the saturating `vpmaddubsw`) |
| AvxVnni | x64 with AVX-VNNI | `vpdpbusd` on `x XOR 0x80`, minus a `128 x sum(y)` correction |
| AdvSimd | Arm64 | widening multiply, pairwise widening add |
| ArmDot | Arm64 with dot product | `sdot` |

Results are exact for K up to 131,071 (`K x 128 x 128 < 2^31`).

The vector paths work in blocks: each step computes a 2 x 4 tile of C from 4 KiB slices of K, so rows are loaded once per tile instead of once per output and stay in cache. `Multiply` has an overload with `maxThreads` that splits C into tiles across up to that many threads (the default is the calling thread only; small multiplies stay on one thread). Each output is computed whole by one thread, and integer sums are exact, so the result is bit-identical to Scalar for any thread count and any scheduling. Scalar stays the plain reference loop.

`tests/DotProof.Kernels.Tests/gate0-golden.json` holds SHA-256 hashes of the scalar results. CI runs every supported path on x64 Linux, Arm64 Linux, macOS (Apple silicon) and Windows, and checks each one against the same hashes. Each CI machine must have the paths its architecture always has (`--require`), and a final job checks that all five paths ran somewhere. AVX-VNNI depends on which x64 CPU the runner gets, so if no runner had it, that job warns instead of failing.

```sh
dotnet run -c Release --project tools/DotProof.Gate0           # hashes per path + throughput
dotnet run -c Release --project tools/DotProof.Gate0 -- --require Scalar,Avx2   # fail if a path is missing here
dotnet run -c Release --project tools/DotProof.Gate0 -- --golden   # regenerate golden hashes
dotnet test -c Release
```

The projects target `net11.0`. To build with only the .NET 10 SDK, add `-p:DotProofTfm=net10.0`.

## License

Apache License 2.0. See [LICENSE](LICENSE).
