# Arithmetic

DotProof runs a model with integer arithmetic only. Integer sums are exact in any order, so the result doesn't depend on the CPU, the vector width, the batch size or the number of threads.

## Number formats

| Format | Type | Value | Used for |
| --- | --- | --- | --- |
| int8 | `sbyte` | an integer from -128 to 127 | weights and rounded activations |
| Q16.16 | `int` | raw / 2^16, range ±32768, step about 1.5e-5 | activations, norm gains, attention scores, logits |
| Q2.30 | `int` | raw / 2^30 | softmax probabilities |
| Q32.32 | `long` | raw / 2^32 | the RMSNorm ε |
| Q.48 | `long` | raw / 2^48 | weight row scales |

Unless stated otherwise, results are rounded half up (add half a step, then shift right) and clamped to the int32 range.

## Running a model

| Step | Method |
| --- | --- |
| Weights | int8 per output row: q = round(127 · w / max\|w\|), half away from zero, with the scale max\|w\| / 127. Both are computed exactly from the float bits. |
| Matrix multiply | each input row is [rounded](#activation-rounding), multiplied by `Int8MatMul`, and rescaled to Q16.16 |
| Attention | exact q·k, scaled by 1/sqrt(head size); softmax; exact sum of p·v |
| Query and key norms | in Qwen3 only: RMSNorm of each head's queries and keys, before RoPE |
| Other operations | RMSNorm, RoPE, SiLU · gate, and residual additions that clamp at the int32 limits |
| Sampling | greedy, taking the lowest token id on a tie; or temperature sampling with softmax and llama2.c's xorshift generator |

Each input row is rounded on its own, so batching rows never changes a result.

## Matrix multiply

`Int8MatMul` computes `C[M,N] = A[M,K] x B[K,N]` with int8 inputs and exact int32 outputs. Results are exact for K up to 131,071 (`K x 128 x 128 < 2^31`).

| Path | Hardware | Method |
| --- | --- | --- |
| Scalar | any | plain loops; the reference |
| Avx2 | x64 | sign-extend to int16, then `vpmaddwd` |
| AvxVnni | x64 with AVX-VNNI | `vpdpbusd` on `x XOR 0x80`, minus a `128 x sum(y)` correction |
| Avx512Vnni | x64 with AVX-512 VNNI, .NET 11 or later | 512-bit `vpdpbusd` with the same correction |
| AdvSimd | Arm64 | widening multiply, pairwise widening add |
| ArmDot | Arm64 with dot product | `sdot` |
| PackedSimd | WebAssembly with SIMD128 | sign-extend to int16, then `i32x4.dot_i16x8_s` |

`Multiply` takes an optional `maxThreads`. The default is to use the calling thread only, and small multiplies always do.

## Fixed-point operations

| Operation | Method | Max error vs double |
| --- | --- | --- |
| `RmsNorm.Apply` | exact 128-bit sum of squares, exact integer square root, one 32-bit reciprocal per vector | 0.5 Q16.16 steps for ordinary vectors; [more for sparse ones](#rmsnorm-of-sparse-vectors) |
| `Softmax.Apply` | subtract the max, e^x from a 256-entry table of 2^(j/256) plus a cubic, divide by the sum | 0.52 Q2.30 steps |
| `Silu.Apply` | x · 1/(1 + e^-x) with the same e^x | 0.5 Q16.16 steps |
| `Rope.Apply` | angle = position × frequency modulo 2^64 turns, cos and sin from a 1024-entry Q40 table plus a Taylor step | 0.5 Q16.16 steps |

`RopeTable` holds the frequencies base^(-2i/d) for one head size and base. It supports two pair layouts: `Interleaved`, as in the original Llama code, and `Half`, as in Hugging Face models. The lookup tables are built at startup with integer arithmetic, so they are the same on every machine.

### RMSNorm of sparse vectors

The root mean square is rounded down to a multiple of 2^-32. If it is small next to the output, that adds up to \|y\| · 2^-32 / rms to the error. This takes a vector whose size is nearly all in one or a few small values, or large gains:

| Vector | Error in Q16.16 steps |
| --- | --- |
| one value of 0.017 among 1,024, gain 10, ε = 1e-6 | 2.4 |
| one value of 2^-16 among 576, ε = 0 | 384, on an output of 24 |

It affects accuracy only. The result is still the same on every machine.

## Activation rounding

Each row of activations is rounded before a matrix multiply, to 8 or 16 bits. The weights are the same int8 values either way. Hugging Face models use 16 bits by default, and llama2.c models use 8.

16 bits stays much closer to the float model but takes twice the multiply-adds. [Accuracy and speed](performance.md) compares the two.

**8 bits.** With a = max\|x\| over the row, each value becomes round(127 · x / a), half away from zero. Each output is acc · scale · a / 127, where acc is the int32 sum.

**16 bits.**

1. Round. Each Q16.16 value x becomes X = round(x / 2^s), half up. s is the smallest shift, from 0, that keeps \|X\| at most 32,639 across the row.
2. Split. X = 256 · high + low exactly, with both halves in int8.
3. Multiply. The halves are two rows of one int8 multiply, and acc = 256 · Σ w · high + Σ w · low equals Σ w · X exactly.
4. Rescale. Each output is acc · 2^s · scale, rounded half up to Q16.16 and clamped to int32.

A row whose values are all below 0.498 isn't rounded at all. acc stays below 2^40 and acc · scale below 2^103, within the 128 bits used to compute it.

## Attention

`Attention` computes q·k for each position and Σ p·v on the same paths as `Int8MatMul`, with vector paths that multiply int32 pairs into int64 lanes. Every path gives the same bits.

- **q·k.** A 64-bit sum can overflow only for activations far larger than a model produces. The vector paths detect when that is possible and recompute with each key split into 16-bit halves, which can't overflow.
- **Σ p·v.** Softmax weights add up to about 1, so this sum always fits in 64 bits.
- **Threads.** With `maxThreads` above 1, attention is split by head and by row. Each thread needs 8 bytes per position.
