# Accuracy and speed

Measurements with [SmolLM2-135M](models.md#smollm2-135m), and the accuracy of [Qwen3-0.6B](models.md#qwen3-06b). They compare the two kinds of [activation rounding](arithmetic.md#activation-rounding): 16-bit, the default for Hugging Face models, and 8-bit.

## Accuracy

Each model predicts the next token after every token of six short texts: two essays, a story, instructions, Python code and arithmetic, 1,779 predictions in all. The reference is the original float model in double precision.

| | Float weights | Only the weights rounded to int8 | DotProof, 16-bit activations | DotProof, 8-bit activations |
| --- | --- | --- | --- | --- |
| Same top token as the float model | | 96.7% | 96.7% | 88.8% |
| Loss per token, nats | 2.2950 | 2.3011 | 2.3013 | 2.3695 |
| Perplexity | 9.92 | 9.99 | 9.99 | 10.69 |
| Next token right | 867 | 862 | 863 | 863 |

With 16-bit activations, almost all of the remaining difference comes from rounding the weights to int8.

To repeat the measurement:

```sh
dotnet run -c Release --project tools/DotProof.SmolLM2 -- --fetch \
  --accuracy tests/DotProof.Kernels.Tests/smollm2-accuracy.txt --weights-only
```

### Qwen3-0.6B

The same six texts, 1,712 predictions with [Qwen3-0.6B](models.md#qwen3-06b)'s tokenizer, measured with the library's `Accuracy` class:

| | Float weights | Only the weights rounded to int8 | DotProof, 16-bit activations | DotProof, 8-bit activations |
| --- | --- | --- | --- | --- |
| Same top token as the float model | | 96.7% | 96.7% | 89.4% |
| Loss per token, nats | 2.4812 | 2.4860 | 2.4858 | 2.5102 |
| Perplexity | 11.96 | 12.01 | 12.01 | 12.31 |
| Next token right | 808 | 812 | 812 | 813 |

## Speed

Measured on GitHub's four-CPU runners: an x64 Xeon 6975P-C with AVX-512 VNNI, and an Arm64 Neoverse V3. Other machines differ. Each cell shows 8-bit → 16-bit activations.

### Generating

Tokens per second on ordinary text, best of two runs.

| Tokens already read | x64, 1 thread | x64, 4 threads | Arm64, 1 thread | Arm64, 4 threads |
| --- | --- | --- | --- | --- |
| 16 | 89 → 81 | 105 → 108 | 124 → 123 | 142 → 140 |
| 512 | 59 → 57 | 76 → 72 | 75 → 72 | 109 → 103 |
| 1,700 | 35 → 35 | 51 → 51 | 39 → 38 | 69 → 68 |

CPUs without int8 dot products lose more with 16-bit activations: 57 → 53 on the Avx2 path and 91 → 61 on the AdvSimd path (1 thread, 16 tokens read). 16-bit activations also need about 1 MB more scratch memory for batches of 128 tokens.

### Verifying

Seconds for a full check of a receipt with a 3-token prompt, signatures included.

| Tokens in the receipt | x64, 1 thread | x64, 4 threads | Arm64, 1 thread | Arm64, 4 threads |
| --- | --- | --- | --- | --- |
| 64 | 0.39 → 0.38 | 0.34 → 0.29 | 0.37 → 0.41 | 0.25 → 0.21 |
| 512 | 3.7 → 3.6 | 2.8 → 2.5 | 3.9 → 4.2 | 2.2 → 1.9 |
| 1,700 | 18 → 18 | 12 → 11 | 22 → 23 | 9.9 → 9.0 |
