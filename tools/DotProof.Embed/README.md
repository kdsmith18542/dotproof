# Exact search vectors: a test

Can DotProof turn text into search vectors that anyone can recompute bit for bit, without losing search quality, and fast enough to check while you wait? This runner tests that with [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) (Apache 2.0), using 16-bit activations. `.github/workflows/embeddings.yml` runs it on GitHub's ordinary runners.

## Pass marks

Set before the first run. All three must pass; if search quality or speed fails, the plan is to stop or try a smaller model, not to move the marks.

| | Passes if | Measured on |
| --- | --- | --- |
| Exactness | every vector is the same, bit for bit | `sample.jsonl` on every CPU path of an x64 and an Arm64 machine and on WebAssembly, and about 780 SciFact texts on both x64 and Arm64 |
| Search quality | recall@10 is at most 1 percentage point below the float model's | SciFact's 300 test queries over all 5,183 documents |
| Speed | 20 passages of 250 tokens take under 60 seconds on four CPU threads, one passage per thread, without the time to load the model | both the x64 and the Arm64 runner |

The float model is the published one run by Hugging Face's Transformers in float32, on the same token ids. Before that, `scifact.py` checks that DotProof's tokenizer and Hugging Face's give the same ids. Queries get the model's published search prompt; documents are the title, a space and the text, up to 2,048 tokens.

## What the vector is

The last token's activations after the final norm: 1,024 integers in Q16.16, not scaled to length 1. See `Embedder` in `src/DotProof.Model`.

## Data

[SciFact](https://huggingface.co/datasets/mteb/scifact) is downloaded when the test runs and checked by SHA-256. It isn't part of this repository.

## First results

All three marks passed on 1 January 2027.

| | Result |
| --- | --- |
| Exactness | the same bits on seven CPU paths and WebAssembly for the 6 sample texts, and on x64 and Arm64 for 784 SciFact texts |
| Search quality | recall@10 81.72%, against 82.39% for the float model: 0.67 points lower. nDCG@10 0.6968 against 0.7015. Two of 300 queries lost recall and none gained |
| Speed | 29.3 s on x64 (EPYC 9V74, AVX-512 VNNI) and 23.8 s on Arm64 (Neoverse V3) |

- **Older CPUs are slower.** Two of the 14 x64 machines had only the Avx2 path. They ran SciFact at 78 and 86 tokens per second, which would make the speed test about 64 and 58 seconds: on the edge of the limit.
- **The vectors are close to the float model's, not equal.** Their cosine similarity has a median of 0.9986 and a minimum of 0.9980, so a check that wants 0.999 against float vectors refuses nearly all of them.
- **On WebAssembly** the runner can't hash the model file, because .NET's SHA-256 runs out of memory on it there. The workflow checks the file before the run instead.
