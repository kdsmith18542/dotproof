# Models

DotProof runs Llama-type models and Qwen3. It reads float weights, rounds them to int8 when it loads them, and runs the result with [integer arithmetic](arithmetic.md) only.

## llama2.c models

The checkpoint must be in llama2.c's legacy format (version 0, float32), with a matching llama2.c tokenizer file. Versioned llama2.c exports are refused.

The format doesn't record the rotary base, the RoPE pair layout or the RMSNorm ε, so `dotproof` uses llama2.c's own values. In the library, pass others with `QuantizedModel.FromCheckpoint(checkpoint, settings)`.

[stories260K](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K) is the example model: a 260K-parameter Llama 2 trained on TinyStories, with 5 layers, a 512-token vocabulary and a 512-token context. It is MIT licensed. The [quick start](../README.md#quick-start) shows how to download it, and `--model-dir` checks both files by SHA-256.

## Hugging Face models

A model needs its weights in `.safetensors` format (BF16 or F32), `config.json` and `tokenizer.json`.

```csharp
HuggingFaceLlama llama = HuggingFaceLlama.ParseConfig(File.ReadAllBytes("config.json"));
using ISafetensors file = ISafetensors.Open("model.safetensors"); // or "model.safetensors.index.json"
QuantizedModel model = QuantizedModel.FromSafetensors(file, llama.Config);
```

`ReceiptModel.FromHuggingFace` builds the same model for recording and verifying receipts.

- **Memory.** Weights are read about a megabyte at a time, so the files can be larger than memory. The int8 model must fit in memory.
- **Supported configurations.** DotProof refuses a config that asks for something it doesn't compute: a model type other than `llama` or `qwen3`, an activation other than SiLU, biases, scaled or partial rotary embeddings, sliding-window attention, or quantized weights. Fields it doesn't know are ignored, so check a config that comes with custom model code.
- **Tensors.** The weights must hold exactly the tensors the config describes. Stored `rotary_emb.inv_freq` tensors are ignored. A model that shares its output matrix with the embedding may store it twice, as Qwen3-0.6B does, if both copies hold the same values.
- **File checks.** The header must be strict JSON of at most 100 MB without repeated names. Each tensor's size must match its shape, and the tensors must cover the rest of the file with no gap or overlap. NaN and infinity are refused.

The same weights and settings give the same integer model, and the same hash, whichever file format they come from.

### Weights in several files

Larger models come as shards, `model-00001-of-00002.safetensors` and so on, with a `model.safetensors.index.json` that says which shard holds each tensor. Keep them all in one folder and pass the index as the model:

```sh
dotproof record --key keys/signing-key.json \
  --model model.safetensors.index.json --config config.json --tokenizer tokenizer.json \
  --prompt "Hello" --out hello.receipt.json
```

DotProof reads the shards the index names from the index's own folder, and checks that each holds exactly the tensors the index says. An index can name up to 512 files and be up to 4 MiB.

Split or not, the same weights give the same integer model. The files differ, though, so a receipt made from shards needs the same shards to verify. See [Checkpoint hash](formats.md#checkpoint-hash).

### SmolLM2-135M

[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) is a 135M-parameter general-purpose Llama with 30 layers and a 49,152-token vocabulary, under Apache 2.0. Download `model.safetensors` (270 MB), `config.json` and `tokenizer.json` from its page, then:

```sh
dotproof record --key keys/signing-key.json \
  --model model.safetensors --config config.json --tokenizer tokenizer.json \
  --prompt "Gravity is" --steps 64 --out gravity.receipt.json
```

See [Accuracy and speed](performance.md) for measurements.

### Qwen3-0.6B

[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) is a 0.6B-parameter chat model with 28 layers and a 151,936-token vocabulary, under Apache 2.0. Download `model.safetensors` (1.5 GB), `config.json` and `tokenizer.json` from its page, and write the prompt in the model's chat format:

```sh
dotproof record --key keys/signing-key.json \
  --model model.safetensors --config config.json --tokenizer tokenizer.json \
  --prompt $'<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n' \
  --steps 64 --out france.receipt.json
```

The empty `<think>` block makes the model answer without reasoning first.

Qwen3 differs from Llama in two ways that DotProof supports: each head's queries and keys are [normalized](arithmetic.md#running-a-model), and the head size can differ from dim / heads. See [its accuracy](performance.md#qwen3-06b). The larger dense Qwen3 models have the same design, but they haven't been tested. Mixture-of-experts models (`qwen3_moe`) aren't supported.

### Qwen3-Embedding-0.6B

[Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) turns a text into a vector of 1,024 numbers for search, under Apache 2.0. Download `model.safetensors` (1.2 GB), `config.json` and `tokenizer.json` from its page, and pass them to [`dotproof embed`](command-line.md#embed), or use `Embedder` in the library. `embed` can also write a [signed receipt](receipts.md#receipts-for-vectors), so others can check the vectors.

The model expects a search query to start with an instruction, as the example there shows. The texts to search need none. In [a test](../tools/DotProof.Embed/README.md), its search quality stayed within 1 point of recall@10 of the float model's.

The vector is read from the last token, `<|endoftext|>`, which this model's `tokenizer.json` adds to every text. Use that file and not Qwen3-0.6B's, which doesn't.

## Hugging Face tokenizers

`HuggingFaceTokenizer` reads a model's `tokenizer.json` and gives the same token ids as Hugging Face's tokenizers library.

```csharp
HuggingFaceTokenizer tokenizer = HuggingFaceTokenizer.Parse(File.ReadAllBytes("tokenizer.json"), llama.Config.VocabSize);
int[] prompt = tokenizer.Encode("Gravity is");
string text = tokenizer.Decode(prompt);          // special tokens are left out by default
```

It supports four kinds of file. Anything else is refused.

| Kind | Used by | Start token |
| --- | --- | --- |
| Digits and GPT-2's pattern | SmolLM, SmolLM2 | none |
| Llama 3's pattern | Llama 3 and models based on it | `<\|begin_of_text\|>` |
| Qwen's pattern, with Unicode normalization (NFC) | Qwen3 | none |
| SentencePiece, converted | Llama 2, TinyLlama, Code Llama, Yi | `<s>`, except Yi |

A tokenizer that loads doesn't mean the model does: Llama 3.1 and later use scaled rotary embeddings, which DotProof refuses.

- **Start token.** If the file adds a start token, `Encode` does too, as Hugging Face's library does by default. For text that already has one, pass `addSpecial: false`.
- **Special tokens in text.** A special token written in the text becomes its own id, as in Hugging Face's library. Take care with text from people you don't trust.
- **Unicode normalization.** Qwen's text is put into composed form first, so "e" with a combining accent becomes "é". DotProof has its own data for this, the same as tokenizers 0.22.1, so the result doesn't depend on the machine.
- **Characters without a token.** SmolLM2's vocabulary has no token for six control characters (U+0004, U+0006, U+0013, U+0014, U+0016 and U+001D) or for anything in Unicode planes 4 to 11. DotProof refuses text that contains them. Hugging Face's library drops them silently.
- **Unicode version.** On .NET 10 and .NET 11, characters are classified as in tokenizers 0.22.1. Other versions of that library can differ on characters newly added to Unicode: 1.0.1 counts 336 more as numbers, all in rare scripts.
- **Other settings.** DotProof refuses a file that asks for anything else, such as another Unicode normalization, another way of splitting, or dropout.

With the published files of SmolLM2, Llama 2, Llama 3, TinyLlama and Yi, both libraries gave the same ids on about 13,900 texts each (roughly half a million tokens), many of them random mixes of spaces, line breaks, digits, special tokens and rare characters. With Qwen3's, they did on about 76,000 texts, most of them random mixes of accents and other combining characters.

## Model settings

These settings change a model's results without appearing in its tensors, so DotProof includes them in the [model hash](formats.md#model-hash), manifests and receipts.

| Setting | llama2.c models | SmolLM2-135M | Qwen3-0.6B |
| --- | --- | --- | --- |
| Rotary base | 10000 | 100000 | 1000000 |
| RoPE pair layout | interleaved | half | half |
| RMSNorm ε | 42950 / 2^32 (1e-5) | 42950 / 2^32 (1e-5) | 4295 / 2^32 (1e-6) |
| Query and key norms | no | no | yes |
| Activation bits | 8 | 16 | 16 |

Hugging Face models always use the half layout. Their base and ε come from `config.json`. Activation bits are a DotProof choice that you can change with `--activations`, `HuggingFaceLlama.ParseConfig` or `QuantizedModel.WithActivationBits`. See [Activation rounding](arithmetic.md#activation-rounding).

## Stop tokens

A run ends when the model produces a stop token, reaches the token limit or fills the context. llama2.c models stop at token 1 (BOS). Hugging Face models stop at the `eos_token_id` values in `config.json`, which is token 0 for SmolLM2-135M and 151645 (`<|im_end|>`) for Qwen3-0.6B. `record` takes `--stop-tokens 0,2` to use others.
