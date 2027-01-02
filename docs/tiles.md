# Tiles and memory budgets

A model can be split into small hashed pieces, called tiles, and run from them. A machine with less memory than the model can then run it with the same results, and a signed manifest lets anyone check that the tiles are the ones the publisher signed.

```sh
# Split the model and sign a manifest
dotproof tiles --model-dir models --tile-bytes 4096 \
  --key keys/signing-key.json --manifest story.manifest.json --out tiles

# See what a run needs
dotproof plan --manifest story.manifest.json --prompt-tokens 5 --steps 48 --memory 200k

# Record and verify within the budget
dotproof record --key keys/signing-key.json \
  --manifest story.manifest.json --tiles tiles --tokenizer models/tok512.bin \
  --prompt "Once upon a time" --steps 48 --memory 200k --out tiled.receipt.json
dotproof verify --trust keys/public-key.json \
  --manifest story.manifest.json --tiles tiles --memory 200k tiled.receipt.json
```

With 4 KiB tiles, this stories260K run needs at least about 166,000 bytes, streaming every layer.

## Hugging Face models

Give `tiles` the model's weights, `config.json` and `tokenizer.json`. Later commands need only the manifest, the tiles and, for a prompt written as text, the same `tokenizer.json`. With [SmolLM2-135M](models.md#smollm2-135m):

```sh
dotproof tiles --model model.safetensors --config config.json --tokenizer tokenizer.json \
  --key keys/signing-key.json --manifest smollm2.manifest.json --out smollm2-tiles

dotproof record --key keys/signing-key.json \
  --manifest smollm2.manifest.json --tiles smollm2-tiles --tokenizer tokenizer.json \
  --prompt "Gravity is" --steps 64 --memory 64m --out gravity.receipt.json
dotproof verify --trust keys/public-key.json \
  --manifest smollm2.manifest.json --tiles smollm2-tiles --memory 64m gravity.receipt.json
```

- **Smallest budget.** The embedding, and the output matrix if the model doesn't share it, always stay in memory. The run above needs at least about 36.2 MB, instead of the 135 MB of the whole int8 model. As [below](#the-planner), that counts DotProof's own arrays. In one test, the whole process used about 150 MB with that budget and 300 MB with the model's files.
- **Splitting.** `tiles` needs memory for the whole int8 model, about one byte per parameter. Only running it from tiles needs less.
- **Settings.** The manifest fixes 16-bit activations unless you pass `--activations 8`, and keeps the stop tokens from `config.json`.

## Tiles

Each tile holds at most a chosen number of bytes, 256 KiB by default. A row of weights is never split, so a tile can be larger when a single row is. A tile's id is the SHA-256 of its bytes, and every tile is checked against its id and length when it is read. A store can lose or damage a tile but can't replace it.

A matrix is stored as tiles of whole int8 rows, followed by tiles of its int64 row scales. A norm is stored as tiles of int32 gains. All values are little-endian.

## Tiles from a web server

`--tiles` also takes an `https://` address, for `record`, `verify` and `verify-manifest`. Someone with the manifest and the tokenizer can then run or check a model without a copy of its tiles.

```sh
dotproof verify --trust keys/public-key.json \
  --manifest smollm2.manifest.json --tiles https://example.org/smollm2-tiles --memory 64m gravity.receipt.json
```

To publish a model, upload the directory that `tiles` wrote to any static web server. DotProof asks for each tile at the address followed by `/` and the tile's id. Publish the manifest too. The address can't have a query or a password. Plain `http://` works only for this computer, such as `http://localhost:8000`.

- **The server isn't trusted.** Every tile is checked against its id, just as from a directory. A wrong or missing tile makes `verify` and `verify-manifest` fail with exit code 1. A server that can't be reached says nothing about the model, so that gives exit code 2.
- **The server sees what you download.** The ids show which model you use, and the requests show your IP address and when you ran it. If the server redirects to another one, that one sees the same. The prompt, the receipt and the output are never sent.
- **Downloaded tiles stay on disk.** Each is downloaded once, however often a small memory budget reads it again. They go to `dotproof/tiles` in your cache directory: `$XDG_CACHE_HOME` or `~/.cache` on Linux, `~/Library/Caches` on macOS and `%LOCALAPPDATA%` on Windows. `--download-dir DIR` picks another directory. They take about as much space as the int8 model, and DotProof never deletes them. You can delete them at any time.
- **Slow and failing servers.** DotProof waits up to 30 seconds for an answer and for each further part of a tile. A tile must also arrive at 16 KiB per second or more, after the first 30 seconds. After a timeout, a broken connection or an answer such as 503, it tries again up to three times, and waits longer each time. It stops reading when a server sends more than the tile's size. If a command gives up, run it again and it continues with the tiles it has.
- **Several at a time.** The tiles that aren't on disk yet are downloaded before the run starts, up to eight at once. Fewer are downloaded at once if eight wouldn't fit in `--memory` or in 16 MiB. When a download fails among others, DotProof halves the number, so a server that limits connections ends up with one at a time.

## Tile stores in the library

`ITileStore` is the interface for a store. `DirectoryTileStore` keeps each tile in a file named by its id, and `MemoryTileStore` keeps tiles in memory. Downloading is part of the `dotproof` command, not of the library.

## Manifests

A manifest lists the model's configuration, the tile size, the hashes of the checkpoint, the tokenizer and the integer model, and every tensor's shape and tile ids. It is signed with the same keys as a receipt.

Verifying a manifest checks the trusted key, both signatures and the tile layout. With a tile store, it also reads every tile and recomputes the integer model's hash.

A receipt recorded from tiles is identical, apart from its signatures, to one recorded from the model file, so either can be verified from tiles or from the file.

A manifest shows which weights a key vouched for. It doesn't show where the checkpoint came from or how good the model is.

## The planner

Given a manifest, a run and a budget, the planner:

1. keeps as many layers in memory as fit, and streams the rest through one layer-sized buffer
2. processes as many prompt tokens per pass as fit
3. sizes the key/value cache to the positions the run can reach

It predicts the bytes held, the multiply-adds done and the bytes read from the store for the longest possible run. If the run doesn't fit, it reports how much memory the smallest plan needs. With `--max-macs`, it reports how many tokens fit. Every plan gives the same result.

Memory counts DotProof's own large arrays. The .NET runtime, the tokenizer, the manifest and the tile cache come on top. So does a buffer for one tile when a damaged tile on disk is downloaded again.

When two or more layers are streamed, each is read from the store again on every pass. A full verification puts generated tokens in batches too, so it needs fewer passes than recording.

## Tile cache

`--tile-cache BYTES` keeps recently used tiles in memory, up to the given size, for `record`, `verify` and `verify-manifest`. One cache serves every receipt or manifest in the same invocation.

```sh
dotproof verify --trust keys/public-key.json \
  --manifest story.manifest.json --tiles tiles --memory 200k --tile-cache 1m tiled.receipt.json
```

Cached tiles are checked against their ids on every use. A tile larger than the cache isn't cached. The planner's predicted reads count every tile the model asks for, including those the cache serves, and `dotproof` prints how many came from the store.

In the library, `CachingTileStore` wraps any other store.
