# Development

## Layout

| Path | Contents |
| --- | --- |
| `src/DotProof.Kernels` | matrix multiply, attention and the fixed-point operations |
| `src/DotProof.Model` | model loading, tokenizers, generation, tiles and the planner |
| `src/DotProof.Receipts` | receipts, manifests, keys, verification and timestamps |
| `src/DotProof` | the NuGet package, which holds the three libraries above |
| `tools` | the [command-line runners](command-line.md) and their WebAssembly builds |
| `tests` | unit tests, golden files and the package test |

## Building and testing

The libraries are built for .NET 10 and .NET 11. The runners and tests are built for .NET 11. You need the .NET 11 SDK:

```sh
dotnet build -c Release
dotnet test -c Release
```

With only the .NET 10 SDK, set `DotProofTfm` first. Every command on this page except the WebAssembly ones then builds and runs for .NET 10 alone:

```sh
export DotProofTfm=net10.0
```

In PowerShell, use `$env:DotProofTfm = "net10.0"`. The Avx512Vnni path needs .NET 11. Results are the same on both versions.

Tests that need stories260K are skipped unless `DOTPROOF_MODEL_DIR` points to it:

```sh
dotnet run -c Release --project tools/DotProof.Gate2 -- --fetch --fetch-only
DOTPROOF_MODEL_DIR=$PWD/models dotnet test -c Release
```

## Conformance runners

Each runner compares its results with a golden file in `tests/DotProof.Kernels.Tests`, on every CPU path the machine supports.

| Runner | Checks | Golden file |
| --- | --- | --- |
| `DotProof.Gate0` | matrix multiply | `gate0-golden.json` |
| `DotProof.Gate1` | fixed-point operations and their accuracy | `gate1-golden.json` |
| `DotProof.Gate2` | stories260K, end to end | `gate2-golden.json` |
| `DotProof.Gate3` | receipts, verification and tampered receipts | `gate3-golden.json` |
| `DotProof.Gate4` | tiles, manifests, memory plans and tampered manifests | `gate4-golden.json` |
| `DotProof.SmolLM2` | SmolLM2-135M, end to end | `smollm2-int3-golden.json`, or `smollm2-golden.json` with `--activations 8` |

```sh
dotnet run -c Release --project tools/DotProof.Gate0 -- --check tests/DotProof.Kernels.Tests/gate0-golden.json
dotnet run -c Release --project tools/DotProof.Gate1 -- --check tests/DotProof.Kernels.Tests/gate1-golden.json
dotnet run -c Release --project tools/DotProof.Gate2 -- --fetch --check tests/DotProof.Kernels.Tests/gate2-golden.json
dotnet run -c Release --project tools/DotProof.Gate3 -- --check tests/DotProof.Kernels.Tests/gate3-golden.json
dotnet run -c Release --project tools/DotProof.Gate4 -- --check tests/DotProof.Kernels.Tests/gate4-golden.json
dotnet run -c Release --project tools/DotProof.SmolLM2 -- --fetch --check tests/DotProof.Kernels.Tests/smollm2-int3-golden.json
```

| Option | Runners | Meaning |
| --- | --- | --- |
| `--check FILE` | all | fail if a result differs from the golden file |
| `--golden` | all | print a new golden file and stop |
| `--require A,B` | all but Gate1 | fail if the machine lacks one of these paths |
| `--sweep` | Gate0 | also run the length, extreme-value and blocking checks from the unit tests |
| `--paths-file FILE` | Gate0 | write which paths the machine supports |
| `--synthetic-only` | Gate3, Gate4 | use only the built-in models, which need no download |
| `--receipts-out DIR` | Gate3 | write the receipts and their public key |
| `--manifests-out DIR` | Gate4 | write the manifests, receipts and public key |

A change that alters any result must use a new arithmetic name, so that existing receipts keep their meaning.

## WebAssembly

`tools/DotProof.Gate0.Wasm`, `Gate2.Wasm`, `Gate3.Wasm` and `Gate4.Wasm` build the same runners for WebAssembly, to run under Node.js. They need the `wasm-tools` workload and aren't part of the solution.

```sh
dotnet workload install wasm-tools
dotnet publish tools/DotProof.Gate0.Wasm -c Release -o artifacts/wasm
node artifacts/wasm/wwwroot/run.mjs -in tests/DotProof.Kernels.Tests/gate0-golden.json=/work/golden.json \
  -- --require Scalar,PackedSimd --check /work/golden.json --sweep
```

Add `-p:RunAOTCompilation=true` to `dotnet publish` to compile ahead of time. The runner sees only an in-memory file system, so `run.mjs` copies files in and out:

| Option | Meaning |
| --- | --- |
| `-in HOST=WASM` | copy a file in before the run |
| `-out WASM=HOST` | copy a file out after the run |
| `-outdir WASM=HOST` | copy a folder's files out after the run (Gate3 and Gate4 only) |

## Continuous integration

`.github/workflows/gate0.yml` runs on every pull request and on every push to `main`:

- the tests and conformance runners on x64 Linux, Arm64 Linux, Intel macOS and Windows, and the conformance runners on WebAssembly, with .NET 11
- the same tests and conformance runners on x64 and Arm64 Linux with .NET 10
- a check that receipts and manifests made on each machine verify on others, and between .NET 10 and .NET 11
- SmolLM2-135M on x64 and Arm64 Linux with .NET 11, and on Arm64 Linux with .NET 10
- the package's contents, and a receipt recorded and verified with only the package installed, on both versions

AVX-VNNI and AVX-512 VNNI depend on which CPU a runner gets, so CI warns when neither x64 machine has them. `.github/workflows/apple-silicon.yml` runs the tests and conformance runners on Apple silicon every night.

## Package

`src/DotProof` packs the three libraries as one NuGet package, DotProof, for .NET 10 and .NET 11. The version is set in `Directory.Build.props`.

```sh
dotnet pack -c Release -o artifacts/packages
dotnet run -c Release --project tests/DotProof.PackageTest
```

The second command records and verifies a receipt with only the package installed. With `DotProofTfm` set, the package holds that version only. NuGet keeps an unpacked copy in `artifacts/package-cache`. Delete that folder before testing the same version again.
