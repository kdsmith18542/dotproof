# Development

## Layout

| Path | Contents |
| --- | --- |
| `src/DotProof.Kernels` | matrix multiply, attention and the fixed-point operations |
| `src/DotProof.Model` | model loading, tokenizers, generation, tiles and the planner |
| `src/DotProof.Receipts` | receipts, manifests, keys, verification and timestamps |
| `src/DotProof` | the DotProof package, which holds the three libraries above |
| `src/DotProof.Contracts` | the DotProof.Contracts package, the F# library for [contracts](contracts.md) |
| `src/DotProof.Tool` | the DotProof.Tool package, the [`dotproof` command](command-line.md) |
| `tools` | the [conformance runners](#conformance-runners) and their WebAssembly builds |
| `tests` | unit tests, golden files and the package tests |

## Building and testing

The libraries and the `dotproof` tool are built for .NET 10 and .NET 11. The runners and tests are built for .NET 11. You need the .NET 11 SDK:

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

Given a command, `DotProof.Gate3` and `DotProof.Gate4` act as [`dotproof`](command-line.md) and run the same code:

```sh
dotnet run -c Release --project tools/DotProof.Gate3 -- keygen --out keys
```

### Running a model

`DotProof.Gate2` downloads stories260K and runs any supported model without making a receipt.

```sh
# Download stories260K and its tokenizer into models/, and check their SHA-256
dotnet run -c Release --project tools/DotProof.Gate2 -- --fetch --fetch-only

# Run a llama2.c model
dotnet run -c Release --project tools/DotProof.Gate2 -- --model other.bin --tokenizer tok.bin --prompt "Hi" --steps 64

# Print a Hugging Face model's shape, settings and hashes
dotnet run -c Release --project tools/DotProof.Gate2 -- --model model.safetensors --config config.json

# Run a Hugging Face model
dotnet run -c Release --project tools/DotProof.Gate2 -- --model model.safetensors --config config.json \
  --tokenizer tokenizer.json --prompt "Gravity is" --steps 64
```

| Option | Meaning |
| --- | --- |
| `--fetch` | download stories260K's files if they are missing |
| `--fetch-only` | with `--fetch`, stop after downloading |
| `--model-dir DIR` | where stories260K's files are (default: `models`) |
| `--model FILE` | run this model instead of stories260K: a llama2.c checkpoint; with `--config`, a `.safetensors` file or a `model.safetensors.index.json` |
| `--config FILE` | the Hugging Face model's `config.json` |
| `--tokenizer FILE` | the model's tokenizer |
| `--prompt TEXT`, `--steps N` | the prompt and the number of tokens to generate (default: 64) |
| `--activations 8\|16` | [activation rounding](arithmetic.md#activation-rounding) (default: 16 with `--config`, otherwise 8) |
| `--compare-float N` | compare N greedy steps with the float model |

With `--model`, the runner generates greedily on every CPU path the machine supports and checks that they agree.

### SmolLM2-135M

`DotProof.SmolLM2` runs one fixed prompt, "Gravity is", for 64 tokens on every CPU path the machine supports, then seals and verifies the receipt.

```sh
# Download the model (270 MB) into models/smollm2-135m and run it
dotnet run -c Release --project tools/DotProof.SmolLM2 -- --fetch

# Measure accuracy against the float model
dotnet run -c Release --project tools/DotProof.SmolLM2 -- --accuracy tests/DotProof.Kernels.Tests/smollm2-accuracy.txt --weights-only
```

| Option | Meaning |
| --- | --- |
| `--fetch`, `--fetch-only` | download the files that are missing; stop after downloading |
| `--model-dir DIR` | where the files are (default: `models/smollm2-135m`) |
| `--activations 8\|16` | activation rounding (default: 16) |
| `--receipt-out DIR` | write the sealed receipt and its public key to a directory |
| `--accuracy FILE` | compare with the float model on the texts in a file, separated by lines holding only `===` |
| `--weights-only` | with `--accuracy`, also measure the loss from rounding the weights alone |

To use your own prompt with SmolLM2, pass its downloaded files to `dotproof record` with `--model`, `--config` and `--tokenizer`.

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
- the contents of the packages, and a receipt recorded and verified with only the DotProof package installed, on both versions
- the installed `dotproof` tool on x64 Linux, Arm64 Linux, Intel macOS and Windows with .NET 11, and on x64 and Arm64 Linux with .NET 10; it verifies the runners' receipts from every machine, and the runners verify its receipts
- a [release seal](releases.md) of the packages, made with a new key and checked with the installed tool on each of those machines

AVX-VNNI and AVX-512 VNNI depend on which CPU a runner gets, so CI warns when neither x64 machine has them. `.github/workflows/apple-silicon.yml` runs the tests and conformance runners on Apple silicon every night.

## Packages

| Package | Project | Contents |
| --- | --- | --- |
| DotProof | `src/DotProof` | the three libraries |
| DotProof.Contracts | `src/DotProof.Contracts` | the F# library for contracts; depends on DotProof |
| DotProof.Tool | `src/DotProof.Tool` | the `dotproof` command |

All are built for .NET 10 and .NET 11, or for one version when `DotProofTfm` is set. The version is set in `Directory.Build.props`.

```sh
dotnet pack -c Release -o artifacts/packages
```

To install the tool from there, for every folder on this machine:

```sh
dotnet tool install --global DotProof.Tool --prerelease --source artifacts/packages
```

To test the library packages, record and verify a receipt with only DotProof installed, and compile, run and verify a contract with only DotProof.Contracts installed. NuGet keeps an unpacked copy in `artifacts/package-cache`, so delete that folder before testing the same version again.

```sh
dotnet run -c Release --project tests/DotProof.PackageTest
dotnet run -c Release --project tests/DotProof.Contracts.PackageTest
```

To test the tool package, install it in a folder and run the test script with Bash. Uninstall it before installing the same version again. With a folder that holds stories260K as an argument, the script tests that model too.

```sh
dotnet tool install DotProof.Tool --prerelease --source artifacts/packages --tool-path artifacts/tool
PATH="$PWD/artifacts/tool:$PATH" bash tests/tool-test.sh
dotnet tool uninstall DotProof.Tool --tool-path artifacts/tool
```

## Releases

`.github/workflows/release.yml` publishes the three packages to NuGet. It only starts by hand. It takes the package files that CI built and tested for the newest commit on `main`, so what is published is exactly what was tested. Before it publishes, it compares the files' SHA-256 with those it checked, and it checks a seal with `dotproof` built from source, not with the one in the packages.

1. In a pull request, set the version in `Directory.Build.props` and add a section for it to `CHANGELOG.md`. Its heading must be the version alone.
2. After merging, wait until CI passes on `main`. The commands below take the version from a variable:

   ```sh
   v=0.1.0-preview.4
   ```

3. Seal the packages on your own computer, if the repository has a [release key](#release-key). From an up-to-date `main`, download the packages that CI built, and sign them:

   ```sh
   sha=$(git rev-parse HEAD)
   run=$(gh run list -w gate0.yml -b main -e push -c "$sha" -s success -L 1 --json databaseId --jq '.[].databaseId')
   gh run download "$run" -n package -D "artifacts/release-$v"
   dotproof seal-release --key ~/dotproof-release-key/signing-key.json --password-env DOTPROOF_RELEASE_PASSWORD \
     --out "DotProof.$v.release.json" "artifacts/release-$v"/*.nupkg
   ```

   Check that the version and commit it prints are the ones you are releasing.

4. Rehearse. This checks the version, packages, notes and seal, and publishes nothing:

   ```sh
   gh workflow run release.yml -f version="$v" -F seal=@"DotProof.$v.release.json"
   ```

5. Publish. A version on NuGet can be hidden, but never deleted or replaced.

   ```sh
   gh workflow run release.yml -f version="$v" -F seal=@"DotProof.$v.release.json" -f publish=true
   ```

The workflow then tags the commit and makes a GitHub release with the notes and the seal. If a push fails halfway, choose "Re-run failed jobs" on that run instead of starting another.

Without a release key, leave out step 3 and the `seal` option. The release then has no seal.

### Release key

The workflow uses the public key in `release-public-key.json`, in the root of the repository. As long as that file isn't there, releases are published without a seal. Once it is, the workflow refuses to publish without a valid one.

Make the key on your own computer, outside the repository, with a password:

```sh
export DOTPROOF_RELEASE_PASSWORD='...'
dotproof keygen --out ~/dotproof-release-key --password-env DOTPROOF_RELEASE_PASSWORD
cp ~/dotproof-release-key/public-key.json release-public-key.json
```

Commit only `release-public-key.json`. Keep a backup of `signing-key.json` and its password offline, and never put either in the repository or in GitHub's secrets. Publish the key id somewhere outside GitHub too, so that people can compare it.

The commands need a version of `dotproof` that has `seal-release`. In a clone, `dotnet run -c Release --project tools/DotProof.Gate3 --` followed by the same arguments runs it from source.

To replace the key, sign a [rotation](keys.md#key-rotation) from the old key to the new one, publish it, and replace `release-public-key.json`.

### One-time setup

NuGet's [trusted publishing](https://learn.microsoft.com/en-us/nuget/nuget-org/trusted-publishing) gives the workflow a key that lasts an hour, so no API key is stored.

- On nuget.org, add a trusted publishing policy: repository owner `kdsmith18542`, repository `dotproof`, workflow file `release.yml`, environment `nuget`. It must allow new packages whose names match `DotProof*`.
- On GitHub, set the repository variable `NUGET_USER` to the nuget.org username, not the email address, and make an environment named `nuget` that only `main` can use.
