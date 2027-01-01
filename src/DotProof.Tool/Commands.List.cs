namespace DotProof.Tools;

internal sealed partial class Commands
{
    private static readonly Option CpuPathOption = new("--path", "P", "CPU path to run on; every path gives the same result (default: the fastest here)");
    private static readonly Option ThreadCount = new("--threads", "N", "number of threads; doesn't change the result (default: 1)");
    private static readonly Option PasswordEnv = new("--password-env", "VAR", "environment variable that holds the password of an encrypted signing key");
    private static readonly Option Verbose = new("--verbose", null, "list every check, not only the failures");
    private static readonly Option Steps = new("--steps", "N", "most tokens to generate (default: 256)");
    private static readonly Option Tokens = new("--tokens", "\"1 2 3\"", "prompt as token ids");
    private static readonly Option Rotations = new("--rotations", "F1,F2,...", "key rotations that extend trust from the --trust key");
    private static readonly Option Revocations = new("--revocations", "F1,F2,...", "revocation lists from the --trust key");
    private static readonly Option Force = new("--force", null, "overwrite the --out file if it already exists");
    private static readonly Option Calendar = new("--calendars", "URL,URL,...", "OpenTimestamps calendars to use instead of the usual public ones");

    private static readonly Option[] Files260K =
    [
        new("--model-dir", "DIR", "stories260K: the directory that holds stories260K.bin and tok512.bin"),
        new("--model", "FILE", "a llama2.c checkpoint; with --config, a .safetensors file or model.safetensors.index.json"),
        new("--tokenizer", "FILE", "the model's tokenizer file"),
    ];

    private static readonly Option Config = new("--config", "FILE", "config.json of a Hugging Face Llama or Qwen3 model");
    private static readonly Option Synthetic = new("--synthetic", null, "a small built-in test model with random weights; needs no download");

    private static readonly OptionGroup FromTiles = new("Running from tiles, with --manifest",
        new("--manifest", "FILE", "signed manifest of a model that was split with the tiles command"),
        new("--tiles", "DIR", "directory that holds its tiles"),
        new("--memory", "BYTES", "memory budget, such as 200k, 64m or 2g (default: no limit)"),
        new("--tile-cache", "BYTES", "keep recently used tiles in memory, up to this size"));

    /// <summary>Every command, in the order the help lists them.</summary>
    public static IReadOnlyList<Command> All { get; } =
    [
        new("keygen", "Create a signing key and its public key.",
            "--out DIR [--password-env VAR]",
            [new("Options",
                new("--out", "DIR", "where to write signing-key.json and public-key.json"),
                new("--password-env", "VAR", "encrypt the signing key under the password in this environment variable"))],
            ["keygen --out keys"], c => c.KeyGen(),
            "Keep signing-key.json private. Give public-key.json to the people who verify your receipts."),

        new("record", "Run a model and write a signed receipt.",
            "--key FILE --out FILE MODEL (--prompt TEXT | --tokens \"1 2 3\") [OPTIONS]",
            [new("Required, with either --prompt or --tokens",
                new("--key", "FILE", "signing key"),
                new("--out", "FILE", "receipt to write"),
                new("--prompt", "TEXT", "prompt as text"),
                Tokens),
             new("Output", Force),
             new("MODEL, one of --model-dir, --model, --synthetic or --manifest", [.. Files260K, Config, Synthetic]),
             FromTiles,
             new("Generation", Steps,
                new("--temperature-q16", "N", "sampling temperature times 65536 (default: 0, always the likeliest token)"),
                new("--seed", "N", "sampler seed, not 0; required with a temperature above 0"),
                new("--stop-tokens", "0,2,...", "stop at these token ids instead of the model's own"),
                new("--no-stop-at-bos", null, "don't stop at any token"),
                new("--activations", "8|16", "bits each activation is rounded to (default: 16 with --config, otherwise 8)"),
                CpuPathOption, ThreadCount),
             new("Keys", PasswordEnv,
                new("--trust", "FILE", "with --manifest: public key that must have signed it (default: the --key key)"),
                Rotations with { Help = "with --manifest: key rotations that extend trust from that key" },
                Revocations with { Help = "with --manifest: revocation lists from that key" })],
            ["record --key keys/signing-key.json --model-dir models --prompt \"Once upon a time\" --out story.receipt.json",
             "record --key keys/signing-key.json --manifest story.manifest.json --tiles tiles --memory 200k --tokenizer models/tok512.bin --prompt \"Once upon a time\" --steps 48 --out tiled.receipt.json"],
            c => c.Record(),
            "With --manifest, --prompt also needs --tokenizer."),

        new("verify", "Check receipts, by running the model again.",
            "--trust FILE (MODEL | --replay none) [OPTIONS] RECEIPT...",
            [new("Required",
                new Option("--trust", "FILE", "public key of the signer; the key inside a receipt is never trusted by itself")),
             new("MODEL, one of --model-dir, --model, --synthetic or --manifest", [.. Files260K, Config, Synthetic]),
             FromTiles,
             new("How much to recompute",
                new("--replay", "MODE", "full: every step (default); spot: random steps; steps: those in --at; none: only check the signatures and the hash chain, without a model"),
                new("--at", "0,5,-1,...", "with --replay steps: the steps to recompute; -1 is the last"),
                new("--spot-macs", "N", "with --replay spot: most multiply-adds to spend (default: a quarter of the whole run's)"),
                new("--spot-seed", "N", "with --replay spot: seed that picks the steps (default: random)"),
                CpuPathOption, ThreadCount),
             new("Keys, order and time", Rotations, Revocations,
                new("--links", "F1,F2,...", "links between the receipts, which must be given in that order"),
                new("--timestamps", "F1,F2,...", "OpenTimestamps proofs, one for each receipt; needs --blocks"),
                new("--blocks", "FILE", "Bitcoin block headers you trust: a height and a header in hex on each line"),
                new("--min-difficulty", "N", "least difficulty a block header must show (default: 10 trillion)")),
             new("Output", Verbose)],
            ["verify --trust keys/public-key.json --model-dir models story.receipt.json",
             "verify --trust keys/public-key.json --replay none story.receipt.json"],
            c => c.Verify(),
            "Exits with code 1 if any check fails. With --manifest, the manifest must be signed by a trusted key too.", Files: true),

        new("embed", "Turn texts into vectors for search, the same on every machine.",
            "--out FILE MODEL (--texts FILE | --text TEXT) [OPTIONS]",
            [new("Required, with either --texts or --text",
                new("--out", "FILE", "file to write: a JSON object on each line, with the text's id, its number of tokens and its vector"),
                new("--texts", "FILE", "texts to read: a JSON object on each line, with \"id\" and \"text\""),
                new("--text", "TEXT", "one text, such as a search query; its id is \"text\"")),
             new("MODEL, either --model or --synthetic",
                new("--model", "FILE", "a .safetensors file or model.safetensors.index.json, such as Qwen3-Embedding-0.6B's"),
                new("--config", "FILE", "the model's config.json"),
                new("--tokenizer", "FILE", "the model's tokenizer.json"),
                Synthetic),
             new("Options", Force,
                new("--max-tokens", "N", "cut longer texts to N tokens (default: a text that is too long for the model is an error)"),
                new("--activations", "8|16", "bits each activation is rounded to (default: 16 with --config, otherwise 8)"),
                CpuPathOption, ThreadCount)],
            ["embed --model model.safetensors --config config.json --tokenizer tokenizer.json --texts passages.jsonl --max-tokens 2048 --threads 4 --out vectors.jsonl",
             "embed --synthetic --text \"how do I check a signature\" --out query.jsonl"],
            c => c.Embed(),
            "A vector's numbers are whole: the model's values times 65536. Compare vectors by cosine similarity. Receipts don't cover "
            + "vectors; to check a file of them, run the same command again and compare the SHA-256 it prints."),

        new("rotate", "Hand trust from one signing key to another.",
            "--old-key FILE --new-key FILE --out FILE [--password-env VAR] [--force]",
            [new("Options",
                new("--old-key", "FILE", "signing key that verifiers already trust"),
                new("--new-key", "FILE", "signing key to hand trust to"),
                new("--out", "FILE", "rotation to write; verifiers pass it with --rotations"),
                PasswordEnv, Force)],
            ["rotate --old-key keys/signing-key.json --new-key newkeys/signing-key.json --out rotation.json"], c => c.Rotate(),
            "Both keys sign the rotation. If both files are encrypted, they must use the same password."),

        new("revoke", "Write a signed list of keys that must no longer be trusted.",
            "--key FILE --revoke KEYID[,KEYID...] --out FILE [OPTIONS]",
            [new("Options",
                new("--key", "FILE", "signing key of the issuer, which verifiers must have as their --trust key"),
                new("--revoke", "KEYID,...", "key ids to revoke, as keygen printed them"),
                new("--out", "FILE", "revocation list to write; verifiers pass it with --revocations"),
                PasswordEnv, Force)],
            ["revoke --key keys/signing-key.json --revoke KEYID --out revocation.json"], c => c.Revoke()),

        new("link", "State that one receipt follows another.",
            "--key FILE --previous RECEIPT --next RECEIPT --out FILE [OPTIONS]",
            [new("Options",
                new("--key", "FILE", "signing key"),
                new("--previous", "RECEIPT", "earlier receipt"),
                new("--next", "RECEIPT", "later receipt"),
                new("--out", "FILE", "link to write; verifiers pass it with --links"),
                PasswordEnv, Force)],
            ["link --key keys/signing-key.json --previous first.receipt.json --next second.receipt.json --out link.json"], c => c.Link()),

        new("stamp", "Start a timestamp for a file, using public OpenTimestamps calendars.",
            "[--calendars URL,URL] FILE...",
            [new OptionGroup("Options", Calendar)],
            ["stamp story.receipt.json"], c => c.Stamp(),
            "Sends a hash of the file's hash over the network and writes FILE.ots next to the file. Run upgrade on that some hours later.", Files: true),

        new("upgrade", "Finish timestamps once they are in a Bitcoin block.",
            "[--calendars URL,URL] FILE.ots...",
            [new OptionGroup("Options", Calendar with { Help = "OpenTimestamps calendars to ask besides the usual public ones, if the timestamp waits for them" })],
            ["upgrade story.receipt.json.ots"], c => c.Upgrade(),
            "Needs the network. Exits with code 1 while any timestamp is still waiting.", Files: true),

        new("tiles", "Split a model into hashed tiles, to run it within a memory budget.",
            "--out DIR MODEL [--key FILE --manifest FILE] [OPTIONS]",
            [new("Options",
                new("--out", "DIR", "where to write the tiles"),
                new("--key", "FILE", "signing key for the manifest"),
                new("--manifest", "FILE", "signed manifest to write; record and verify need it"),
                Force with { Help = "overwrite the --manifest file if it already exists; tiles need no --force" },
                PasswordEnv,
                new("--tile-bytes", "N", "largest tile in bytes (default: 262144)"),
                new("--activations", "8|16", "activation bits the manifest fixes for every run (default: 16 with --config, otherwise 8)")),
             new("MODEL, one of --model-dir, --model or --synthetic",
                [.. Files260K, Config, Synthetic])],
            ["tiles --model-dir models --tile-bytes 4096 --key keys/signing-key.json --manifest story.manifest.json --out tiles",
             "tiles --model model.safetensors --config config.json --tokenizer tokenizer.json --key keys/signing-key.json --manifest model.manifest.json --out tiles"],
            c => c.Tiles(),
            "The whole int8 model must fit in memory while it is split."),

        new("plan", "Show the memory, compute and reads a run from tiles needs.",
            "--manifest FILE --memory BYTES (--prompt-tokens N | --tokens \"1 2 3\") [OPTIONS]",
            [new("Options",
                new("--manifest", "FILE", "the model's manifest; its signatures are not checked"),
                new("--memory", "BYTES", "memory budget, such as 200k, 64m or 2g"),
                new("--prompt-tokens", "N", "length of the prompt in tokens"),
                Tokens, Steps,
                new("--max-macs", "N", "most multiply-adds the run may do"),
                new("--sampling", null, "plan for a temperature above 0"),
                ThreadCount with { Help = "number of threads (default: 1)" })],
            ["plan --manifest story.manifest.json --prompt-tokens 5 --steps 48 --memory 200k"], c => c.Plan(),
            "Exits with code 1 if the run doesn't fit."),

        new("verify-manifest", "Check a manifest's signatures and, with --tiles, every tile.",
            "--trust FILE [--tiles DIR] [OPTIONS] MANIFEST...",
            [new("Options",
                new("--trust", "FILE", "public key of the signer"),
                new("--tiles", "DIR", "also read every tile in this directory and check it"),
                new("--tile-cache", "BYTES", "with --tiles: keep recently used tiles in memory, up to this size"),
                Rotations, Revocations, Verbose)],
            ["verify-manifest --trust keys/public-key.json --tiles tiles story.manifest.json"], c => c.VerifyManifest(), Files: true),

        new("check-contract", "Check that a plan of tool calls keeps to its policy, without running it.",
            "[--verbose] CONTRACT...",
            [new("Options", Verbose with { Help = "list every step with the tool it calls and how sensitive its result is" })],
            ["check-contract reply.contract.json"], c => c.CheckContract(),
            "Prints the most a run can cost, the most sensitive data it can send off the machine, and the contract's hash. "
            + "Contracts are written with the DotProof.Contracts library for F#.", Files: true),

        new("verify-run", "Check the signed record of a contract's run.",
            "--trust FILE --contract FILE [--receipts F1,F2,...] [OPTIONS] RUN",
            [new("Options",
                new("--trust", "FILE", "public key of the signer of the record and of the receipts"),
                new("--contract", "FILE", "the contract you expect the run to have kept to"),
                new("--receipts", "F1,F2,...", "the receipts of the run's model calls, in any order"),
                Rotations, Revocations, Verbose)],
            ["verify-run --trust keys/public-key.json --contract reply.contract.json --receipts draft.receipt.json reply.run.json"], c => c.VerifyRun(),
            "Doesn't run the model: use verify on the same receipts for that. For other tools, the record is the signer's word.", Files: true),

        new("seal-release", "Sign the packages of a release.",
            "--key FILE --out FILE [OPTIONS] PACKAGE.nupkg...",
            [new("Options",
                new("--key", "FILE", "signing key"),
                new("--out", "FILE", "release seal to write"),
                PasswordEnv, Force)],
            ["seal-release --key release-key/signing-key.json --out Example.1.0.0.release.json Example.1.0.0.nupkg"], c => c.SealRelease(),
            "Takes NuGet packages as they were built, before nuget.org adds its signature. They must have the same version and name the same commit. "
            + "Check that commit and the hashes it prints before you publish the seal.", Files: true),

        new("verify-release", "Check downloaded packages against a release's seal.",
            "--trust FILE --seal FILE [OPTIONS] PACKAGE.nupkg...",
            [new("Options",
                new("--trust", "FILE", "public key of the release's signer; the key inside a seal is never trusted by itself"),
                new("--seal", "FILE", "the release seal"),
                new("--version", "V", "fail unless the release is this version"),
                new("--commit", "HASH", "fail unless the release is from this commit"),
                new("--all", null, "fail unless every package of the release is given"),
                Rotations, Revocations, Verbose)],
            ["verify-release --trust release-key.json --seal Example.1.0.0.release.json example.1.0.0.nupkg"], c => c.VerifyRelease(),
            "A package passes if it is the sealed one byte for byte, apart from the signature file that nuget.org adds. That signature is not checked.", Files: true),
    ];
}
