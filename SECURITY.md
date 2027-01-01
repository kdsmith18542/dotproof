# Security policy

## Supported versions

DotProof is in preview. Security fixes go into the `main` branch and the next published version. Older versions and commits don't get separate fixes.

## Reporting a vulnerability

Please don't report a vulnerability in a public issue, pull request or discussion. [Report it privately on GitHub](https://github.com/kdsmith18542/dotproof/security/advisories/new) instead. You need a GitHub account, and only you and the maintainer can see the report.

Please include:

- the commit or version, the .NET version, and the operating system and processor type
- the commands or code that show the problem, and any files they need
- what an attacker could do with it

Don't send a real signing key or password. Make a new key with `dotproof keygen` for the example.

The maintainer will answer in the report, and you can work on the fix together there. Please keep the problem private until a fix is out. The published advisory can credit you if you like.

## What counts as a vulnerability

For example:

- a receipt, manifest, link, rotation or revocation list that passes verification when it shouldn't
- a key that is trusted when it shouldn't be, or a revoked key that is still accepted when its revocation list was given
- a package that passes `verify-release` though it isn't the sealed one
- a timestamp proof that is accepted for the wrong receipt or time
- a signing key or password that leaks into output, receipts or error messages, or a weakness in how keys are encrypted
- a malformed file that runs code, writes outside the chosen output paths, or uses up memory

A run that gives different results on two machines is normally a bug, so open a [public issue](https://github.com/kdsmith18542/dotproof/issues) for it. Report it privately if it could make a false receipt pass.

These limits are known and documented, so they aren't vulnerabilities by themselves:

- Signatures alone don't show that a run is true. [Only a replay does](README.md#what-a-receipt-proves).
- A signing key is stored as plain text unless you [encrypt it](docs/keys.md#encrypted-signing-keys).
- Revocation lists [aren't fetched or checked for age](docs/keys.md#limits), and a compromised root key can't be recovered.
- Timestamps depend on [block headers that the verifier supplies](docs/receipts.md#timestamps).
