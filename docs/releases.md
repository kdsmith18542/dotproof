# Release seals

A release seal is a signed list of a release's NuGet packages: their version, the commit they name, and the SHA-256 of each package and of every file in it. It is signed like a receipt, with both ML-DSA-65 (post-quantum) and Ed25519, and both signatures must be valid.

## Checking a DotProof release

A sealed DotProof release has two more files:

- `DotProof.VERSION.release.json`, the seal, attached to the [GitHub release](https://github.com/kdsmith18542/dotproof/releases)
- `release-public-key.json`, the public key, in the root of this repository at the release's tag

0.1.0-preview.4 is the first sealed release. A release without these files isn't sealed.

The key id of DotProof's release key is `261153d55751fb0b88edbded9a7cba0b6542dc71ce1411920ced96bb7ef0fc14`.

Download both files and the packages you want to check, with the version you use:

```sh
v=VERSION
curl -fLO "https://raw.githubusercontent.com/kdsmith18542/dotproof/v$v/release-public-key.json"
curl -fLO "https://github.com/kdsmith18542/dotproof/releases/download/v$v/DotProof.$v.release.json"
curl -fLO "https://api.nuget.org/v3-flatcontainer/dotproof.tool/$v/dotproof.tool.$v.nupkg"

dotproof verify-release --trust release-public-key.json --seal "DotProof.$v.release.json" \
  --version "$v" "dotproof.tool.$v.nupkg"
```

The command exits with code 0 only if the seal is valid and every package given matches it. It also prints the release's commit and the id of the key. Add `--all` to require every package of the release.

NuGet keeps the package files that your projects use in `~/.nuget/packages/ID/VERSION`, with the id in lower case, and you can check those the same way.

## What is checked

nuget.org adds its own signature to every package, as a file named `.signature.p7s`, so a download isn't the same file that was uploaded. `verify-release` takes that signature out and compares the rest with the seal. The result must be the sealed package byte for byte. If it isn't, the command names the files that were changed, added or removed.

nuget.org's signature isn't checked. `dotnet nuget verify` does that.

## Limits

- A seal shows that the key's holder vouched for these packages. It doesn't show that they were built from the commit they name, or that the code is safe.
- Anyone who controls this repository could replace the public key together with the seal. Keep the key from the first release you check, or compare its key id with one you got another way.
- The first copy of `dotproof` can't vouch for itself. Check it with a copy you already trust, or with one [built from source](development.md#packages).
- The seal of an older release stays valid. Pass `--version` to be sure which release you have.
- Revoked keys are refused only if you pass the [revocation list](keys.md#revocation). DotProof doesn't fetch it.

## Sealing your own packages

`seal-release` works with any NuGet packages that have the same version and name the same commit. The .NET SDK puts the commit in a package when `PublishRepositoryUrl` is set.

```sh
dotproof keygen --out release-key --password-env RELEASE_KEY_PASSWORD
dotproof seal-release --key release-key/signing-key.json --password-env RELEASE_KEY_PASSWORD \
  --out Example.1.0.0.release.json Example.1.0.0.nupkg
```

Seal the packages before you upload them. A package that already has a NuGet signature is refused, and so is one with two files whose names differ only in case, or with names that aren't printable ASCII.

From C#, use `NuGetPackage.Read`, `ReleaseStatement.Of` and `ReceiptSigningKey.Seal` to make a seal, and `ReleaseFile.Read` and `ReleaseVerifier.VerifyPackage` to check one. They are in `DotProof.Receipts`.

[File and hash formats](formats.md#releases) describes the format, and [Keys](keys.md) covers encryption, rotation and revocation.
