# Keys

A signing key is a pair of private keys, ML-DSA-65 and Ed25519, that are always used together. Its key id is a SHA-256 over both public keys. The same kind of key signs receipts, manifests, rotations, revocations, links, contract runs and [releases](releases.md).

`keygen` writes two files:

```sh
dotproof keygen --out keys
```

- `signing-key.json` is private. It is plain text unless you encrypt it. On Linux and macOS, `keygen` makes it readable only by you. On Windows it gets the folder's default permissions.
- `public-key.json` is for the people who verify your receipts. They should get it from you directly, not alongside a receipt.

## Encrypted signing keys

Pass `--password-env` to encrypt the signing key. It names an environment variable that holds the password, which keeps the password out of shell history and process lists.

```sh
export DOTPROOF_SIGNING_KEY_PASSWORD='...'
dotproof keygen --out keys --password-env DOTPROOF_SIGNING_KEY_PASSWORD
dotproof record --key keys/signing-key.json \
  --password-env DOTPROOF_SIGNING_KEY_PASSWORD --model-dir models --prompt "Once upon a time" --out story.receipt.json
```

Every command that reads a signing key takes the same option. A key that isn't encrypted doesn't need the password, but the variable must still be set if you name it. The other examples on this page use a plain key, so add the option if yours is encrypted.

The key is encrypted with AES-256-GCM. The AES key is derived from the password with PBKDF2-HMAC-SHA256, using 600,000 iterations and a random 32-byte salt. A wrong password or an edited file is refused.

Encryption protects the file only while it is stored. Anyone who gets the file can try to guess a weak password offline, and anyone who can read the running process's environment can read the password.

## Key rotation

A rotation hands trust from one key to another. The old key signs the new key's public keys, and the new key signs the same statement.

```sh
dotproof keygen --out newkeys
dotproof rotate --old-key keys/signing-key.json --new-key newkeys/signing-key.json --out rotation.json
dotproof verify --trust keys/public-key.json \
  --rotations rotation.json --model-dir models story.receipt.json
```

The verifier starts from the `--trust` key, called the root, and follows any chain of valid rotations. The files can be given in any order. Receipts and manifests signed by a key reached this way are accepted like the root's own. The old key stays trusted until it is revoked.

## Revocation

The root can revoke keys with a signed list of key ids:

```sh
dotproof revoke --key keys/signing-key.json --revoke <key-id> --out revocation.json
dotproof verify --trust keys/public-key.json \
  --rotations rotation.json --revocations revocation.json --model-dir models story.receipt.json
```

- Only the root's list counts. A command that is given a list from any other key, or with an invalid seal, stops with exit code 1 and checks nothing else. In the library, `KeyRotationVerifier.Resolve` ignores such a list, so check `SealValid()` and the issuer first.
- Use it to drop a compromised key that was rotated to, or to retire the root itself in favour of its successor.
- Only the listed keys are removed. Keys that a revoked key rotated to stay trusted unless they are listed too, and the commands print a warning that names them. If a key was stolen, list every key it handed trust to that you don't know. There is no warning for a root that retired itself.

### Limits

- A revocation works only for verifiers that have the list and pass it with `--revocations`. DotProof doesn't fetch lists or check their age.
- `stamp` can timestamp a revocation list, but the verifier doesn't use that time.
- If the root itself is compromised, its rotations and revocations can't be told apart from genuine ones. Verifiers then have to stop trusting it.
