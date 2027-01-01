#!/usr/bin/env bash
# Tests an installed dotproof command. Every step names the exit code it must give.
#
#   bash tests/tool-test.sh [MODELS [OUT]]
#
# MODELS is a folder with stories260K.bin and tok512.bin; without it only the built-in model is used. With OUT, the
# receipts and their public key are written there, for another machine to verify. dotproof must be on the PATH.
set -euo pipefail

fixture=$(cd "$(dirname "$0")/DotProof.Kernels.Tests" && pwd)/gate3-fixture
models=${1:+$(cd "$1" && pwd)}
out=${2:-}
if [ -n "$out" ]; then mkdir -p "$out"; out=$(cd "$out" && pwd); fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"

# expect CODE TEXT COMMAND...: the command must end with this exit code and print this text.
expect() {
  local want=$1 text=$2 code=0
  shift 2
  dotproof "$@" > output.txt 2>&1 || code=$?
  if [ "$code" -ne "$want" ] || ! grep -qF -- "$text" output.txt; then
    cat output.txt
    echo "FAIL: dotproof $*: expected exit code $want and \"$text\", got exit code $code."
    exit 1
  fi
  echo "ok   exit code $code: dotproof $1 ... ($text)"
}

dotproof --version
expect 0 "verify-manifest" --help
expect 0 "--replay MODE" verify --help
expect 0 "Key id" keygen --out keys
expect 0 "Key id" keygen --out other

# check NAME TOKENIZER MODEL...: receipts from files and from tiles, checked against both, and everything that must fail.
check() {
  local name=$1 tokenizer=$2
  shift 2
  local trust=(--trust keys/public-key.json) tiled=(--manifest "$name.manifest.json" --tiles "$name-tiles")
  expect 0 "sealed by" record --key keys/signing-key.json "$@" --prompt "Once upon a time" --steps 48 --temperature-q16 65536 --seed 7 --out "$name.receipt.json"
  expect 0 "every step was recomputed" verify "${trust[@]}" "$@" "$name.receipt.json"
  expect 0 "no step was recomputed" verify "${trust[@]}" --replay none "$name.receipt.json"
  expect 0 "sealed by" tiles "$@" --tile-bytes 1024 --key keys/signing-key.json --manifest "$name.manifest.json" --out "$name-tiles"
  expect 0 "manifest(s) verified" verify-manifest "${trust[@]}" --tiles "$name-tiles" "$name.manifest.json"
  local prompt=(--tokens "1 5 77")
  if [ -n "$tokenizer" ]; then prompt=(--prompt "Once upon a time" --tokenizer "$tokenizer"); fi
  expect 0 "sealed by" record --key keys/signing-key.json "${tiled[@]}" --memory 200k "${prompt[@]}" --steps 48 --out "$name-tiled.receipt.json"
  expect 0 "every step was recomputed" verify "${trust[@]}" "$@" "$name.receipt.json" "$name-tiled.receipt.json"
  expect 0 "every step was recomputed" verify "${trust[@]}" "${tiled[@]}" --memory 200k "$name.receipt.json" "$name-tiled.receipt.json"

  # A changed receipt, a key that isn't trusted and a damaged tile.
  sed 's/"seed": "7"/"seed": "8"/' "$name.receipt.json" > changed.json
  if cmp -s "$name.receipt.json" changed.json; then echo "FAIL: the edit changed nothing."; exit 1; fi
  expect 1 "FAIL changed.json" verify "${trust[@]}" "$@" changed.json
  expect 1 "trusted key" verify --trust other/public-key.json "$@" "$name.receipt.json"
  expect 1 "trusted key" verify-manifest --trust other/public-key.json "$name.manifest.json"
  local tiles=("$name-tiles"/*)
  printf 'X' | dd of="${tiles[0]}" bs=1 seek=7 conv=notrunc 2> dd.txt
  expect 1 "FAIL $name.manifest.json" verify-manifest "${trust[@]}" --tiles "$name-tiles" "$name.manifest.json"
  expect 1 "FAIL $name.receipt.json" verify "${trust[@]}" "${tiled[@]}" "$name.receipt.json"
}

check synthetic "" --synthetic
if [ -n "$models" ]; then
  check sampled "$models/tok512.bin" --model-dir "$models"
  expect 1 "model files" verify --trust keys/public-key.json --model-dir "$models" synthetic.receipt.json
fi

# An existing file is overwritten only with --force.
rotate=(rotate --old-key keys/signing-key.json --new-key other/signing-key.json --out rotation.json)
expect 0 "sealed by both keys" "${rotate[@]}"
cp rotation.json rotation.before
expect 2 "rotation.json already exists; add --force to overwrite it." "${rotate[@]}"
cmp rotation.json rotation.before
echo old > rotation.json
expect 0 "sealed by both keys" "${rotate[@]}" --force
if grep -qx old rotation.json; then echo "FAIL: --force didn't overwrite the file."; exit 1; fi

# A symbolic link with a relative target, given by its bare name. Without the right to make links, Windows makes a copy instead.
echo old > linked.json
ln -s linked.json link.json
if [ -L link.json ]; then
  expect 0 "sealed by both keys" "${rotate[@]/%rotation.json/link.json}" --force
  if [ ! -L link.json ] || grep -qx old linked.json; then echo "FAIL: --force didn't write where the link leads."; exit 1; fi
fi

# Linux refuses to follow another user's link in a shared folder such as /tmp, and so must --force. Making one needs root, so only CI does.
if [ -n "${CI:-}" ] && [ "$(cat /proc/sys/fs/protected_symlinks 2> /dev/null)" = 1 ] && [ "$(id -u)" -ne 0 ] && sudo -n true 2> /dev/null; then
  mkdir -m 1777 shared
  echo precious > mine.json
  sudo -n ln -s "$PWD/mine.json" shared/planted.json
  sudo -n chown -h nobody shared/planted.json
  expect 2 "denied" "${rotate[@]/%rotation.json/shared/planted.json}" --force
  if ! grep -qx precious mine.json; then echo "FAIL: --force followed another user's link."; exit 1; fi
fi

# Vectors: a file of texts and a single text, the same whatever the thread count.
printf '{"id":"a","text":"Once upon a time"}\n{"id":"b","text":"There was a dog"}\n' > texts.jsonl
expect 0 "2 vector(s) of" embed --synthetic --texts texts.jsonl --out vectors.jsonl
expect 0 "2 vector(s) of" embed --synthetic --texts texts.jsonl --threads 2 --path Scalar --out again.jsonl
cmp vectors.jsonl again.jsonl
expect 0 "1 vector(s) of" embed --synthetic --text "Once upon a time" --out query.jsonl
if [ "$(head -n 1 vectors.jsonl | sed 's/"id":"a"/"id":"text"/')" != "$(cat query.jsonl)" ]; then echo "FAIL: --text gives another vector than --texts."; exit 1; fi
expect 2 "vectors.jsonl already exists" embed --synthetic --texts texts.jsonl --out vectors.jsonl

# A receipt for vectors. Its name doesn't end in .receipt.json, because CI runs verify on those.
expect 0 "sealed by" embed --synthetic --texts texts.jsonl --out sealed.jsonl --key keys/signing-key.json --receipt sealed.json
cmp vectors.jsonl sealed.jsonl
vectors=(verify-vectors --trust keys/public-key.json --vectors sealed.jsonl)
expect 0 "Every one was recomputed." "${vectors[@]}" --synthetic --texts texts.jsonl sealed.json
expect 0 "Recomputed 1 of them." "${vectors[@]}" --synthetic --texts texts.jsonl --replay spot --spot-texts 1 sealed.json
expect 0 "None was recomputed" "${vectors[@]}" --replay none sealed.json
sed '2s/"vector":\[/&1/; 2s/\[1-/[1/' vectors.jsonl > changed.jsonl
if cmp -s vectors.jsonl changed.jsonl; then echo "FAIL: the edit changed nothing."; exit 1; fi
expect 1 "vector 2 differs" "${vectors[@]/%sealed.jsonl/changed.jsonl}" --replay none sealed.json
sed 's/a dog/a cat/' texts.jsonl > other-texts.jsonl
expect 1 "text 2 differs" "${vectors[@]}" --synthetic --texts other-texts.jsonl sealed.json
expect 1 "trusted key" verify-vectors --trust other/public-key.json --vectors sealed.jsonl --replay none sealed.json

# Options that don't fit together.
expect 2 "No model is given" verify --trust keys/public-key.json synthetic.receipt.json
expect 2 "--memory needs --manifest" verify --trust keys/public-key.json --synthetic --memory 1g synthetic.receipt.json
expect 2 "Unknown option --revocation for verify" verify --trust keys/public-key.json --synthetic --revocation r.json synthetic.receipt.json

# A receipt and its timestamp made earlier. The block was made for this test, at the lowest difficulty.
stamped=(verify --trust "$fixture.public-key.json" --synthetic --timestamps "$fixture.receipt.json.ots" --blocks "$fixture.blocks.txt" "$fixture.receipt.json")
expect 0 "it existed by 2026-12-31 00:00 UTC" "${stamped[@]}" --min-difficulty 0
expect 1 "FAIL timestamp" "${stamped[@]}"

if [ -n "$out" ]; then cp keys/public-key.json ./*.receipt.json "$out"; fi
echo PASS
