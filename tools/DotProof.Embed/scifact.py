"""The Python side of the embedding test (README.md): prepares SciFact, runs the float model, and compares.

  prepare DIR                     turn corpus.jsonl, queries.jsonl and test.tsv in DIR into texts.jsonl
  tokens MODEL_DIR TEXTS EXACT    check that the token ids in EXACT, which DotProof.Embed wrote, are the ones Hugging
                                  Face's tokenizers library gives for TEXTS
  float MODEL_DIR TEXTS EXACT OUT.npz
                                  the same check, then run the float model on those token ids
  same FILE FILE ...              fail unless every text that is in two files has the same tokens and vector in both,
                                  and every file shares a text with another
  score DIR EXACT_DIR FLOAT_DIR   search quality of both models on SciFact's test queries
"""
import base64
import collections
import glob
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

SHA256 = {
    "corpus.jsonl": "f0d32db0d156b526d75921ed7a76f2cb912902631c87248c5c97c617bad0b60c",
    "queries.jsonl": "9db7df096f7414435d52bafcbacf814c30cea50eb565c1e8fa6d11440759bba8",
    "test.tsv": "0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c",
}
# The query prompt Qwen3-Embedding publishes for search; documents have none.
PROMPT = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
MAX_TOKENS = 2048  # as in Program.cs
MAX_RECALL_LOSS = 0.01
WIDTH = 1024


def lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def qrels(folder):
    relevant = collections.defaultdict(dict)
    with open(os.path.join(folder, "test.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            query, doc, score = line.split("\t")
            if int(score) > 0:
                relevant[query][doc] = int(score)
    return relevant


def prepare(folder):
    for name, expected in SHA256.items():
        with open(os.path.join(folder, name), "rb") as f:
            actual = hashlib.sha256(f.read()).hexdigest()
        if actual != expected:
            sys.exit(f"{name} has SHA-256 {actual}, expected {expected}")
    relevant = qrels(folder)
    docs = lines(os.path.join(folder, "corpus.jsonl"))
    queries = [q for q in lines(os.path.join(folder, "queries.jsonl")) if q["_id"] in relevant]
    with open(os.path.join(folder, "texts.jsonl"), "w", encoding="utf-8") as out:
        for d in docs:
            out.write(json.dumps({"id": "d" + d["_id"], "text": (d["title"] + " " + d["text"]).strip()}) + "\n")
        for q in queries:
            out.write(json.dumps({"id": "q" + q["_id"], "text": PROMPT + q["text"]}) + "\n")
    print(f"{len(docs)} documents, {len(queries)} queries")


def check_tokens(model_dir, texts, rows):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    by_id = {t["id"]: t["text"] for t in lines(texts)}
    for row in rows:
        ids = tokenizer.encode(by_id[row["id"]]).ids
        if len(ids) > MAX_TOKENS:
            ids = ids[: MAX_TOKENS - 1] + ids[-1:]
        if ids != row["tokens"] or ids[-1] != 151643:
            sys.exit(f"{row['id']}: the tokenizers disagree, or the text doesn't end with <|endoftext|>")
    print(f"{len(rows)} texts: same token ids as Hugging Face's tokenizers; {sum(len(r['tokens']) for r in rows)} tokens")


def run_float(model_dir, texts, exact, out):
    rows = lines(exact)
    check_tokens(model_dir, texts, rows)
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(model_dir, dtype=torch.float32).eval()
    vectors = np.zeros((len(rows), WIDTH), np.float32)
    start = time.time()
    with torch.inference_mode():
        for i, row in enumerate(rows):  # one text at a time, so padding can't matter
            vectors[i] = model(input_ids=torch.tensor([row["tokens"]]), use_cache=False).last_hidden_state[0, -1].numpy()
    seconds = time.time() - start
    print(f"float model: {sum(len(r['tokens']) for r in rows) / seconds:.0f} tokens/s")
    np.savez(out, ids=[r["id"] for r in rows], vectors=vectors)
    exact_vectors = np.stack([vector(r) for r in rows])
    cos = np.sum(unit(exact_vectors) * unit(vectors), axis=1)
    print(f"cosine between exact and float vectors: lowest {cos.min():.5f}, median {np.median(cos):.5f}")


def vector(row):
    v = np.frombuffer(base64.b64decode(row["vector"]), "<i4")
    if v.shape != (WIDTH,):
        sys.exit(f"{row['id']} has no vector of {WIDTH} numbers")
    return v.astype(np.float64)


def unit(m):
    m = m.astype(np.float64)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def same(files):
    first, shared = {}, collections.Counter()
    for f in files:
        for row in lines(f):
            vector(row)
            value = (row["tokens"], row["vector"])
            other, expected = first.setdefault(row["id"], (f, value))
            if other == f:
                continue
            if expected != value:
                sys.exit(f"FAIL exactness: {row['id']} differs between {other} and {f}")
            shared[f] += 1
            shared[other] += 1
    for f in files:
        print(f"  {f}: {shared[f]} comparisons")
    if any(shared[f] == 0 for f in files):
        sys.exit("FAIL exactness: a file shares no text with the others")
    print("PASS exactness: every vector is the same, bit for bit")


def score(folder, exact_dir, float_dir):
    relevant = qrels(folder)
    expected = {t["id"] for t in lines(os.path.join(folder, "texts.jsonl"))}
    exact = {}
    for f in glob.glob(os.path.join(exact_dir, "**", "exact.jsonl"), recursive=True):
        for row in lines(f):
            exact[row["id"]] = vector(row)
    floats = {}
    for f in glob.glob(os.path.join(float_dir, "**", "float.npz"), recursive=True):
        with np.load(f) as z:
            floats.update(zip(z["ids"].tolist(), z["vectors"]))
    if set(exact) != expected or set(floats) != expected:
        sys.exit(f"{len(exact)} exact and {len(floats)} float vectors, expected {len(expected)} of each")

    docs = sorted(i for i in expected if i[0] == "d")
    queries = sorted(i for i in expected if i[0] == "q")
    top, recall, results = {}, {}, {}
    for name, vectors in (("exact", exact), ("float", floats)):
        scores = unit(np.stack([vectors[q] for q in queries])) @ unit(np.stack([vectors[d] for d in docs])).T
        order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
        top[name] = [[docs[j][1:] for j in row] for row in order]
        recalls, ndcgs = [], []
        for q, found in zip(queries, top[name]):
            rel = relevant[q[1:]]
            recalls.append(sum(d in rel for d in found) / len(rel))
            dcg = sum(rel.get(d, 0) / math.log2(r + 2) for r, d in enumerate(found))
            ideal = sum(g / math.log2(r + 2) for r, g in enumerate(sorted(rel.values(), reverse=True)[:10]))
            ndcgs.append(dcg / ideal)
        recall[name] = np.array(recalls)
        results[name] = (np.mean(recalls), np.mean(ndcgs))
        print(f"{name}: recall@10 {results[name][0]:.4f}, nDCG@10 {results[name][1]:.4f}")
    overlap = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(top["exact"], top["float"])])
    order = sorted(expected)
    cos = np.sum(unit(np.stack([exact[i] for i in order])) * unit(np.stack([floats[i] for i in order])), axis=1)
    worse, better = int((recall["exact"] < recall["float"]).sum()), int((recall["exact"] > recall["float"]).sum())
    print(f"same documents in the top 10: {overlap:.1%}; queries with lower recall {worse}, higher {better}, of {len(queries)}")
    print(f"cosine, exact against float: lowest {cos.min():.5f}, 1st percentile {np.percentile(cos, 1):.5f}, median {np.median(cos):.5f}; {np.mean(cos >= 0.999):.1%} at 0.999 or more")
    loss = results["float"][0] - results["exact"][0]
    passed = loss <= MAX_RECALL_LOSS
    print(f"{'PASS' if passed else 'FAIL'} search quality: recall@10 changed by {-100 * loss:+.2f} points; the limit is {-100 * MAX_RECALL_LOSS:+.2f}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    command, args = sys.argv[1], sys.argv[2:]
    if command == "prepare":
        prepare(*args)
    elif command == "tokens":
        check_tokens(args[0], args[1], lines(args[2]))
    elif command == "float":
        run_float(*args)
    elif command == "same":
        same(args)
    elif command == "score":
        score(*args)
    else:
        sys.exit(__doc__)
