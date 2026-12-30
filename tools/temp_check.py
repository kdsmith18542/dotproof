import json, math, random, subprocess, sys
from tokenizers import Tokenizer
D = "models/smollm2-135m/"
if sys.argv[1] == "make":
    texts = []
    for f in subprocess.check_output(["git", "ls-files"], text=True).split():
        try: t = open(f, encoding="utf-8").read()
        except UnicodeDecodeError: continue
        texts.append(t); texts += t.split("\n")
    cases = json.load(open("tests/DotProof.Kernels.Tests/byte-level-cases.json"))
    def walk(x):
        if isinstance(x, str): texts.append(x)
        elif isinstance(x, list): [walk(y) for y in x]
        elif isinstance(x, dict): [walk(y) for y in x.values()]
    walk(cases)
    r = random.Random(4); pool = "".join(sorted(set("".join(texts))))
    vocab = [v for v in json.load(open(D + "tokenizer.json", encoding="utf-8"))["model"]["vocab"]]
    ranges = [(32, 127), (160, 1424), (0x900, 0xE00), (0x3040, 0x30FF), (0x4E00, 0x9FFF), (0xAC00, 0xD7A3), (0x1F300, 0x1FAFF)]
    for _ in range(30000):
        out = ""
        for _ in range(r.randint(1, 12)):
            k = r.random()
            if k < .5: out += r.choice(vocab).replace("\u0120", " ").replace("\u010a", "\n")
            elif k < .7: out += r.choice(pool)
            else:
                a, b = r.choice(ranges); out += "".join(chr(r.randint(a, b)) for _ in range(r.randint(1, 4)))
        texts.append(out)
    json.dump(sorted(set(texts)), open("texts.json", "w"))
elif sys.argv[1] == "ids":
    tok = Tokenizer.from_file(D + "tokenizer.json"); ids = json.load(open("texts.json.ids"))
    used = set(); bad = refused = total = 0
    for t, mine in ids.items():
        if mine is None: refused += 1; continue
        ref = tok.encode(t).ids; total += len(ref); used |= set(ref)
        if ref != mine:
            bad += 1
            if bad < 5: print("DIFF", ascii(t)[:200], ref[:40], mine[:40])
    print(f"CHECK tokenizer: {len(ids)} texts, {total} tokens, {len(used)} distinct ids, {refused} refused by dotproof, {bad} different")
else:
    import torch, transformers
    from transformers import AutoModelForCausalLM
    print("CHECK versions", torch.__version__, transformers.__version__)
    tok = Tokenizer.from_file(D + "tokenizer.json"); m = AutoModelForCausalLM.from_pretrained(D, dtype=torch.float64).eval()
    s = n = right = 0
    for i, t in enumerate(open("tests/DotProof.Kernels.Tests/smollm2-accuracy.txt", encoding="utf-8").read().split("\n===\n")):
        x = torch.tensor([tok.encode(t.strip("\n")).ids])
        with torch.no_grad(): lg = m(x).logits[0, :-1]
        l = torch.nn.functional.cross_entropy(lg, x[0, 1:], reduction="sum").item(); r = (lg.argmax(-1) == x[0, 1:]).sum().item()
        print(f"CHECK float text {i+1}: {len(lg)} predictions, loss {l/len(lg):.4f}, right {r}"); s += l; n += len(lg); right += r
    print(f"CHECK float all: {n} predictions, loss {s/n:.4f}, right {right}")
