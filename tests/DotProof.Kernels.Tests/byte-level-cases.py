"""Writes byte-level-cases.json: the ids Hugging Face's tokenizers library gives for byte-level-tokenizer.json.

    pip install tokenizers && python byte-level-cases.py

byte-level-tokenizer.json has the settings, special tokens and byte tokens of SmolLM2's tokenizer.json, with a vocabulary
of 512 trained for these tests. Pass another tokenizer.json and an output file to make cases for that one.
"""
import json
import pathlib
import sys

import tokenizers

TEXTS = [
    "", " ", "  ", "   ", "\n", "\n\n", " \n", "\t\tx", "x ", "x  ", "x  y", "x   y", "x \n y", "a\r\nb",
    "Hello, world!", "Once upon a time", " leading space", "The quick brown fox jumps over the lazy dog.",
    "don't we'll they're I've I'm he'd it's 'tis O'Neil 'S 'LL ''s '", "it 's", "x'ss",
    "0", "42", " 42", "3.14159", "v2 is 10x", "1 234 567", "a1b2c3", "x  1", "1  x",
    "\u00bd \u2167 \u0663 \u4e09",
    "caf\u00e9 cafe\u0301 na\u00efve \u00df", "\u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac \u0420\u0443\u0441\u0441\u043a\u0438\u0439",
    "\u4e2d\u6587 \u65e5\u672c\u8a9e \ud55c\uad6d\uc5b4", "\u0939\u093f\u0928\u094d\u0926\u0940", "\u0627\u0644\u0639\u0631\u0628\u064a\u0629",
    "\U0001f642 \U0001f469\u200d\U0001f4bb \U0001f1fa\U0001f1f8", "\U0001d54f\U00020000",
    "a\u00a0b\u3000c\u2028d\u0085e", "a\u200bb\ufeffc", "\u0000\u007f\u001f", "\u0120\u0100",
    "for (int i = 0; i < n; i++) { x[i] += 1; }\n\n    return x;\n", "a_b __init__ --flag => () //",
    "<|endoftext|>", "<|im_start|>user\nHi there<|im_end|>\n<|im_start|>assistant\n", "x <|im_end|> y", "<|im_start|", "<<|im_end|>>", "<|IM_END|>",
    "<file_sep><filename>", "<repo_name>dotproof<reponame>",
    "a" * 300, "ab" * 100, "=" * 65, " " * 40 + "x",
]

here = pathlib.Path(__file__).parent
source = sys.argv[1] if len(sys.argv) > 1 else here / "byte-level-tokenizer.json"
target = sys.argv[2] if len(sys.argv) > 2 else here / "byte-level-cases.json"
tok = tokenizers.Tokenizer.from_file(str(source))
tok = tok.compile() if hasattr(tok, "compile") else tok  # tokenizers 1.0 and later
cases = [{"text": t, "ids": tok.encode(t).ids} for t in TEXTS]
for c in cases:
    c["decoded"] = tok.decode(c["ids"])
with open(target, "w", encoding="ascii", newline="\n") as f:
    f.write("[\n" + ",\n".join("  " + json.dumps(c) for c in cases) + "\n]\n")
print(f"tokenizers {tokenizers.__version__}: {len(cases)} cases")
