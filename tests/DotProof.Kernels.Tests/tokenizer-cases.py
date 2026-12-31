"""Writes the *-cases.json files: the ids Hugging Face's tokenizers library gives for the *-tokenizer.json files here.

    pip install tokenizers==0.22.1 && python tokenizer-cases.py

Each tokenizer.json has the settings of a published one, with a vocabulary of about 500 trained for these tests:
byte-level is SmolLM2's kind, llama3 is Llama 3's, qwen is Qwen's and block is Llama 2's. Pass another tokenizer.json and an output file to
make cases for that one, or --train to make all but byte-level-tokenizer.json again.
"""
import json
import pathlib
import sys

import tokenizers
from tokenizers import decoders, models, normalizers, pre_tokenizers, processors, trainers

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
    "He'S we'Re I'vE you'LL 'M 'D '\u017f 'l 'r 'v 'sx 'llx", "1234567 12 123 1234", "12\u0663\u06634 \u00bd\u00bd\u00bd\u00bd", "x!\r\n\n y", "!!\n\n\nx", " !\n", "  \n \t\n  x", " \t \n\r ", "\tword\u00a0word\u2028word",
    "(word) ((word)) $word \u0301word", "x\u0085\u0085y", "  42", " \u00bd", "...\n...", "\r\r\n", "zebra zebras  zebra",
    "<s>", "<s> hi</s>", "hi <s> x", "<s><s>hi", "</s", "<unk>", "<0x41>", "\u2581", "a\u2581b \u2581 c", " \u2581", "[n] x [n]  [n]", "a[n]",
    "<|begin|>hi<|end|> hi", "<think>so</think>",
]

# For the kind that composes characters (NFC).
NFC_TEXTS = [
    "e\u0301", "cafe\u0301s", "e\u0323\u0301 e\u0301\u0323 \u1eb9\u0301", "\u0301e", " \u0301", "a\u0334\u0301", "a\u0345\u0301\u0323", "o\u0308\u0304 \u022b \u00f6\u0304",
    "\u1112\u1161\u11ab\u1100\u1173\u11af", "\ud558\u11ab \ud55c\u11ab", "\u1100\u1100\u1161", "\u212b \u2126 \u212a", "\u0958 \u0915\u093c", "\u2adc \u2add\u0338", "\uf900 \U0002f800",
    "\u0f71\u0f72\u0f73", "\U0001d15e", "\U00011099\U000110ba", "<|im_\u0301end|>", "e<|im_end|>\u0301", "cafe\u0301[\u00e9] [e\u0301]", "\ufb01 \u00bd \u2460",
]

here = pathlib.Path(__file__).parent
LLAMA3 = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def added(token_id, content, normalized=False, special=True):
    return {"id": token_id, "content": content, "single_word": False, "lstrip": False, "rstrip": False, "normalized": normalized, "special": special}


def template(start):
    """Puts the token `start` before a text."""
    return processors.TemplateProcessing(single=f"{start[0]} $A", pair=f"{start[0]} $A {start[0]}:1 $B:1", special_tokens=[start])


def save(tok, name, change):
    root = json.loads(tok.to_str())
    change(root)
    with open(here / name, "w", encoding="ascii", newline="\n") as f:
        json.dump(root, f, indent=1)
        f.write("\n")


def train():
    # Training on the texts themselves gives them some merges; the rest stays bytes.
    corpus = [t for t in TEXTS if len(t) > 3] * 3 + ["the and that with this from have they word there would about other"] * 9

    tok = tokenizers.Tokenizer(models.BPE(ignore_merges=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(tokenizers.Regex(LLAMA3), "isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=499, show_progress=False, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.post_processor = processors.Sequence([processors.ByteLevel(trim_offsets=False), template(("<|begin|>", 500))])

    def llama3(root):
        root["model"]["ignore_merges"] = True
        root["model"]["vocab"]["\u0120zebras"] = 499  # no merge makes this one: only a whole piece can be it
        root["added_tokens"] = [added(500, "<|begin|>"), added(501, "<|end|>"), added(502, "<think>", special=False), added(503, "</think>", special=False)]

    save(tok, "llama3-tokenizer.json", llama3)

    tok = tokenizers.Tokenizer(models.BPE(continuing_subword_prefix="", end_of_word_suffix=""))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(tokenizers.Regex(LLAMA3.replace("{1,3}", "")), "isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=500, show_progress=False, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.post_processor = processors.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)

    def qwen(root):
        root["model"]["continuing_subword_prefix"] = root["model"]["end_of_word_suffix"] = ""
        root["added_tokens"] = [added(500, "<|endoftext|>"), added(501, "<|im_start|>"), added(502, "<|im_end|>"), added(503, "<think>", special=False),
                                added(504, "</think>", special=False), added(505, "[e\u0301]", normalized=True, special=False)]

    save(tok, "qwen-tokenizer.json", qwen)

    first = ["<unk>", "<s>", "</s>"] + [f"<0x{b:02X}>" for b in range(256)]
    tok = tokenizers.Tokenizer(models.BPE(unk_token="<unk>", fuse_unk=True, byte_fallback=True))
    tok.normalizer = normalizers.Sequence([normalizers.Prepend("\u2581"), normalizers.Replace(" ", "\u2581")])
    tok.decoder = decoders.Sequence([decoders.Replace("\u2581", " "), decoders.ByteFallback(), decoders.Fuse(), decoders.Strip(" ", 1, 0)])
    # Words, so that the merges aren't whole texts. Only ASCII, so that other characters fall back to bytes.
    words = [w for t in corpus if t.isascii() and "<" not in t for w in t.split()]
    tok.train_from_iterator(words, trainers.BpeTrainer(vocab_size=511, show_progress=False, special_tokens=first))
    tok.post_processor = template(("<s>", 1))

    def block(root):
        root["model"]["vocab"]["[n]"] = 511
        root["added_tokens"] = [added(0, "<unk>"), added(1, "<s>"), added(2, "</s>"), added(511, "[n]", normalized=True, special=False)]

    save(tok, "block-tokenizer.json", block)


def write_cases(source, target):
    tok = tokenizers.Tokenizer.from_file(str(source))
    tok = tok.compile() if hasattr(tok, "compile") else tok  # tokenizers 1.0 and later
    cases = [{"text": t, "ids": tok.encode(t).ids} for t in TEXTS + (NFC_TEXTS if tok.normalizer and "NFC" in str(tok.normalizer) else [])]
    for c in cases:
        c["decoded"] = tok.decode(c["ids"])
    with open(target, "w", encoding="ascii", newline="\n") as f:
        f.write("[\n" + ",\n".join("  " + json.dumps(c) for c in cases) + "\n]\n")
    print(f"tokenizers {tokenizers.__version__}: {len(cases)} cases in {target}")


if sys.argv[1:] == ["--train"]:
    train()
if len(sys.argv) == 3:
    write_cases(sys.argv[1], sys.argv[2])
else:
    for kind in ["byte-level", "llama3", "qwen", "block"]:
        write_cases(here / f"{kind}-tokenizer.json", here / f"{kind}-cases.json")
