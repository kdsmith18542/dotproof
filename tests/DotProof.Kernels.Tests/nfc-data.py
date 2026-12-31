"""Writes src/DotProof.Model/NfcData.cs: the Unicode data behind NFC, as Hugging Face's tokenizers library has it.

    pip install tokenizers==0.22.1 && python nfc-data.py

--hash prints the hash that HuggingFaceTokenizerTests expects instead.

The library's data is older than Python's (Unicode 9), so what only newer versions define is left out: a character whose
decomposition or combining class the library doesn't act on. Unicode never changes what it has defined before.
"""
import hashlib
import pathlib
import sys
import unicodedata as U

from tokenizers import normalizers

NFC, NFD = normalizers.NFC().normalize_str, normalizers.NFD().normalize_str
POINTS = [c for c in range(sys.maxunicode + 1) if not 0xD800 <= c < 0xE000]

if sys.argv[1:] == ["--hash"]:
    print(hashlib.sha256("".join(NFC(chr(c)) + NFC(f"e{chr(c)}\u0334\u0301") for c in POINTS).encode()).hexdigest())
    sys.exit()


def lines(entries):
    """The entries as C# string literals of about 150 characters."""
    out, line = [], ""
    for e in entries:
        if len(line) + len(e) > 150:
            out.append(line)
            line = ""
        line += e + ";"
    return " +\n".join(f'        "{x}"' for x in out + [line])


pairs, classes = [], []
for c in POINTS:
    s = chr(c)
    step = U.decomposition(s)
    if step and "<" not in step and not 0xAC00 <= c < 0xD7A4 and NFD(s) != s:
        # "!" marks one that composing never makes again.
        pairs.append(f"{c:X}{'=' if NFC(s) == s else '!'}{' '.join(p.lstrip('0') for p in step.split())}")
    k = U.combining(s)
    if k and NFD(s) == s and NFD(f"a{s}\u0334") == f"a{s}\u0334" and NFD(f"a\u0345{s}") == f"a\u0345{s}" and s not in "\u0334\u0345" and k not in (1, 240):
        k = 0  # it doesn't move, so the library doesn't know its class
    if not k:
        continue
    if classes and classes[-1][1] == c - 1 and classes[-1][2] == k:
        classes[-1][1] = c
    else:
        classes.append([c, c, k])

target = pathlib.Path(__file__).parents[2] / "src" / "DotProof.Model" / "NfcData.cs"
target.write_text(f"""namespace DotProof.Model;

// Made by tests/DotProof.Kernels.Tests/nfc-data.py; don't edit it by hand.
internal static class NfcData
{{
    /// <summary>What each character decomposes to in one step: "C0=41 300", or with "!" if composing never makes it again. Hangul syllables are computed instead.</summary>
    public const string Decompositions =
{lines(pairs)};

    /// <summary>Combining classes other than 0, by range: "300-314:230".</summary>
    public const string Classes =
{lines([f"{a:X}-{b:X}:{k}" if a != b else f"{a:X}:{k}" for a, b, k in classes])};
}}
""", encoding="ascii", newline="\n")
print(f"Unicode {U.unidata_version}: {len(pairs)} decompositions and {len(classes)} ranges in {target}")
