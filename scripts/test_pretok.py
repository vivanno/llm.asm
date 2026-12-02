#!/usr/bin/env python3
"""Check --pretok against the reference tokenizer, and the default against plain BPE.

    make inference
    python3 scripts/test_pretok.py [build/asm-llm] [--model-dir DIR --model FILE.asmbin]

The reference is Hugging Face `tokenizers` (pip install tokenizers; the test
is skipped without it). Two tokenizers are built from one tokenizer.json:

  qwen   the Qwen pre-tokenizer (Split on its regular expression, then
         ByteLevel) in front of the BPE model: what AutoTokenizer does
  plain  the same BPE model on the whole text as one piece: what asm-llm
         does without --pretok

For every text the engine's PROMPT_TOKENS (--raw --print-tokens) must be the
plain ids without a flag and the qwen ids with --pretok.

Without options the model is fabricated: scripts/make_synth_hf.py writes a
tiny checkpoint with a byte-level BPE vocabulary and scripts/export_weights.py
exports it (numpy needed, no real weights). --model-dir / --model run the same
texts on a real export and the tokenizer.json it was made from; a
pre_tokenizer and normalizer in that file are used as they are for the qwen
reference. The texts are NFC and hold no special tokens: the reference would
normalize the one and take out the other first, the engine does neither.
"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build/asm-llm"
MODEL_DIR = None                # --model-dir: directory with tokenizer.json
MODEL = None                    # --model: its .asmbin export

QWEN_RE = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
           r"|\s*[\r\n]+|\s+(?!\S)|\s+")
BYTE_LEVEL = dict(type="ByteLevel", add_prefix_space=False, trim_offsets=False, use_regex=False)

# One or more texts per alternative of the expression: contractions, letter
# runs with a leading character, single digits, punctuation runs with line
# ends, line ends after spaces, trailing spaces, other scripts, bad classes.
TEXTS = [
    "hello world", "I'm sure it's fine, they'LL say we'Ve DONE it; don't, can'T, he'd, 're 'r 'l '",
    "def fib(n):\n    if n < 2:\n        return n  # café ☕\n", "\tif (x==1) {\n\t\treturn;\n\t}\n",
    "a  b   c    d     e", "x\n\n\ny \n \n z\r\n\r\nw", "   leading and trailing   ", " ", "  ", "\n", " \n ", "\t\t",
    "12345 3.14159 1,000,000 0x1F 2026-11-30", "a1b22c333 ٣٤٥ Ⅷ ½ x²",
    "!!! ??? ... --- ;;;\n\n### $$$ @@@", "(foo) [bar] {baz} <qux> \"q\" 'q' `q`", "a.b,c;d:e!f?g", "foo_bar baz-qux a/b\\c",
    "Привет, мир! 你好，世界。 "
    "こんにちは 안녕",
    "naïve résumé über straße İstanbul", "emoji \U0001F600\U0001F680 and ☃️ end",
    "tabs\tand nbsp em ideographic　space", "end with spaces  \nnext",
    "x = [i**2 for i in range(10) if i % 2 == 0]", "    return {'a': 1, \"b\": [1, 2, 3]}\n\n\n    # done",
    "https://example.com/a?b=c&d=1#frag", "'", "''", "'s", "it's", "  x", "a b c\u0085d",
    "The capital of France is Paris. Numbers: 0 1 2 3 10 42 100 2024.",
]


def references(tokenizer_json):
    """(qwen, plain) tokenizers from a tokenizer.json."""
    spec = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
    spec.setdefault("version", "1.0")
    for key in ("truncation", "padding", "normalizer", "post_processor"):
        spec.setdefault(key, None)
    spec.setdefault("decoder", BYTE_LEVEL)
    for token in spec.setdefault("added_tokens", []):
        for key in ("single_word", "lstrip", "rstrip", "normalized"):
            token.setdefault(key, False)
        token.setdefault("special", True)
    model = spec["model"]
    model["merges"] = [m.split(" ") if isinstance(m, str) else m for m in model["merges"]]
    for key, value in (("dropout", None), ("unk_token", None), ("continuing_subword_prefix", ""),
                       ("end_of_word_suffix", ""), ("fuse_unk", False), ("byte_fallback", False),
                       ("ignore_merges", False)):
        model.setdefault(key, value)
    split = dict(type="Split", pattern=dict(Regex=QWEN_RE), behavior="Isolated", invert=False)
    qwen = dict(spec)
    if not qwen.get("pre_tokenizer"):
        qwen["pre_tokenizer"] = dict(type="Sequence", pretokenizers=[split, BYTE_LEVEL])
    plain = dict(spec, normalizer=None, pre_tokenizer=BYTE_LEVEL)
    return tuple(Tokenizer.from_str(json.dumps(t)) for t in (qwen, plain))


@unittest.skipUnless(Tokenizer, "the Python package `tokenizers` is not installed")
class PretokTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model_dir, cls.model = MODEL_DIR, MODEL
        if model_dir is None:
            cls.directory = tempfile.TemporaryDirectory()
            cls.addClassCleanup(cls.directory.cleanup)
            model_dir = Path(cls.directory.name) / "hf"
            cls.model = Path(cls.directory.name) / "model.asmbin"
            for cmd in ([ROOT / "scripts/make_synth_hf.py", "--out", model_dir, "--shape", "tiny"],
                        [ROOT / "scripts/export_weights.py", "--model-dir", model_dir, "--out", cls.model]):
                subprocess.run([sys.executable, *cmd], check=True, capture_output=True)
        cls.qwen, cls.plain = references(Path(model_dir) / "tokenizer.json")

    def ids(self, text, *flags):
        result = subprocess.run(
            [BINARY, "-m", self.model, "--raw", "-p", text, "-n", "1", "-t", "1", "--print-tokens", *flags],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
        self.assertEqual(result.returncode, 0, result.stderr[-300:])
        line = [l for l in result.stderr.split(b"\n") if l.startswith(b"PROMPT_TOKENS:")]
        self.assertEqual(len(line), 1, result.stderr[-300:])
        return [int(x) for x in line[0][len(b"PROMPT_TOKENS:"):].split(b",")]

    def test_default_is_plain_bpe(self):
        for text in TEXTS:
            with self.subTest(text=text):
                self.assertEqual(self.ids(text), self.plain.encode(text, add_special_tokens=False).ids)

    def test_pretok_is_the_reference(self):
        differ = 0
        for text in TEXTS:
            with self.subTest(text=text):
                want = self.qwen.encode(text, add_special_tokens=False).ids
                self.assertEqual(self.ids(text, "--pretok"), want)
                differ += want != self.plain.encode(text, add_special_tokens=False).ids
        print(f"{differ} of {len(TEXTS)} texts get other ids with --pretok than without", file=sys.stderr)
        self.assertGreater(differ, 0, "no text tells the two tokenizations apart")


if __name__ == "__main__":
    args = sys.argv
    for option in ("--model-dir", "--model"):
        if option in args:
            at = args.index(option)
            value = Path(args[at + 1])
            del args[at:at + 2]
            if option == "--model":
                MODEL = value
            else:
                MODEL_DIR = value
    if (MODEL is None) != (MODEL_DIR is None):
        sys.exit("--model-dir and --model go together")
    if len(args) > 1 and not args[1].startswith("-"):
        BINARY = Path(args.pop(1))
    unittest.main()
