#!/usr/bin/env python3
"""Exercise the .asmbin load checks (model_check) through the asm-llm CLI.

    make inference
    python3 scripts/test_model_check.py [build/asm-llm]

Builds a small valid .asmbin (dim 32, 1 layer, zero weights, ~14 MB) in a
temporary directory, then damages one header or tokenizer field at a time:
every damaged file must be refused with exit 2 and its own error line, and
the undamaged v1 and v2 files, tied and untied (lm_head at header offset
112, after the final norm), must load and run.
"""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


BINARY = Path(__file__).resolve().parents[1] / "build/asm-llm"

VOCAB = 151669                  # smallest vocabulary with the Qwen3 special tokens
DIM = 32
HT_SLOTS = 1 << 19
U64 = (1 << 64) - 1

# .asmbin header fields: name -> (offset, struct format)
HDR = {
    "version": (4, "<I"), "dim": (8, "<I"), "n_layers": (16, "<I"), "vocab": (32, "<I"),
    "max_seq": (36, "<I"), "flags": (60, "<I"),
    "off_tokenizer": (64, "<Q"), "off_embed": (72, "<Q"), "off_layers": (80, "<Q"),
    "layer_stride": (88, "<Q"), "off_final_norm": (96, "<Q"), "file_size": (104, "<Q"),
    "off_lm_head": (112, "<Q"),
}
# tokenizer section header: table -> (offset of its u64 field, table bytes)
TOK = {
    "b2t": (0, 256 * 4), "offsets": (8, (VOCAB + 1) * 4), "bytes": (16, 256), "ht": (24, HT_SLOTS * 16),
}

MSG_SHORT = "error: model file is shorter than the 128-byte .asmbin header\n"
MSG_TRUNC = "error: model file is shorter than its header says (truncated or incomplete copy)\n"
MSG_TIEDHEAD = "error: model header sets both tied embeddings and an lm_head offset\n"
MSG_LMHEAD = "error: lm_head offset (header off_lm_head) is not 64-byte aligned or points into the header\n"
MSG_NOHEAD = "error: model header has neither tied embeddings nor an lm_head\n"
MSG_RANGE = "error: a tensor in the model header lies outside the file\n"
MSG_TOKHDR = "error: tokenizer section header lies outside the file\n"
MSG_TOK = "error: a tokenizer table lies outside the file\n"
MSG_TOKOFFS = "error: tokenizer token offsets descend or run past the token bytes\n"


def align64(n):
    return (n + 63) & ~63


def make_asmbin(version):
    """A valid file: every token 0..255 is one byte, no merges, zero weights."""
    shift = 4 if version == 2 else 3
    row = DIM + (DIM >> shift)
    tok = bytearray(64)
    pos = 64
    for name, data in (
            ("b2t", struct.pack("<256I", *range(256))),
            ("offsets", struct.pack(f"<{VOCAB + 1}I", *(min(i, 256) for i in range(VOCAB + 1)))),
            ("bytes", bytes(range(256))),
            ("ht", struct.pack("<QII", 0, 0, 0xFFFFFFFF) * HT_SLOTS)):
        struct.pack_into("<Q", tok, TOK[name][0], pos)
        tok += data
        tok += bytes(align64(len(tok)) - len(tok))
        pos = len(tok)

    layer = 4 * (2 * DIM + 2 * DIM)                     # 4 norm vectors
    for _ in range(7):                                  # 7 [32, 32] matrices
        layer = align64(layer) + DIM * row
    layer = align64(layer)

    off_tok = 128
    off_embed = align64(off_tok + len(tok))
    off_layers = align64(off_embed + VOCAB * row)
    off_norm = off_layers + layer
    size = align64(off_norm + DIM * 4)
    flags = 1 | 2 | (4 if version == 2 else 0)          # tied, QK-norm, fp16 scales
    header = struct.pack(
        "<4sIIIIIIIIIffIIIIQQQQQQ16s", b"ASML", version, DIM, DIM, 1, 1, 1, DIM, VOCAB, 64,
        1e-6, 1e6, 151645, 151643, HT_SLOTS - 1, flags,
        off_tok, off_embed, off_layers, layer, off_norm, size, bytes(16))
    data = bytearray(size)
    data[:128] = header
    data[off_tok:off_tok + len(tok)] = tok
    return data


def make_untied(version):
    """The same file with an untied lm_head [vocab, dim] appended at the end
    (as the exporter writes it): tied flag clear, off_lm_head set."""
    data = make_asmbin(version)
    shift = 4 if version == 2 else 3
    off_lm_head = len(data)
    size = align64(off_lm_head + VOCAB * (DIM + (DIM >> shift)))
    data += bytes(size - off_lm_head)
    flags = get(data, *HDR["flags"]) & ~1
    for name, value in (("flags", flags), ("off_lm_head", off_lm_head), ("file_size", size)):
        struct.pack_into(HDR[name][1], data, HDR[name][0], value)
    return data


def get(data, at, fmt):
    return struct.unpack_from(fmt, data, at)[0]


class ModelCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.path = Path(cls.directory.name) / "model.asmbin"
        cls.base = {version: bytes(make_asmbin(version)) for version in (1, 2)}
        cls.untied = {version: bytes(make_untied(version)) for version in (1, 2)}
        cls.size = len(cls.base[2])
        cls.off_tok = get(cls.base[2], *HDR["off_tokenizer"])
        cls.tok_room = cls.size - cls.off_tok

    def run_model(self, data):
        self.path.write_bytes(data)
        return subprocess.run(
            [BINARY, "-m", self.path, "--tokens", "1,2", "-n", "2", "-t", "1"],
            capture_output=True, timeout=30,
        )

    def refused(self, message, edit=None, version=2, truncate=None, base=None):
        data = bytearray((base or self.base)[version])
        if edit:
            edit(data)
        result = self.run_model(data[:truncate])
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stderr.decode(), message)
        self.assertEqual(result.stdout, b"")

    def header(self, name, value):
        return lambda data: struct.pack_into(HDR[name][1], data, HDR[name][0], value)

    def tok_table(self, name, value):
        return lambda data: struct.pack_into("<Q", data, self.off_tok + TOK[name][0], value)

    def tok_offset(self, index, value):
        def edit(data):
            table = self.off_tok + get(data, self.off_tok + TOK["offsets"][0], "<Q")
            struct.pack_into("<I", data, table + index * 4, value)
        return edit

    def test_valid_files_load(self):
        for version in (1, 2):
            with self.subTest(version=version):
                result = self.run_model(self.base[version])
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_file_shorter_than_header(self):
        for size in (1, 64, 127):
            with self.subTest(size=size):
                self.refused(MSG_SHORT, truncate=size)
        self.refused(MSG_TRUNC, truncate=128)
        self.refused(MSG_TRUNC, truncate=256)
        self.refused(MSG_TRUNC, truncate=self.size - 1)

    def test_untied_files_load(self):
        for version in (1, 2):
            with self.subTest(version=version):
                result = self.run_model(self.untied[version])
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_lm_head(self):
        # off_lm_head 0 with the tied flag is the accepted case (test_valid_files_load);
        # a tied file must not also name an lm_head
        for version in (1, 2):
            with self.subTest(version=version):
                self.refused(MSG_TIEDHEAD, self.header("off_lm_head", self.size - 4096), version)
        self.refused(MSG_TIEDHEAD, self.header("off_lm_head", U64))
        # untied flag without an lm_head offset
        self.refused(MSG_NOHEAD, self.header("flags", 2 | 4))
        self.refused(MSG_NOHEAD, self.header("off_lm_head", 0), base=self.untied)

    def test_untied_lm_head_offset(self):
        for version in (1, 2):
            base = self.untied[version]
            size = len(base)
            off = get(base, *HDR["off_lm_head"])
            # misaligned, or inside the 128-byte header
            for value in (off + 8, off - 1, 1, 63, 64, U64):
                with self.subTest(version=version, off_lm_head=value):
                    self.refused(MSG_LMHEAD, self.header("off_lm_head", value), version, base=self.untied)
            # aligned, but [off, off + vocab * row) runs past the end of the file
            for value in (off + 64, align64(size - 1), size, size + 64, 1 << 62, 1 << 63, U64 - 63):
                with self.subTest(version=version, off_lm_head=value):
                    self.refused(MSG_RANGE, self.header("off_lm_head", value), version, base=self.untied)
            # lm_head missing from the file: cut short (the header still says
            # the full size), or cut short with file_size matching the cut
            with self.subTest(version=version, cut="truncated"):
                self.refused(MSG_TRUNC, version=version, truncate=off, base=self.untied)
            with self.subTest(version=version, cut="file_size"):
                self.refused(MSG_RANGE, self.header("file_size", off), version, truncate=off, base=self.untied)

    def test_sections_outside_file(self):
        for name, length in (("off_embed", VOCAB * 34), ("off_layers", 0), ("off_final_norm", DIM * 4)):
            for value in sorted({self.size - length + 1, self.size + 1, 1 << 63, U64 - 63, U64}):
                with self.subTest(field=name, value=value):
                    self.refused(MSG_RANGE, self.header(name, value))
        room = self.size - get(self.base[2], *HDR["off_layers"])
        for value in (room + 1, 1 << 63, U64 - 63, U64):
            with self.subTest(layer_stride=value):
                self.refused(MSG_RANGE, self.header("layer_stride", value))

        def layers(data):                       # 255 * stride wraps to a small number
            self.header("n_layers", 255)(data)
            self.header("layer_stride", align64(U64 // 255))(data)
        self.refused(MSG_RANGE, layers)

    def test_tokenizer_header_outside_file(self):
        for value in (self.size - 63, self.size, self.size + 1, 1 << 63, U64 - 63, U64):
            with self.subTest(off_tokenizer=value):
                self.refused(MSG_TOKHDR, self.header("off_tokenizer", value))
        # the last 64 bytes of the file hold a tokenizer header of zeros: its
        # tables do not fit behind it
        self.refused(MSG_TOK, self.header("off_tokenizer", self.size - 64))

    def test_tokenizer_tables_outside_file(self):
        for name, (_, length) in TOK.items():
            if name == "bytes":
                continue
            for value in (self.tok_room - length + 1, self.tok_room + 1, 1 << 63, U64 - length + 1,
                          U64 - self.off_tok + 1, U64):
                with self.subTest(table=name, value=value):
                    self.refused(MSG_TOK, self.tok_table(name, value))
        for value in (self.tok_room + 1, 1 << 63, U64 - self.off_tok + 1, U64):
            with self.subTest(table="bytes", value=value):
                self.refused(MSG_TOK, self.tok_table("bytes", value))
        # tok_bytes starts inside the file but its 256 bytes end past it
        for value in (self.tok_room - 255, self.tok_room):
            with self.subTest(table="bytes", value=value):
                self.refused(MSG_TOKOFFS, self.tok_table("bytes", value))

    def test_token_offsets(self):
        for index, value in ((0, 2), (1, 3), (100, 98), (100, 0xFFFFFFFF), (255, 0x80000000),
                             (VOCAB - 1, 257), (VOCAB, 255), (VOCAB, 0)):
            with self.subTest(index=index, value=value):
                self.refused(MSG_TOKOFFS, self.tok_offset(index, value))
        # ascending, but the last offset says tok_bytes is longer than the file
        for value in (self.tok_room, 0xFFFFFFFF):
            with self.subTest(last=value):
                self.refused(MSG_TOKOFFS, self.tok_offset(VOCAB, value))

    def test_tables_at_the_end_of_the_file(self):
        """A table that ends exactly at the end of the file is accepted."""
        data = bytearray(self.base[2])
        at = self.size - 256
        data[at:] = bytes(range(256))
        self.tok_table("bytes", at - self.off_tok)(data)
        result = self.run_model(data)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        BINARY = Path(sys.argv.pop(1))
    unittest.main()
