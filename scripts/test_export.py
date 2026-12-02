#!/usr/bin/env python3
"""
test_export.py -- scripts/export_weights.py on fabricated checkpoints
(scripts/make_synth_hf.py), no real weights needed:

  1. single model.safetensors, v2 and v1; with --old (a copy of the exporter
     before sharded-checkpoint support) the output must be byte-identical to
     that version's
  2. the same tensors in 3 shards with model.safetensors.index.json, in 2
     shards without the index, with a tied lm_head.weight in the last shard,
     and with list-style tokenizer merges: identical to (1)
  3. untied lm_head (tie_word_embeddings false, as in Qwen3-8B): exported
     after the final norm with its offset at header byte 112 (0 for tied
     models, byte 120 still reserved); an untied config without
     lm_head.weight is refused, exit 2
  4. a second shape (dim 160, hidden 608: K not a multiple of 128) single vs
     sharded
  5. a failed export (checkpoint without model.norm.weight, found only after
     every layer is written) leaves an existing output file's bytes as they
     were and no temporary file; a successful one replaces it
  6. refused with exit 2: num_attention_heads 0; an index that names a shard
     outside the checkpoint directory (../, a subdirectory, an absolute
     path); a tensor whose data offsets are reversed, negative or past the
     end of its shard; a shard cut short
  7. optionally (--engine build/asm-llm): the engine loads the exported files
     and prints the same bytes at 1 and 3 threads; on the untied file its
     output differs from the same file relabelled as tied (so lm_head is the
     matrix used for logits), and headers with a zero, misaligned,
     in-header or out-of-bounds lm_head offset, or with both the tied flag
     and an lm_head offset, are refused with exit 2 and their error line

Usage: test_export.py --work DIR [--old OLD_EXPORTER.py] [--engine build/asm-llm]
"""

import argparse
import filecmp
import json
import os
import shutil
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXPORT = os.path.join(HERE, "export_weights.py")
MAKE = os.path.join(HERE, "make_synth_hf.py")

fails = []


def run(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)


def make(d, *args):
    if os.path.exists(d):
        shutil.rmtree(d)
    r = run([sys.executable, MAKE, "--out", d, *args])
    if r.returncode:
        sys.exit(f"make_synth_hf failed: {r.stderr.decode()}")


def export(exporter, d, out, scale="fp16"):
    r = run([sys.executable, exporter, "--model-dir", d, "--out", out, "--scale-dtype", scale])
    return r


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{(': ' + detail) if detail and not ok else ''}")
    if not ok:
        fails.append(name)


def same(a, b):
    return os.path.exists(a) and os.path.exists(b) and filecmp.cmp(a, b, shallow=False)


def edit_json(path, fn):
    with open(path) as f:
        j = json.load(f)
    fn(j)
    with open(path, "w") as f:
        json.dump(j, f)


def edit_st_header(path, fn):
    """Rewrite a safetensors header (data offsets are relative to its end)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr, data = json.loads(f.read(n)), f.read()
    fn(hdr)
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb + data)


def refused(name, d, out, expect):
    """Export of d must fail with exit 2 and `expect` in the message, and
    leave neither an output file nor a temporary file."""
    out_dir = os.path.dirname(out)
    before = sorted(os.listdir(out_dir))
    r = export(EXPORT, d, out)
    msg = r.stderr.decode()
    check(f"{name}: refused (exit 2, message, no output)",
          r.returncode == 2 and expect in msg and "Traceback" not in msg
          and sorted(os.listdir(out_dir)) == before, f"rc={r.returncode} {msg[-300:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--old", help="exporter before sharded support (git show <rev>:scripts/export_weights.py)")
    ap.add_argument("--engine", help="asm-llm binary to load the exported files with")
    a = ap.parse_args()
    w = a.work
    os.makedirs(w, exist_ok=True)

    single = os.path.join(w, "tiny-single")
    make(single, "--shape", "tiny")
    outs = {}
    for scale in ("fp16", "fp32"):
        old = os.path.join(w, f"old-{scale}.asmbin")
        new = os.path.join(w, f"new-{scale}.asmbin")
        r2 = export(EXPORT, single, new, scale)
        check(f"single-file {scale}: export succeeds", r2.returncode == 0, r2.stderr.decode()[-400:])
        if a.old:
            r1 = export(a.old, single, old, scale)
            check(f"single-file {scale}: byte-identical to the previous exporter", r1.returncode == 0 and same(old, new),
                  r1.stderr.decode()[-400:])
        outs[scale] = new

    variants = [
        ("3 shards + index", ["--shards", "3"]),
        ("2 shards, no index", ["--shards", "2", "--no-index"]),
        ("4 shards + tied lm_head.weight", ["--shards", "4", "--lm-head"]),
        ("1 file + tied lm_head.weight", ["--lm-head"]),
        ("list-style merges, 3 shards", ["--shards", "3", "--merges", "list"]),
    ]
    for label, args in variants:
        d = os.path.join(w, "tiny-v")
        make(d, "--shape", "tiny", *args)
        for scale in ("fp16", "fp32"):
            o = os.path.join(w, f"v-{scale}.asmbin")
            r = export(EXPORT, d, o, scale)
            check(f"{label} {scale}: identical to single-file", r.returncode == 0 and same(o, outs[scale]),
                  r.stderr.decode()[-400:])
            if a.old and "lm_head" in label and scale == "fp16" and "1 file" in label:
                o2 = os.path.join(w, "v-old.asmbin")
                r = export(a.old, d, o2, scale)
                check(f"{label}: previous exporter gives the same bytes", r.returncode == 0 and same(o2, o))

    for scale in ("fp16", "fp32"):
        with open(outs[scale], "rb") as f:
            hdr = f.read(128)
        check(f"tied {scale}: header 112..127 zero (no lm_head offset)", hdr[112:128] == b"\x00" * 16)

    d = os.path.join(w, "tiny-untied")
    make(d, "--shape", "tiny", "--untied", "--shards", "2")
    untied = os.path.join(w, "untied.asmbin")
    r = export(EXPORT, d, untied)
    check("untied lm_head: export succeeds", r.returncode == 0, r.stderr.decode()[-400:])
    if r.returncode == 0:
        with open(untied, "rb") as f:
            buf = f.read()
        dim, vocab = struct.unpack_from("<I", buf, 8)[0], struct.unpack_from("<I", buf, 32)[0]
        flags = struct.unpack_from("<I", buf, 60)[0]
        off_emb = struct.unpack_from("<Q", buf, 72)[0]
        file_size, off_lm, reserved = struct.unpack_from("<QQQ", buf, 104)
        n = vocab * (dim + dim // 16)  # fp16 scales
        check("untied: tied flag clear, offset 112 nonzero, 64-aligned, in bounds; 120 reserved",
              not flags & 1 and off_lm > 0 and off_lm % 64 == 0 and off_lm + n <= file_size == len(buf)
              and reserved == 0, f"flags={flags} off_lm={off_lm} size={file_size}/{len(buf)}")
        check("untied: lm_head bytes differ from embed_tokens", buf[off_lm:off_lm + n] != buf[off_emb:off_emb + n])

    d = os.path.join(w, "tiny-untied-nolm")
    make(d, "--shape", "tiny")
    cfg_path = os.path.join(d, "config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    cfg["tie_word_embeddings"] = False
    with open(cfg_path, "w") as f:
        json.dump(cfg, f)
    o = os.path.join(w, "untied-nolm.asmbin")
    if os.path.exists(o):
        os.remove(o)
    r = export(EXPORT, d, o)
    msg = r.stderr.decode()
    check("untied config without lm_head.weight refused (exit 2, message, no output)",
          r.returncode == 2 and "no lm_head.weight" in msg and not os.path.exists(o), msg[-300:])

    # A late failure must not touch an existing output file.
    d = os.path.join(w, "tiny-bad")
    out_dir = os.path.join(w, "atomic")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    o = os.path.join(out_dir, "model.asmbin")
    kept = b"existing output file\n" * 1000
    with open(o, "wb") as f:
        f.write(kept)
    make(d, "--shape", "tiny")
    edit_st_header(os.path.join(d, "model.safetensors"), lambda h: h.pop("model.norm.weight"))
    r = export(EXPORT, d, o)
    msg = r.stderr.decode()
    with open(o, "rb") as f:
        untouched = f.read() == kept
    check("missing model.norm.weight: exit 2, existing output untouched, no temporary file",
          r.returncode == 2 and "model.norm.weight not found" in msg and untouched
          and os.listdir(out_dir) == ["model.asmbin"], f"rc={r.returncode} {msg[-300:]} {os.listdir(out_dir)}")
    r = export(EXPORT, single, o)
    check("successful export replaces an existing output, no temporary file",
          r.returncode == 0 and same(o, outs["fp16"]) and os.listdir(out_dir) == ["model.asmbin"]
          and os.stat(o).st_mode == os.stat(outs["fp16"]).st_mode, r.stderr.decode()[-300:])
    o = os.path.join(out_dir, "refused.asmbin")

    for label, head_dim in (("num_attention_heads 0", 32), ("num_attention_heads 0, no head_dim", None)):
        make(d, "--shape", "tiny")

        def no_heads(c):
            c["num_attention_heads"] = 0
            c["head_dim"] = head_dim
            if head_dim is None:
                del c["head_dim"]
        edit_json(os.path.join(d, "config.json"), no_heads)
        refused(label, d, o, "num_attention_heads is 0")

    # Index entries must be file names inside the checkpoint directory. Every
    # path below exists, so only the name check can refuse it.
    outside = os.path.join(w, "tiny-outside")
    for label, where in (("../", lambda n: os.path.join("..", "tiny-outside", n)),
                         ("subdirectory", lambda n: os.path.join("sub", n)),
                         ("absolute path", lambda n: os.path.join(os.path.abspath(outside), n))):
        make(d, "--shape", "tiny", "--shards", "2")
        if os.path.exists(outside):
            shutil.rmtree(outside)
        os.makedirs(outside)
        os.makedirs(os.path.join(d, "sub"))
        shard = "model-00002-of-00002.safetensors"
        shutil.copy(os.path.join(d, shard), outside)
        shutil.copy(os.path.join(d, shard), os.path.join(d, "sub"))

        def move(j):
            for k, v in j["weight_map"].items():
                if v == shard:
                    j["weight_map"][k] = where(shard)
        edit_json(os.path.join(d, "model.safetensors.index.json"), move)
        refused(f"index names a shard by {label}", d, o, "not a plain file name")
    shutil.rmtree(outside)

    # Tensor extents: both ends must lie inside the shard's data section.
    norm = "model.norm.weight"
    for label, fn, expect in (
            ("tensor start after its end", lambda h: h[norm].update(data_offsets=h[norm]["data_offsets"][::-1]),
             "after its end"),
            ("tensor start negative", lambda h: h[norm].update(data_offsets=[-2 * 96, 0]), "non-negative"),
            ("tensor end past the shard", lambda h: h[norm].update(
                data_offsets=[h[norm]["data_offsets"][0] + 2, h[norm]["data_offsets"][1] + 2]), "past the end"),
            ("tensor start and end past the shard", lambda h: h[norm].update(
                data_offsets=[1 << 62, (1 << 62) + 2 * 96]), "past the end"),
            ("tensor offsets not integers", lambda h: h[norm].update(data_offsets=[0.0, "192"]), "non-negative")):
        make(d, "--shape", "tiny")
        edit_st_header(os.path.join(d, "model.safetensors"), fn)
        refused(label, d, o, expect)
    make(d, "--shape", "tiny", "--shards", "2")
    shard = os.path.join(d, "model-00002-of-00002.safetensors")
    os.truncate(shard, os.path.getsize(shard) - 1)
    refused("shard cut short by one byte", d, o, "past the end")
    os.truncate(shard, 4)
    refused("shard cut inside its header", d, o, "header runs past the end")

    s4a, s4b = os.path.join(w, "s4-single"), os.path.join(w, "s4-sharded")
    make(s4a, "--shape", "s4")
    make(s4b, "--shape", "s4", "--shards", "3")
    oa, ob = os.path.join(w, "s4a.asmbin"), os.path.join(w, "s4b.asmbin")
    ra, rb = export(EXPORT, s4a, oa), export(EXPORT, s4b, ob)
    check("shape s4 (K = 160, 608): single == sharded", ra.returncode == 0 and rb.returncode == 0 and same(oa, ob),
          (ra.stderr + rb.stderr).decode()[-400:])
    if a.old:
        ro = export(a.old, s4a, os.path.join(w, "s4-old.asmbin"))
        check("shape s4: single == previous exporter", ro.returncode == 0 and same(oa, os.path.join(w, "s4-old.asmbin")))

    if a.engine:
        for model in (outs["fp16"], outs["fp32"], oa, untied):
            args = ["-m", model, "-p", "Hello there", "-n", "12", "--print-tokens"]
            r1, r3 = run([a.engine] + args + ["-t", "1"]), run([a.engine] + args + ["-t", "3"])
            ok = r1.returncode == 0 and r3.returncode == 0 and r1.stdout and r1.stdout == r3.stdout
            check(f"engine on {os.path.basename(model)}: loads, same stdout at 1 and 3 threads", ok,
                  f"rc={r1.returncode}/{r3.returncode} {r1.stderr.decode()[-200:]}")

        # Untied: logits must come from lm_head, not embed_tokens. Relabel the
        # same file as tied (flag set, offset 0): the generated tokens change.
        with open(untied, "rb") as f:
            buf = bytearray(f.read())
        file_size, off_lm = struct.unpack_from("<QQ", buf, 104)
        dim, vocab = struct.unpack_from("<I", buf, 8)[0], struct.unpack_from("<I", buf, 32)[0]
        args = ["-p", "Hello there", "-n", "12", "--print-tokens", "-t", "1"]
        flags = struct.unpack_from("<I", buf, 60)[0]
        variants = {
            "as-tied": (flags | 1, 0),
            "off0": (None, 0),
            "misaligned": (None, off_lm + 8),
            "inside the header": (None, 64),
            "out-of-bounds": (None, (file_size - vocab * (dim + dim // 16) + 64 + 63) & ~63),
            "overflow": (None, 1 << 62),
            "tied flag and": (flags | 1, off_lm),
        }
        expect = {
            "off0": b"error: model header has neither tied embeddings nor an lm_head\n",
            "misaligned": b"error: lm_head offset (header off_lm_head) is not 64-byte aligned or points into the header\n",
            "inside the header": b"error: lm_head offset (header off_lm_head) is not 64-byte aligned or points into the header\n",
            "out-of-bounds": b"error: a tensor in the model header lies outside the file\n",
            "overflow": b"error: a tensor in the model header lies outside the file\n",
            "tied flag and": b"error: model header sets both tied embeddings and an lm_head offset\n",
        }
        results = {}
        for label, (flags, off) in variants.items():
            bad = bytearray(buf)
            if flags is not None:
                struct.pack_into("<I", bad, 60, flags)
            struct.pack_into("<Q", bad, 112, off)
            p = os.path.join(w, f"untied-{label}.asmbin")
            with open(p, "wb") as f:
                f.write(bad)
            results[label] = run([a.engine, "-m", p] + args)
        ru = run([a.engine, "-m", untied] + args)
        rt = results.pop("as-tied")
        # Compare token IDs (stderr): the fabricated tokenizer decodes most ids to empty text
        gen = lambda r: [l for l in r.stderr.splitlines() if l.startswith(b"GEN_TOKENS:")]
        check("engine on untied: generated tokens differ from the same weights read as tied (lm_head used)",
              ru.returncode == 0 and rt.returncode == 0 and gen(ru) and gen(rt) and gen(ru) != gen(rt),
              f"{gen(ru)} vs {gen(rt)}")
        for label, rb in results.items():
            check(f"engine refuses untied header with {label} lm_head offset (exit 2, error line)",
                  rb.returncode == 2 and rb.stderr == expect[label],
                  f"rc={rb.returncode} {rb.stderr[-200:]}")

    print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
