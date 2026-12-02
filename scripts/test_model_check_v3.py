#!/usr/bin/env python3
"""
Load checks of the qwen35 kernel (model_check on .asmbin v3), on the bare-metal kernel under QEMU/KVM.
Makes damaged copies of a real v3 file (reflink copies where the filesystem supports them, else full
copies, one at a time, next to the model) and boots each: every copy must stop with its own error line
and power off, not fault or hang. Exit 0 = all cases passed.
usage: python3 scripts/test_model_check_v3.py [--model models/qwen35-2b-q8_0-v3.asmbin] [--no-build]
"""
import argparse
import os
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ELF = ROOT / "build/asm-llm-os-qwen35.elf"
DESC_STRIDE, DESC_OFFS = 136, 8

E = {
    "short": "error: model file is shorter than the 256-byte .asmbin v3 header",
    "trunc": "error: model file is shorter than its header says (truncated or incomplete copy)",
    "nohead": "error: model header has neither tied embeddings nor an lm_head",
    "flags": "error: model header has unknown bits in flags or flags2",
    "rot": "error: rot_dim must be 0 or a multiple of 16 up to head_dim",
    "tokid": "error: a chat token id or the argmax limit in the v3 header is outside the vocabulary",
    "lin": "error: DeltaNet layers need Hk == Hv in 1..32, Dk == Dv == 128 and conv kernel 4",
    "ltab": "error: layer descriptor table lies outside the file",
    "ltype": "error: unknown layer type in the descriptor table",
    "lrange": "error: a layer tensor in the descriptor table lies outside the file",
    "range": "error: a tensor in the model header lies outside the file",
}


def u32(b, off, v=None):
    if v is None:
        return struct.unpack_from("<I", b, off)[0]
    struct.pack_into("<I", b, off, v)


def u64(b, off, v):
    struct.pack_into("<Q", b, off, v)


def cases(hdr):
    """(name, expected error, truncate-to or None, patch(bytearray of the first 1 MiB))"""
    size = struct.unpack_from("<Q", hdr, 104)[0]
    table = struct.unpack_from("<Q", hdr, 128)[0]
    n_layers = u32(hdr, 16)
    mask = struct.unpack_from("<Q", hdr, 136)[0]
    lin = next(l for l in range(n_layers) if mask >> l & 1)
    full = next(l for l in range(n_layers) if not mask >> l & 1)
    desc = lambda l, slot: table + DESC_STRIDE * l + DESC_OFFS + 8 * slot
    return [
        ("truncated to 200 B", E["short"], 200, None),
        ("truncated by 4 KiB", E["trunc"], size - 4096, None),
        ("descriptor table past the end", E["ltab"], None, lambda b: u64(b, 128, size - 64)),
        ("descriptor table offset huge", E["ltab"], None, lambda b: u64(b, 128, 1 << 63)),
        ("full-attn o_proj past the end", E["lrange"], None, lambda b: u64(b, desc(full, 3), size - 1024)),
        ("DeltaNet W_a past the end", E["lrange"], None, lambda b: u64(b, desc(lin, 11), size - 64)),
        ("down_proj offset wraps", E["lrange"], None, lambda b: u64(b, desc(lin, 5), (1 << 64) - 64)),
        ("embedding past the end", E["range"], None, lambda b: u64(b, 72, size - 4096)),
        ("unknown flag bit", E["flags"], None, lambda b: u32(b, 60, u32(b, 60) | 0x100)),
        ("unknown flags2 bit", E["flags"], None, lambda b: u32(b, 168, u32(b, 168) | 8)),
        ("tied flag cleared", E["nohead"], None, lambda b: u32(b, 60, u32(b, 60) & ~1)),
        ("rot_dim > head_dim", E["rot"], None, lambda b: u32(b, 164, 272)),
        ("im_end id >= vocab", E["tokid"], None, lambda b: u32(b, 184, u32(b, 32))),
        ("unknown layer type", E["ltype"], None, lambda b: u32(b, table + DESC_STRIDE * full, 7)),
        ("DeltaNet Dk 64", E["lin"], None, lambda b: u32(b, 152, 64)),
    ]


def boot(model, ram, timeout):
    cmd = ["qemu-system-x86_64", "-enable-kvm", "-cpu", "host", "-m", ram, "-smp", "1", "-no-reboot",
           "-kernel", str(ELF), "-initrd", str(model), "-append", "shutdown=1", "-nographic"]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return None
    return r.stdout.decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen35-2b-q8_0-v3.asmbin")
    ap.add_argument("--ram", default="4G")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()
    model = (ROOT / args.model).resolve()
    if not args.no_build:
        subprocess.run(["make", "-C", str(ROOT), "os-qwen35"], check=True, stdout=subprocess.DEVNULL)
    with open(model, "rb") as f:
        hdr = f.read(1 << 20)  # header + descriptor table
    tmp = model.with_name(f".{model.name}.damaged{os.getpid()}")
    ok = True
    try:
        for name, want, trunc, patch in cases(hdr):
            subprocess.run(["cp", "--reflink=auto", str(model), str(tmp)], check=True)
            if trunc is not None:
                os.truncate(tmp, trunc)
            if patch:
                b = bytearray(hdr)
                patch(b)
                with open(tmp, "r+b") as f:
                    f.write(b)
            out = boot(tmp, args.ram, args.timeout)
            got = "timeout (hang)" if out is None else ("OK" if want in out else "FAIL")
            ok &= got == "OK"
            print(f"{name:32s} {got}" + ("" if got == "OK" or out is None else f"\n{out[-600:]}"))
            tmp.unlink()
    finally:
        tmp.unlink(missing_ok=True)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
