#!/usr/bin/env python3
"""Thread-scaling benchmark for asm-llm versus llama.cpp.

Measures both phases on the same CPU set:
  - prefill: fixed 512-token prompt (default)
  - decode: fixed number of generated tokens (default 64)

For each thread count, the ASM binary and llama-bench are run repeatedly and
the report uses the median.  A baseline ASM binary can be supplied to measure
the progress of the assembly engine independently of llama.cpp.

Examples:
  python3 scripts/bench_prefill.py --threads 1-12 --reps 3
  python3 scripts/bench_prefill.py --asm build-pa/asm-llm \
      --baseline-asm build-clean/asm-llm --threads 5,6,7 --reps 5
  python3 scripts/bench_prefill.py --threads 1-12 --decode-tokens 0
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ASM = ROOT / "build" / "asm-llm"
DEFAULT_MODEL = ROOT / "models" / "qwen3-0.6b-q8_0.asmbin"
DEFAULT_LLAMA = ROOT / ".tools" / "llama.cpp" / "build" / "bin" / "llama-bench"
DEFAULT_GGUF = ROOT / "models" / "llama.cpp" / "Qwen3-0.6B-Q8_0.gguf"
DEFAULT_TOKENS = "3838"
DEFAULT_THREADS = "1-12"


def parse_threads(value: str) -> list[int]:
    out: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    if not out or min(out) < 1:
        raise argparse.ArgumentTypeError("thread counts must be positive")
    return sorted(set(out))


def run(cmd: list[str], timeout: float) -> str:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=ROOT,
    )
    text = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{text[-4000:]}")
    return text


def parse_asm(text: str, n_prompt: int, want_decode: bool) -> dict[str, float | int]:
    """Parse an asm-llm run (timings are printed by the program itself)."""
    pp = re.search(
        rf"prefill:\s+{n_prompt}\s+tok\s+in\s+[0-9.]+\s+ms\s+\(([0-9.]+)\s+tok/s\)",
        text,
    )
    if not pp:
        raise RuntimeError(f"could not parse asm-llm prefill output:\n{text[-4000:]}")
    out: dict[str, float | int] = {"prefill": float(pp.group(1))}
    if want_decode:
        tg = re.search(
            r"decode\s*:\s+(\d+)\s+tok\s+in\s+[0-9.]+\s+ms\s+\(([0-9.]+)\s+tok/s",
            text,
        )
        if not tg:
            raise RuntimeError(f"could not parse asm-llm decode output:\n{text[-4000:]}")
        out["decode"] = float(tg.group(2))
        out["decode_tokens"] = int(tg.group(1))
    return out


def parse_llama(text: str, n_prompt: int, n_gen: int) -> dict[str, float]:
    """Parse the Markdown output of llama-bench for pp<n> and tg<n>."""
    def metric(name: str) -> float:
        m = re.search(rf"\|\s*{re.escape(name)}\s*\|\s*([0-9.]+)\s*±", text)
        if not m:
            raise RuntimeError(f"could not parse llama-bench {name} output:\n{text[-4000:]}")
        return float(m.group(1))

    out = {"prefill": metric(f"pp{n_prompt}")}
    if n_gen > 0:
        out["decode"] = metric(f"tg{n_gen}")
        out["decode_tokens"] = n_gen
    return out


def cpu_prefix(cpu_list: str) -> list[str]:
    if sys.platform.startswith("linux") and shutil.which("taskset"):
        return ["taskset", "-c", cpu_list]
    return []


def med(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def fmt_pct(asm: float | None, ref: float | None) -> str:
    if asm is None or ref in (None, 0):
        return "-"
    return f"{(asm / ref - 1.0) * 100.0:+.1f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--asm", type=Path, default=DEFAULT_ASM, help="asm-llm binary to benchmark")
    ap.add_argument("--baseline-asm", type=Path, default=None, help="optional previous asm-llm binary")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--llama-bench", type=Path, default=DEFAULT_LLAMA)
    ap.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    ap.add_argument("--tokens", default=DEFAULT_TOKENS, help="token ID repeated to build the ASM prompt")
    ap.add_argument("--n-prompt", type=int, default=512)
    ap.add_argument("--decode-tokens", type=int, default=64, help="generated tokens; 0 = prefill only")
    ap.add_argument("--batch", type=int, default=52, help="ASM prefill batch size")
    ap.add_argument("--threads", type=parse_threads, default=parse_threads(DEFAULT_THREADS))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--sleep", type=float, default=0.5, help="delay between processes (seconds)")
    ap.add_argument("--cpu-list", default="0-11", help="taskset CPU list used for both engines")
    ap.add_argument("--no-llama", action="store_true")
    ap.add_argument("--json", type=Path, default=ROOT / "build" / "bench_prefill.json")
    args = ap.parse_args()

    if args.n_prompt < 1:
        ap.error("--n-prompt must be positive")
    if args.decode_tokens < 0:
        ap.error("--decode-tokens must be >= 0")
    if args.reps < 1:
        ap.error("--reps must be positive")
    if not args.asm.is_file():
        ap.error(f"asm binary not found: {args.asm}")
    if not args.model.is_file():
        ap.error(f"model not found: {args.model}")
    if args.baseline_asm is not None and not args.baseline_asm.is_file():
        ap.error(f"baseline asm binary not found: {args.baseline_asm}")

    use_llama = not args.no_llama
    if use_llama and (not args.llama_bench.is_file() or not args.gguf.is_file()):
        print("warning: llama.cpp benchmark/model not found; only asm-llm will run", file=sys.stderr)
        use_llama = False

    prompt = ",".join([args.tokens] * args.n_prompt)
    prefix = cpu_prefix(args.cpu_list)
    ctx = max(1024, args.n_prompt + max(args.decode_tokens, 1) + 64)
    want_decode = args.decode_tokens > 0

    def asm_cmd(binary: Path, t: int) -> list[str]:
        return prefix + [
            str(binary), "-m", str(args.model), "--tokens", prompt,
            "-n", str(max(args.decode_tokens, 1)), "-t", str(t),
            "-c", str(ctx), "-b", str(args.batch),
        ]

    def llama_cmd(t: int) -> list[str]:
        return prefix + [
            str(args.llama_bench), "-m", str(args.gguf),
            "-p", str(args.n_prompt), "-n", str(args.decode_tokens),
            "-t", str(t), "-r", "1",
        ]

    engines = ["asm", "baseline", "llama"] if use_llama and args.baseline_asm else (
        ["asm", "llama"] if use_llama else (["asm", "baseline"] if args.baseline_asm else ["asm"])
    )
    results: dict[str, dict[str, dict[str, list[float]]]] = {
        str(t): {name: {"prefill": [], "decode": [], "decode_tokens": []} for name in engines}
        for t in args.threads
    }
    run_count = len(args.threads) * len(engines) * (args.warmup + args.reps)

    print("workload: "
          f"{args.n_prompt} prefill tokens, {args.decode_tokens} decode tokens, "
          f"ASM batch={args.batch}, reps={args.reps}, warmup={args.warmup}")
    print(f"threads: {args.threads}; cpu={args.cpu_list}; engines={engines}")
    print(f"running about {run_count} benchmark processes...\n")

    for t in args.threads:
        commands = {"asm": asm_cmd(args.asm, t)}
        if args.baseline_asm:
            commands["baseline"] = asm_cmd(args.baseline_asm, t)
        if use_llama:
            commands["llama"] = llama_cmd(t)

        # Warm both engines with the same sequence.
        for _ in range(args.warmup):
            for name in engines:
                run(commands[name], timeout=300)
                time.sleep(args.sleep)

        # Rotate order between repetitions to spread thermal/frequency bias.
        for rep in range(args.reps):
            order = engines[rep % len(engines):] + engines[:rep % len(engines)]
            for name in order:
                text = run(commands[name], timeout=300)
                if name == "llama":
                    vals = parse_llama(text, args.n_prompt, args.decode_tokens)
                else:
                    vals = parse_asm(text, args.n_prompt, want_decode)
                results[str(t)][name]["prefill"].append(float(vals["prefill"]))
                if want_decode:
                    results[str(t)][name]["decode"].append(float(vals["decode"]))
                    results[str(t)][name]["decode_tokens"].append(int(vals["decode_tokens"]))
                time.sleep(args.sleep)

        summary = {}
        for name in engines:
            summary[name] = {
                "prefill": med(results[str(t)][name]["prefill"]),
                "decode": med(results[str(t)][name]["decode"]) if want_decode else None,
            }
            print(f"{t:2d}T {name:8s} "
                  f"pp={fmt(summary[name]['prefill']):>8s} tok/s  "
                  f"tg={fmt(summary[name]['decode']):>8s} tok/s")
        print()

    # Compact comparison tables.
    print("=== ASM vs llama.cpp (medians) ===")
    print(f"{'threads':>7} | {'ASM pp':>9} | {'llama pp':>9} | {'gain pp':>8} | "
          f"{'ASM tg':>8} | {'llama tg':>9} | {'gain tg':>8}")
    print("-" * 82)
    for t in args.threads:
        r = results[str(t)]
        a_pp = med(r["asm"]["prefill"])
        l_pp = med(r["llama"]["prefill"]) if use_llama else None
        a_tg = med(r["asm"]["decode"]) if want_decode else None
        l_tg = med(r["llama"]["decode"]) if use_llama and want_decode else None
        print(f"{t:7d} | {fmt(a_pp):>9s} | {fmt(l_pp):>9s} | {fmt_pct(a_pp, l_pp):>8s} | "
              f"{fmt(a_tg):>8s} | {fmt(l_tg):>9s} | {fmt_pct(a_tg, l_tg):>8s}")
    print("\n(gain = ASM relative to llama.cpp; positive = ASM faster)")

    if args.baseline_asm:
        print("\n=== ASM current vs ASM baseline (medians) ===")
        print(f"{'threads':>7} | {'base pp':>9} | {'ASM pp':>9} | {'gain pp':>8} | "
              f"{'base tg':>8} | {'ASM tg':>8} | {'gain tg':>8}")
        print("-" * 82)
        for t in args.threads:
            r = results[str(t)]
            b_pp = med(r["baseline"]["prefill"])
            a_pp = med(r["asm"]["prefill"])
            b_tg = med(r["baseline"]["decode"]) if want_decode else None
            a_tg = med(r["asm"]["decode"]) if want_decode else None
            print(f"{t:7d} | {fmt(b_pp):>9s} | {fmt(a_pp):>9s} | {fmt_pct(a_pp, b_pp):>8s} | "
                  f"{fmt(b_tg):>8s} | {fmt(a_tg):>8s} | {fmt_pct(a_tg, b_tg):>8s}")

    # Convenience summary in JSON as well as raw repetitions.
    summary = {}
    for t in args.threads:
        summary[str(t)] = {
            name: {
                "prefill_median": med(results[str(t)][name]["prefill"]),
                "decode_median": med(results[str(t)][name]["decode"]) if want_decode else None,
            }
            for name in engines
        }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    with args.json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "params": {
                    "n_prompt": args.n_prompt,
                    "decode_tokens": args.decode_tokens,
                    "batch": args.batch,
                    "threads": args.threads,
                    "reps": args.reps,
                    "warmup": args.warmup,
                    "cpu_list": args.cpu_list,
                    "model": str(args.model),
                    "gguf": str(args.gguf) if use_llama else None,
                    "asm": str(args.asm),
                    "baseline_asm": str(args.baseline_asm) if args.baseline_asm else None,
                    "engines": engines,
                },
                "summary": summary,
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\nsaved {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
