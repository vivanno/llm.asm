# Current branch: `perf/prefill-parallel-qwen3`

This document is the branch-specific README. The repository-root
[`README.md`](README.md) is kept aligned with the upstream project and is not
used to advertise this branch's local performance work.

## Scope

- Model: **Qwen3-0.6B Q8_0** only.
- Weights and activations: **Q8_0**.
- Qwen3.5 is out of scope for this branch.
- Main upstream feature work remains in `main`; this branch contains the Qwen3
  prefill/decode optimization work.

## Hardware and methodology

- CPU: Intel Core i7-8700B, 6 physical cores / 12 logical CPUs.
- OS: Ubuntu Linux, `intel_pstate` in `powersave` mode.
- Affinity: `taskset -c 0-11`.
- Workload: 512 prompt tokens (`pp512`) followed by 64 decoded tokens
  (`tg64`).
- Results are interleaved ASM/`llama.cpp` medians with warmup and repetitions.
  The host is thermally noisy; the dedicated 9-repetition 6T/12T controls are
  the reference for the headline numbers.

## Current performance

Current merged binary: `build/asm-llm`, **37,880 bytes**.

| Threads | ASM prefill | `llama.cpp` prefill | ASM lead | ASM decode | `llama.cpp` decode |
|---:|---:|---:|---:|---:|---:|
| **6** | **385.15 tok/s** | 341.69 tok/s | **+12.7%** | 38.81 tok/s | 47.10 tok/s |
| **12** | **413.86 tok/s** | 372.61 tok/s | **+11.1%** | 38.02 tok/s | 48.55 tok/s |

Full 1..12-thread matrix, raw JSON, decode A/B, and the current QEMU controls
are documented in [`benchmarks/README.md`](benchmarks/README.md).

### Bare-metal OS in QEMU

Current kernel: `build/asm-llm-os.elf`, **32,680 bytes**.

| QEMU mode | vCPUs | Prefill `/bench` | Decode `/bench` |
|---|---:|---:|---:|
| `pc` (tested configuration) | **6** | **68.21 tok/s** | **49.79 tok/s** |
| `pc`, pinned `taskset -c 0-5` | 6 | 57.62 | 33.40 |
| `microvm` | 6 | 42.55 | 30.54 |
| `pc` | 12 | 3.49 | 3.06 |

Use:

```bash
./scripts/run_os_vm.sh --smp 6
```

Do not use `--smp 12` on this 6c/12t host without rechecking the guest SMP
scaling: the spin-barrier contention is severe.

## What changed in this branch

### Qwen3 prefill

- 52-token batched prefill path.
- `4 rows x 2 tokens` Q8_0 kernel.
- Parallel batch quantization, writing directly into per-token buffers.
- Parallel RMSNorm, SiLU/residual passes, and per-token attention preparation.
- 4-row-aligned matmul slices.
- Batch logits were checked bit-identical against the prior ASM batch path;
  greedy tokens are identical across `-b 1/2/4/8/16/52` and 1..12 threads.

### Tooling and documentation

- `scripts/bench_prefill.py`: prefill/decode thread-scaling benchmark with
  `--baseline-asm` support.
- `make bench-prefill-quick` and `make bench-threads`.
- `scripts/run_os_vm.sh`: local QEMU launcher for the bare-metal OS.
- `benchmarks/`: raw JSON and A/B records.

## Reproduction

```bash
# Linux binary
make -B inference FAST_Q8=1 BUILD=build
make -B test-math BUILD=build
.venv2/bin/python scripts/test_math.py build/test_math

# Prefill/decode thread controls
make bench-prefill-quick
make bench-threads

# Bare-metal OS
make os FAST_Q8=1
./scripts/run_os_vm.sh --smp 6
```

## Branch state

- Branch: `perf/prefill-parallel-qwen3`
- Fork: `vivanno/llm.asm`
- Upstream: `alesha-pro/llm.asm`
- `main`/`origin/main`/`upstream/main` are now at `2a1ebaa` (upstream
  update after this branch was created). This branch is not rebased onto
  that newer main yet; rebasing/merging is a separate step.
- The root `README.md` is intentionally left as the upstream project README.
