# Qwen3-0.6B Q8_0 thread-scaling benchmarks

Machine: Intel i7-8700B, 6 physical cores / 12 logical CPUs, Linux, governor
`powersave`. Model: Qwen3-0.6B Q8_0. Workload: 512-token prefill followed by
64 decoded tokens. CPU affinity: `taskset -c 0-11`.

The machine frequency varies substantially under sustained load, so
interleaved runs and medians are used. `llama.cpp` is more sensitive to this
than the ASM engine in some runs; the dedicated 6T/12T control runs are the
reference for the headline result.

## Headline (9 repetitions, interleaved)

| Threads | ASM prefill | llama.cpp prefill | ASM lead | ASM decode | llama.cpp decode |
|---:|---:|---:|---:|---:|---:|
| 6 | 385.15 tok/s | 341.69 tok/s | +12.7% | 38.81 tok/s | 47.10 tok/s |
| 12 | 413.86 tok/s | 372.61 tok/s | +11.1% | 38.02 tok/s | 48.55 tok/s |

## Files

- `2026-12-01-qwen3-prefill-threads-final.json`: full 1..12T matrix,
  3 repetitions, baseline ASM (`build-clean`) + final ASM + llama.cpp.
- `2026-12-01-qwen3-prefill-6t.json`: dedicated 9-repetition 6T run.
- `2026-12-01-qwen3-prefill-12t.json`: dedicated 9-repetition 12T run.
- `2026-12-02-qwen3-decode-ab.json`: dedicated 9-repetition decode A/B,
  final ASM versus the pre-optimization ASM at 6T and 12T.
- `2026-12-02-open-pr-ab.md`: review and A/B results for open PRs #80, #63,
  #64 and #22.

Decode A/B medians:

| Threads | old decode | final decode | delta |
|---:|---:|---:|---:|
| 6 | 39.73 tok/s | 39.63 tok/s | -0.3% |
| 12 | 38.15 tok/s | 37.97 tok/s | -0.5% |

The decode path itself was not modified by the prefill batch optimizations.

## Full Linux prefill thread matrix (1..12T)

**Pre-merge Qwen3 matrix:** the rows below were sampled on the pre-merge
29,800-byte binary, 512-token prompt, 64 decoded tokens, 3 repetitions with
warmup. The merged 37,880-byte binary has post-merge 6T/12T controls above;
re-run `make bench-threads` for a fresh full matrix. Values are medians. `llama.cpp`
values marked `*` were affected by the host's `powersave` throttling during
that particular matrix; the dedicated 6T/12T rows above are the stable
reference for the headline claim.

| Threads | ASM prefill | llama.cpp prefill | ASM decode | llama.cpp decode |
|---:|---:|---:|---:|---:|
| 1 | 81.16 tok/s | 73.21 tok/s | 24.99 tok/s | 23.59 tok/s |
| 2 | 156.22 | 141.52 | 35.41 | 37.85 |
| 3 | 223.85 | 199.84 | 37.89 | 41.59 |
| 4 | 286.81 | 190.19* | 40.34 | 43.46 |
| 5 | 345.43 | 241.19* | 39.23 | 34.80* |
| 6 | 387.95 | 275.65* | 38.10 | 42.35 |
| 7 | 257.17 | 242.61 | 35.36 | 43.20 |
| 8 | 288.95 | 272.92 | 38.08 | 44.85 |
| 9 | 320.01 | 297.28 | 36.66 | 46.57 |
| 10 | 352.56 | 268.38* | 38.00 | 38.91 |
| 11 | 390.40 | 288.02* | 37.76 | 39.39 |
| 12 | 420.49 | 298.74* | 38.40 | 40.63 |

The non-monotonic shape around 7T-9T is host topology-related: the i7-8700B
has six physical cores and SMT. The OS/QEMU measurements also show that
`--smp 6` is the useful setting on this machine; `--smp 12` causes severe
spin-barrier contention in the bare-metal guest.

## QEMU bare-metal OS `/bench`

The bare-metal OS has its own `/bench` command. On the i7-8700B, with the
current 32,680-byte kernel:

| QEMU mode | vCPUs | Prefill | Decode |
|---|---:|---:|---:|
| `pc` (default) | 6 | 68.21 tok/s | 49.79 tok/s |
| `pc`, pinned `taskset -c 0-5` | 6 | 57.62 | 33.40 |
| `microvm` | 6 | 42.55 | 30.54 |
| `pc` | 12 | 3.49 | 3.06 |

Launch the tested configuration with:

```bash
./scripts/run_os_vm.sh --smp 6
```

## Related analysis

- [Open PR A/B analysis](2026-12-02-open-pr-ab.md) — #80 and #63 rejected;
  Q4_0/Q4_K (#64) evaluated but not adopted. The supported path remains
  Q8_0 for both prefill and decode.
- [Phase 1 batched prefill documentation](../01-qwen3-inference/README.md#batched-prefill)
- [Phase 2 bare-metal launcher documentation](../02-baremetal-os/README.md#option-a0-local-one-command-launcher-no-root)
