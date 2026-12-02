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
| 6 | 394.72 tok/s | 344.82 tok/s | +14.5% | 39.69 tok/s | 42.33 tok/s |
| 12 | 416.61 tok/s | 376.04 tok/s | +10.8% | 38.20 tok/s | 48.25 tok/s |

## Files

- `2026-12-01-qwen3-prefill-threads-final.json`: full 1..12T matrix,
  3 repetitions, baseline ASM (`build-clean`) + final ASM + llama.cpp.
- `2026-12-01-qwen3-prefill-6t.json`: dedicated 9-repetition 6T run.
- `2026-12-01-qwen3-prefill-12t.json`: dedicated 9-repetition 12T run.
- `2026-12-02-qwen3-decode-ab.json`: dedicated 9-repetition decode A/B,
  final ASM versus the pre-optimization ASM at 6T and 12T.

Decode A/B medians:

| Threads | old decode | final decode | delta |
|---:|---:|---:|---:|
| 6 | 39.73 tok/s | 39.63 tok/s | -0.3% |
| 12 | 38.15 tok/s | 37.97 tok/s | -0.5% |

The decode path itself was not modified by the prefill batch optimizations.
