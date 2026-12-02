# Parallel batched-prefill stages

Date: 2026-12-02

Host: Intel Core i7-8700B, 6 cores / 12 threads, 12 MiB L3, governor `powersave`.
Qwen3-0.6B Q8_0. Exact path only; all numbers are medians.

## Linux engine, 512-token prefill

Workload: 512 prefill tokens, 64 generated tokens, `taskset -c 0-11`,
5 repetitions after one warm-up.

| Threads | upstream main pp | parallel stages pp | gain |
|---:|---:|---:|---:|
| 6 | 260.30 tok/s | 278.17 tok/s | +6.9% |
| 12 | 256.65 tok/s | 303.30 tok/s | +18.2% |

Decode stays within noise: 43.78 vs 43.63 tok/s at 6T, 41.71 vs 41.19 tok/s at
12T.

Raw record: `2026-12-02-qwen3-prefill-threads-6t12t.json`.

## What runs in parallel

- activation quantization into the batch Q8_0 slots;
- input and post-attention RMSNorm;
- SwiGLU;
- residual additions;
- per-token QK-RMSNorm, RoPE and head-major KV store;
- GQA attention as `(token, head)` items, using the same
  `dot_f32_avx2` -> `softmax_avx2` -> `saxpy_f32_avx2` sequence as the
  per-token path.

The per-token attention path remains as fallback.

## Exactness

- Phase 1 final prefill-logit SHA-256 equals upstream `main`:
  `96bda6144adad95ae3a4d90be19361d51eec12f1711e0f9783e07607fb55d01e`.
- The same 16 generated token ids are produced.
- Bare-metal `batch=1` and `batch=32` produce identical prompt and generated
  token ids.
- `python3 scripts/test_math.py build/test_math` passes.
- `make all` and `make check-all` pass.
- Builds pass with `FAST_Q8=0`, `AVX1=1`, and `SSE2=1`.
