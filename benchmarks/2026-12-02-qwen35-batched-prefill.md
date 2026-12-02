# Qwen3.5-2B batched prefill

Date: 2026-12-02

Host: Intel Core i7-8700B, 6 cores / 12 threads, 12 MiB L3, governor
`powersave`, QEMU/KVM with 6 vCPUs. Model: Qwen3.5-2B Q8_0 `.asmbin` v3.
Exact path only.

## Workload

- 74 prompt tokens, split into chunks of 32 + 32 + 10;
- `max_tokens=1`;
- 3 boots per batch size, median shown.

| Batch | Prefill |
|---:|---:|
| 1 | 22.25 tok/s |
| 32 | 59.10 tok/s |

Gain: **+165.6%** for `batch=32`.

Raw record: `2026-12-02-qwen35-batched-prefill.json`.

## How it works

- Embeddings and per-position RoPE tables are built for the whole chunk.
- Each layer runs one input RMSNorm pass, then the dense projections and MLP
  over all tokens.
- Full-attention layers batch QKV, then run the per-token QK-Norm/RoPE/KV and
  attention path.
- Gated DeltaNet remains sequential token by token because its recurrent state
  and short convolution depend on token order.
- The DeltaNet state and convolution history carry correctly across chunk
  boundaries.

## Exactness

- `scripts/verify_qwen35.py --smp 1,8` passes against the golden model.
- `batch=1` and `batch=32` produce identical prompt/generated token ids.
- Top-5 logits are identical for all 16 generated tokens on the 74-token
  prompt.
- Qwen3 Phase 2 path remains unchanged by this PR.
