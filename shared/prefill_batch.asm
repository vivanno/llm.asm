; ============================================================================
; prefill_batch.asm — Qwen3 prefill by layer with weight reuse
;
; This path processes a chunk of prompt tokens layer by layer:
;   for each layer:
;     QKV matmul for all tokens (same W, weight stays hot)
;     attention for each token (KV cache is filled sequentially)
;     O projection for all tokens
;     post-norm + gate/up/down for all tokens
;
; The per-token dot order is still the existing matmul_q8_0_range, so the
; result is numerically identical to the token-by-token path (FAST_Q8=1).
; ============================================================================
bits 64
default rel

%include "constants.inc"

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%define PB_MAX          512
%define PB_DIM          1024
%define PB_HIDDEN       3072
%define PB_QDIM         2048
%define PB_KVDIM        1024
%define PB_QKV          (PB_QDIM + 2*PB_KVDIM)

extern g_ctx
extern sys_mmap_anon
extern g_fp16_scales
extern g_corr4_ptr
extern g_u8_arr
extern tp_matmul_q8_0
extern tp_gqa_attn
extern tp_gqa_attn_pairs
extern tp_gqa_attn_batch
extern rmsnorm_avx2
extern softmax_avx2
extern rope_apply_avx2
extern compute_rope_cs
extern dequant_row_q8_0
extern silu_mul_avx2
extern vec_add_avx2
extern sys_write_all
extern g_dbg_fd
extern tp_matmul_q8_0_batch
extern quantize_x_q8_0
extern q8_xq
extern q8_xs
extern q8_xu8
extern quantize_x_q7_u8
%if FAST_Q8 && !AVX1
extern quantize_x_q8_0_to
extern tp_quantize_batch
extern tp_run_tokens
%endif

section .text
global transformer_prefill_batch
global transformer_prepare_prefill
%if FAST_Q8 && !AVX1
global pb_quantize_batch_range
%endif
%if FAST_Q8 && !AVX1
global gqa_attn_pair_range
global gqa_attn_pair_desc
%endif

%if FAST_Q8
%if AVX1
transformer_prepare_prefill:
    ret
transformer_prefill_batch:
    mov     eax, 1
    ret
%else
transformer_prepare_prefill:
    ret

; ----------------------------------------------------------------------------
; void gqa_attn_pair_range(uint64 layer_kv_base, uint64 pos,
;                          uint64 scale_gqa_packed, uint64 pair0, uint64 pair1)
; Qwen3 GQA: ratio 2, 16 Q heads, 8 KV heads, head_dim 128.
; One pair = two Q heads sharing one KV head. K vectors are loaded once for
; both Q heads; V is accumulated for both heads one 128-byte output slice at
; a time, so the attention output is written once.
; ----------------------------------------------------------------------------
gqa_attn_pair_desc:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 104

    ; desc: [0]=q_base [8]=out_base [16]=layer_kv_base [24]=pos
    ;       [32]=packed scale [40]=pair0 [48]=pair1 [56]=scratch
    mov     rax, [rdi + 0]
    mov     [rsp + 80], rax             ; q_base
    mov     rax, [rdi + 8]
    mov     [rsp + 88], rax             ; out_base
    mov     rax, [rdi + 16]
    mov     [rsp + 0], rax              ; layer_kv_base
    mov     rax, [rdi + 24]
    mov     [rsp + 8], rax              ; pos
    mov     eax, [rdi + 32]
    mov     [rsp + 16], eax             ; attention scale (f32 bits)
    mov     rax, [rdi + 40]
    mov     [rsp + 24], rax             ; pair
    mov     rax, [rdi + 48]
    mov     [rsp + 32], rax             ; pair end
    mov     rax, [rdi + 56]
    mov     [rsp + 96], rax             ; scratch base

    lea     r15, [rel g_ctx]
    mov     rax, [r15 + CTX_MAX_SEQ]
    imul    rax, [r15 + CTX_HEAD_DIM]
    shl     rax, 2
    mov     [rsp + 40], rax             ; kv_head_stride

.pair_lp:
    mov     rcx, [rsp + 24]
    cmp     rcx, [rsp + 32]
    jae     .pair_done

    ; q0/q1, scratch0/1, out0/1 for the two heads of this KV head.
    mov     rax, rcx
    shl     rax, 1                      ; first Q head
    mov     rdx, [r15 + CTX_HEAD_DIM]
    shl     rdx, 2                      ; head_bytes
    imul    rax, rdx
    mov     rbx, [rsp + 80]             ; q_base
    add     rbx, rax                    ; q0
    lea     rbp, [rbx + rdx]            ; q1

    mov     r14, [rsp + 96]             ; private per-worker scratch
    mov     rax, [r15 + CTX_MAX_SEQ]
    shl     rax, 2
    lea     r10, [r14 + rax]            ; scores1
    mov     [rsp + 48], r10

    mov     r12, rcx
    imul    r12, [rsp + 40]
    mov     rax, [r15 + CTX_BUF_K_CACHE]
    add     rax, [rsp + 0]
    add     rax, r12
    mov     r12, rax                    ; k base

    mov     rax, rcx
    shl     rax, 1
    imul    rax, rdx
    mov     r10, [rsp + 88]             ; out_base
    add     r10, rax
    mov     [rsp + 56], r10             ; out0
    lea     r10, [r10 + rdx]
    mov     [rsp + 64], r10             ; out1

    mov     rax, [r15 + CTX_BUF_V_CACHE]
    add     rax, [rsp + 0]
    mov     rdx, [rsp + 24]
    imul    rdx, [rsp + 40]
    add     rax, rdx
    mov     [rsp + 72], rax             ; v base

    ; K dot for both Q heads; K is loaded once per position.
    mov     r10, [rsp + 48]             ; scores1
    mov     r13, [rsp + 8]
    xor     r11d, r11d                  ; t
.score_lp:
    cmp     r11, r13
    ja      .scores_done
    prefetcht0 [r12 + 512]
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm4, ymm4, ymm4
    vxorps  ymm5, ymm5, ymm5
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7
    xor     eax, eax
.score_vec:
    vmovups ymm8,  [r12 + rax]
    vmovups ymm9,  [r12 + rax + 32]
    vmovups ymm10, [r12 + rax + 64]
    vmovups ymm11, [r12 + rax + 96]
    vfmadd231ps ymm0, ymm8,  [rbx + rax]
    vfmadd231ps ymm1, ymm9,  [rbx + rax + 32]
    vfmadd231ps ymm2, ymm10, [rbx + rax + 64]
    vfmadd231ps ymm3, ymm11, [rbx + rax + 96]
    vfmadd231ps ymm4, ymm8,  [rbp + rax]
    vfmadd231ps ymm5, ymm9,  [rbp + rax + 32]
    vfmadd231ps ymm6, ymm10, [rbp + rax + 64]
    vfmadd231ps ymm7, ymm11, [rbp + rax + 96]
    add     rax, 128
    cmp     rax, 512
    jb      .score_vec

    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm3, ymm0, 1
    vaddss  xmm0, xmm0, xmm3

    vaddps  ymm4, ymm4, ymm5
    vaddps  ymm6, ymm6, ymm7
    vaddps  ymm4, ymm4, ymm6
    vhaddps ymm4, ymm4, ymm4
    vhaddps ymm4, ymm4, ymm4
    vextractf128 xmm3, ymm4, 1
    vaddss  xmm1, xmm4, xmm3

    vmulss  xmm0, xmm0, [rsp + 16]
    vmulss  xmm1, xmm1, [rsp + 16]
    vmovss  [r14 + r11*4], xmm0
    vmovss  [r10 + r11*4], xmm1
    add     r12, 512
    inc     r11
    jmp     .score_lp

.scores_done:
    mov     rdi, r14
    mov     rsi, r13
    inc     rsi
    call    softmax_avx2
    mov     rdi, [rsp + 48]
    mov     rsi, r13
    inc     rsi
    call    softmax_avx2

    ; V accumulation: one 128-byte slice for both heads at a time.
    mov     r12, [rsp + 48]             ; scores1
    xor     ebx, ebx                    ; output byte offset: 0,128,256,384
.v_group:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm4, ymm4, ymm4
    vxorps  ymm5, ymm5, ymm5
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7
    mov     r8, [rsp + 72]
    add     r8, rbx
    xor     ebp, ebp                    ; t
.v_t:
    cmp     rbp, r13
    ja      .v_store
    prefetcht0 [r8 + 512]
    vmovups ymm8,  [r8]
    vmovups ymm9,  [r8 + 32]
    vmovups ymm10, [r8 + 64]
    vmovups ymm11, [r8 + 96]
    vbroadcastss ymm12, [r14 + rbp*4]
    vbroadcastss ymm13, [r12 + rbp*4]
    vfmadd231ps ymm0, ymm8, ymm12
    vfmadd231ps ymm4, ymm8, ymm13
    vfmadd231ps ymm1, ymm9, ymm12
    vfmadd231ps ymm5, ymm9, ymm13
    vfmadd231ps ymm2, ymm10, ymm12
    vfmadd231ps ymm6, ymm10, ymm13
    vfmadd231ps ymm3, ymm11, ymm12
    vfmadd231ps ymm7, ymm11, ymm13
    add     r8, 512
    inc     rbp
    jmp     .v_t

.v_store:
    mov     rax, [rsp + 56]
    add     rax, rbx
    vmovups [rax], ymm0
    vmovups [rax + 32], ymm1
    vmovups [rax + 64], ymm2
    vmovups [rax + 96], ymm3
    mov     rax, [rsp + 64]
    add     rax, rbx
    vmovups [rax], ymm4
    vmovups [rax + 32], ymm5
    vmovups [rax + 64], ymm6
    vmovups [rax + 96], ymm7
    add     rbx, 128
    cmp     rbx, 512
    jb      .v_group

    inc     qword [rsp + 24]
    jmp     .pair_lp

.pair_done:
    add     rsp, 104
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Wrapper used by the per-token path and by tools: build a descriptor from
; g_ctx and run the same pair kernel.
gqa_attn_pair_range:
    push    rbx
    sub     rsp, 64
    mov     [rsp + 16], rdi             ; layer_kv_base
    mov     [rsp + 24], rsi             ; pos
    mov     [rsp + 32], rdx             ; packed
    mov     [rsp + 40], rcx             ; pair0
    mov     [rsp + 48], r8              ; pair1
    lea     rbx, [rel g_ctx]
    mov     rax, [rbx + CTX_BUF_Q]
    mov     [rsp + 0], rax
    mov     rax, [rbx + CTX_BUF_ATT_OUT]
    mov     [rsp + 8], rax
    mov     rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 3                      ; 2 * max_seq * sizeof(float)
    imul    rax, [rsp + 40]             ; pair0
    add     rax, [rbx + CTX_BUF_ATT_SCR]
    mov     [rsp + 56], rax
    mov     rdi, rsp
    call    gqa_attn_pair_desc
    add     rsp, 64
    pop     rbx
    ret

; void prefill_attn_token(const void *blk, uint64 layer, uint64 pos)
; Q/K/V pointers in g_ctx point to this token's contiguous qkv slice.
; CTX_BUF_ATT_OUT points to this token's attention output.
prefill_attn_token:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    mov     [rsp + 0], rdi              ; blk
    mov     [rsp + 8], rsi              ; layer
    mov     [rsp + 16], rdx             ; pos
    lea     rbp, [rel g_ctx]

    ; q_norm = blk + dim*4 ; k_norm = q_norm + head_dim*4
    mov     rax, [rbp + CTX_DIM]
    shl     rax, 2
    lea     r12, [rdi + rax]
    mov     [rsp + 24], r12
    mov     rax, [rbp + CTX_HEAD_DIM]
    shl     rax, 2
    add     rax, r12
    mov     [rsp + 32], rax

    ; RoPE tables for this position
    mov     rdi, [rbp + CTX_BUF_COS]
    mov     rsi, [rbp + CTX_BUF_SIN]
    mov     rdx, [rbp + CTX_BUF_INV_FREQ]
    mov     rcx, [rbp + CTX_HEAD_DIM]
    shr     rcx, 1
    mov     r8,  [rsp + 16]
    call    compute_rope_cs

    ; Q RMSNorm per head
    mov     r13, [rbp + CTX_BUF_Q]
    mov     r14, [rbp + CTX_N_HEADS]
    mov     r15, [rbp + CTX_HEAD_DIM]
    shl     r15, 2
.qn_lp:
    mov     rdi, r13
    mov     rsi, r13
    mov     rdx, [rsp + 24]
    mov     rcx, [rbp + CTX_HEAD_DIM]
    vmovss  xmm0, [rbp + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r13, r15
    dec     r14
    jnz     .qn_lp

    ; K RMSNorm per KV head
    mov     r13, [rbp + CTX_BUF_K]
    mov     r14, [rbp + CTX_N_KV_HEADS]
.kn_lp:
    mov     rdi, r13
    mov     rsi, r13
    mov     rdx, [rsp + 32]
    mov     rcx, [rbp + CTX_HEAD_DIM]
    vmovss  xmm0, [rbp + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r13, r15
    dec     r14
    jnz     .kn_lp

    ; RoPE Q/K
    mov     rdi, [rbp + CTX_BUF_Q]
    mov     rsi, [rbp + CTX_BUF_COS]
    mov     rdx, [rbp + CTX_BUF_SIN]
    mov     rcx, [rbp + CTX_N_HEADS]
    mov     r8,  [rbp + CTX_HEAD_DIM]
    call    rope_apply_avx2
    mov     rdi, [rbp + CTX_BUF_K]
    mov     rsi, [rbp + CTX_BUF_COS]
    mov     rdx, [rbp + CTX_BUF_SIN]
    mov     rcx, [rbp + CTX_N_KV_HEADS]
    mov     r8,  [rbp + CTX_HEAD_DIM]
    call    rope_apply_avx2

    ; layer_kv_base = layer * max_seq * kv_dim * 4
    mov     rax, [rsp + 8]
    imul    rax, [rbp + CTX_MAX_SEQ]
    imul    rax, [rbp + CTX_KV_DIM]
    shl     rax, 2
    mov     [rsp + 40], rax

    ; Store K/V into head-major cache [layer, kv_h, pos, head_dim]
    mov     r15, [rbp + CTX_HEAD_DIM]
    shl     r15, 2                       ; head_bytes
    mov     r14, [rbp + CTX_MAX_SEQ]
    imul    r14, r15                    ; kv_head_stride
    mov     rcx, [rsp + 16]
    imul    rcx, r15                    ; pos_off
    add     rax, rcx
    mov     rdi, [rbp + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rdx, [rbp + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     rsi, [rbp + CTX_BUF_K]
    mov     r8,  [rbp + CTX_BUF_V]
    mov     r12, [rbp + CTX_N_KV_HEADS]
.kv_h_lp:
    xor     eax, eax
.kv_c_lp:
    cmp     rax, r15
    jae     .kv_h_next
    vmovups ymm0, [rsi + rax]
    vmovups ymm1, [r8 + rax]
    vmovups [rdi + rax], ymm0
    vmovups [rdx + rax], ymm1
    add     rax, 32
    jmp     .kv_c_lp
.kv_h_next:
    add     rsi, r15
    add     r8,  r15
    add     rdi, r14
    add     rdx, r14
    dec     r12
    jnz     .kv_h_lp

    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret


; ----------------------------------------------------------------------------
; void pb_quantize_batch_range(const float *X, uint64 B, uint64 K,
;                              uint64 stride, uint64 b0, uint64 b1)
; Quantizes tokens [b0, b1) directly into the batch buffers.  Each token has
; its own output range, so this is safe to run on the worker pool.
; ----------------------------------------------------------------------------
%if FAST_Q8 && !AVX1
pb_quantize_batch_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi                    ; X
    mov     r13, rsi                    ; B
    mov     r14, rdx                    ; K
    mov     r15, rcx                    ; input stride
    mov     rbx, r8                     ; token b0
    mov     rbp, r9                     ; token b1
.lp:
    cmp     rbx, rbp
    jae     .done
    mov     rdi, r12
    mov     rax, rbx
    imul    rax, r15
    add     rdi, rax                    ; x[b]

    mov     rsi, r14                    ; K
    mov     rdx, rbx
    shl     rdx, 12                     ; b * 4096
    lea     rdx, [pb_xq + rdx]
    mov     rcx, rbx
    shl     rcx, 9                      ; b * 512
    lea     rcx, [pb_xs + rcx]
    call    quantize_x_q8_0_to

    mov     rax, rbx
    shl     rax, 3
    mov     rdx, rbx
    shl     rdx, 12
    lea     rdx, [pb_xq + rdx]
    mov     [pb_xq_ptr + rax], rdx
    mov     rdx, rbx
    shl     rdx, 9
    lea     rdx, [pb_xs + rdx]
    mov     [pb_xs_ptr + rax], rdx
    inc     rbx
    jmp     .lp
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; void pb_quantize_batch(const float *X, uint64 B, uint64 K, uint64 stride)
; Copies each token's Q8 quantisation into fixed-stride batch buffers.
pb_quantize_batch:
%if FAST_Q8 && !AVX1
    cmp     dword [rel pb_u7_ready], 0
    jne     .serial
    jmp     tp_quantize_batch
.serial:
%endif
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    xor     ebx, ebx
.lp:
    cmp     rbx, r13
    jae     .done
    mov     rdi, r12
    mov     rsi, r14
    cmp     dword [rel pb_u7_ready], 0
    je      .q8_quant
    call    quantize_x_q7_u8
    jmp     .quant_done
.q8_quant:
    call    quantize_x_q8_0
.quant_done:

    ; Xq: pb_xq + b*4096
    mov     rdi, rbx
    shl     rdi, 12
    lea     rdi, [pb_xq + rdi]
    lea     rsi, [rel q8_xq]
    mov     rcx, r14
    rep movsb

    cmp     dword [rel pb_u7_ready], 0
    je      .no_u8_copy
    mov     rdi, rbx
    shl     rdi, 12
    lea     rdi, [pb_u8 + rdi]
    lea     rsi, [rel q8_xu8]
    mov     rcx, r14
    rep movsb
.no_u8_copy:

    ; Xs: pb_xs + b*512 bytes
    mov     rax, r14
    shr     rax, 5
    shl     rax, 2
    mov     rdi, rbx
    shl     rdi, 9
    lea     rdi, [pb_xs + rdi]
    lea     rsi, [rel q8_xs]
    mov     rcx, rax
    rep movsb

    ; pointers
    mov     rax, rbx
    shl     rax, 3
    lea     rcx, [pb_xq_ptr]
    mov     rdi, rbx
    shl     rdi, 12
    lea     rdi, [pb_xq + rdi]
    mov     [rcx + rax], rdi
    lea     rcx, [pb_xs_ptr]
    mov     rdi, rbx
    shl     rdi, 9
    lea     rdi, [pb_xs + rdi]
    mov     [rcx + rax], rdi
    cmp     dword [rel pb_u7_ready], 0
    je      .no_u8_ptr
    lea     rcx, [pb_u8_ptr]
    mov     rdi, rbx
    shl     rdi, 12
    lea     rdi, [pb_u8 + rdi]
    mov     [rcx + rax], rdi
.no_u8_ptr:

    add     r12, r15
    inc     rbx
    jmp     .lp
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; void pb_fill_out_ptrs(float *base, uint64 stride_bytes, uint64 B)
pb_fill_out_ptrs:
    lea     r8, [pb_out_ptr]
    xor     eax, eax
    mov     r9, rdi
.lp:
    cmp     rax, rdx
    jae     .done
    mov     [r8 + rax*8], r9
    add     r9, rsi
    inc     rax
    jmp     .lp
.done:
    ret


; ----------------------------------------------------------------------------
; Token-range callbacks for tp_run_tokens.  Each callback reads its argument
; block, so the worker pool only has to pass [b0, b1).
; ----------------------------------------------------------------------------
%if FAST_Q8 && !AVX1
pb_elem_rmsnorm_slice:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, [rel pb_elem_stride]
    mov     r13, [rel pb_elem_n]
    mov     r14, [rel pb_elem_w]
    mov     r15, [rel pb_elem_a]
.lp:
    cmp     rbx, rbp
    jae     .done
    mov     rax, rbx
    imul    rax, r12
    lea     rdi, [r15 + rax]            ; out
    mov     rsi, rbx
    imul    rsi, r12
    add     rsi, [rel pb_elem_b]        ; x
    mov     rdx, r14                    ; weight
    mov     rcx, r13                    ; n
    vmovss  xmm0, [rel pb_elem_eps]
    call    rmsnorm_avx2
    inc     rbx
    jmp     .lp
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

pb_elem_silu_slice:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, [rel pb_elem_stride]
    mov     r13, [rel pb_elem_n]
    mov     r14, [rel pb_elem_a]
.lp:
    cmp     rbx, rbp
    jae     .done
    mov     rdi, r14
    mov     rax, rbx
    imul    rax, r12
    add     rdi, rax                    ; gate
    mov     rsi, rdi
    mov     rax, r13
    shl     rax, 2
    add     rsi, rax                    ; up = gate + n*4
    mov     rdx, r13
    call    silu_mul_avx2
    inc     rbx
    jmp     .lp
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

pb_elem_vecadd_slice:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, [rel pb_elem_stride]
    mov     r13, [rel pb_elem_n]
    mov     r14, [rel pb_elem_a]
.lp:
    cmp     rbx, rbp
    jae     .done
    mov     rdi, r14
    mov     rax, rbx
    imul    rax, r12
    add     rdi, rax                    ; dst
    mov     rsi, rbx
    imul    rsi, r12
    add     rsi, [rel pb_elem_b]        ; src
    mov     rdx, r13
    call    vec_add_avx2
    inc     rbx
    jmp     .lp
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif


; ----------------------------------------------------------------------------
; One token of prefill attention preparation: in-place Q/K RMSNorm, RoPE,
; head-major K/V-cache store, and Q/output/position pointer publication.
; rdi=blk, rsi=layer, rdx=pos, rcx=token index.
; ----------------------------------------------------------------------------
%if FAST_Q8 && !AVX1
pb_attn_prep_one:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 584                    ; 256 B cos + 256 B sin + locals

    mov     [rsp + 512], rdi            ; blk
    mov     [rsp + 520], rsi            ; layer
    mov     [rsp + 528], rdx            ; pos
    mov     [rsp + 536], rcx            ; token index
    lea     rbp, [rel g_ctx]

    ; q = pb_qkv + b * PB_QKV * 4
    mov     rax, rcx
    imul    rax, PB_QKV * 4
    lea     r15, [pb_qkv + rax]
    mov     [rsp + 544], r15            ; q
    mov     rax, [rbp + CTX_Q_DIM]
    shl     rax, 2
    lea     r12, [r15 + rax]            ; k
    mov     [rsp + 552], r12
    mov     rax, [rbp + CTX_KV_DIM]
    shl     rax, 2
    lea     r13, [r12 + rax]            ; v
    mov     [rsp + 560], r13
    mov     rax, [rbp + CTX_HEAD_DIM]
    shl     rax, 2
    mov     [rsp + 568], rax            ; head_bytes

    ; Q RMSNorm per head, in place
    mov     r14, [rsp + 512]
    mov     rax, [rbp + CTX_DIM]
    shl     rax, 2
    add     r14, rax                    ; q_norm weight
    mov     r15, [rsp + 544]
    mov     rbx, [rbp + CTX_N_HEADS]
.qn_lp:
    mov     rdi, r15
    mov     rsi, r15
    mov     rdx, r14
    mov     rcx, [rbp + CTX_HEAD_DIM]
    vmovss  xmm0, [rbp + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r15, [rsp + 568]
    dec     rbx
    jnz     .qn_lp

    ; K RMSNorm per KV head, in place
    mov     r14, [rsp + 512]
    mov     rax, [rbp + CTX_DIM]
    shl     rax, 2
    add     r14, rax                    ; q_norm
    add     r14, [rsp + 568]            ; k_norm
    mov     r15, [rsp + 552]
    mov     rbx, [rbp + CTX_N_KV_HEADS]
.kn_lp:
    mov     rdi, r15
    mov     rsi, r15
    mov     rdx, r14
    mov     rcx, [rbp + CTX_HEAD_DIM]
    vmovss  xmm0, [rbp + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r15, [rsp + 568]
    dec     rbx
    jnz     .kn_lp

    ; RoPE tables for this position, in worker-private scratch.
    mov     rdi, rsp
    lea     rsi, [rsp + 256]
    mov     rdx, [rbp + CTX_BUF_INV_FREQ]
    mov     rcx, [rbp + CTX_HEAD_DIM]
    shr     rcx, 1
    mov     r8, [rsp + 528]
    call    compute_rope_cs

    mov     rdi, [rsp + 544]
    mov     rsi, rsp
    lea     rdx, [rsp + 256]
    mov     rcx, [rbp + CTX_N_HEADS]
    mov     r8,  [rbp + CTX_HEAD_DIM]
    call    rope_apply_avx2

    mov     rdi, [rsp + 552]
    mov     rsi, rsp
    lea     rdx, [rsp + 256]
    mov     rcx, [rbp + CTX_N_KV_HEADS]
    mov     r8,  [rbp + CTX_HEAD_DIM]
    call    rope_apply_avx2

    ; layer_kv_base + pos * head_bytes
    mov     rax, [rsp + 520]
    imul    rax, [rbp + CTX_MAX_SEQ]
    imul    rax, [rbp + CTX_KV_DIM]
    shl     rax, 2
    mov     rcx, [rsp + 528]
    imul    rcx, [rsp + 568]
    add     rax, rcx
    mov     rdi, [rbp + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rdx, [rbp + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     rsi, [rsp + 552]            ; k
    mov     r8,  [rsp + 560]            ; v

    mov     r14, [rbp + CTX_MAX_SEQ]
    imul    r14, [rsp + 568]            ; kv_head_stride
    mov     r12, [rbp + CTX_N_KV_HEADS]
.kv_h_lp:
    xor     eax, eax
.kv_c_lp:
    cmp     rax, [rsp + 568]
    jae     .kv_h_next
    vmovups ymm0, [rsi + rax]
    vmovups ymm1, [r8 + rax]
    vmovups [rdi + rax], ymm0
    vmovups [rdx + rax], ymm1
    add     rax, 32
    jmp     .kv_c_lp
.kv_h_next:
    add     rsi, [rsp + 568]
    add     r8,  [rsp + 568]
    add     rdi, r14
    add     rdx, r14
    dec     r12
    jnz     .kv_h_lp

    ; Publish pointers consumed by tp_gqa_attn_batch.
    mov     rax, [rsp + 536]
    mov     rcx, [rsp + 544]
    mov     [pb_attn_q_ptrs + rax*8], rcx
    mov     rcx, rax
    imul    rcx, PB_QDIM * 4
    lea     rcx, [pb_att + rcx]
    mov     [pb_attn_out_ptrs + rax*8], rcx
    mov     rcx, [rsp + 528]
    mov     [pb_attn_pos + rax*8], rcx

    add     rsp, 584
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Token-range callback for tp_run_tokens.
pb_attn_prep_slice:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, [rel pb_attn_blk]
    mov     r13, [rel pb_attn_layer]
    mov     r14, [rel pb_attn_start]
.lp:
    cmp     rbx, rbp
    jae     .done
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    add     rdx, rbx
    mov     rcx, rbx
    call    pb_attn_prep_one
    inc     rbx
    jmp     .lp
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; uint64 transformer_prefill_batch(const uint32 *tokens, uint64 n_tokens,
;                                  uint64 start_pos, uint64 batch)
; Returns 0 on success, 1 if this model shape / build is unsupported.
transformer_prefill_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 200

    mov     [rsp + 0], rdi              ; tokens
    mov     [rsp + 8], rsi              ; n_tokens
    mov     [rsp + 16], rdx             ; start_pos
    mov     rax, rcx
    cmp     rax, 1
    jae     .b_ok
    mov     eax, 1
.b_ok:
    cmp     rax, PB_MAX
    jbe     .b_clamped
    mov     eax, PB_MAX
.b_clamped:
    mov     [rsp + 24], rax             ; batch

    lea     rbp, [rel g_ctx]
    cmp     qword [rbp + CTX_DIM], PB_DIM
    jne     .unsupported
    cmp     qword [rbp + CTX_HIDDEN_DIM], PB_HIDDEN
    jne     .unsupported
    cmp     qword [rbp + CTX_Q_DIM], PB_QDIM
    jne     .unsupported
    cmp     qword [rbp + CTX_KV_DIM], PB_KVDIM
    jne     .unsupported
    cmp     qword [rbp + CTX_N_HEADS], 16
    jne     .unsupported
    cmp     qword [rbp + CTX_N_KV_HEADS], 8
    jne     .unsupported
    cmp     qword [rbp + CTX_HEAD_DIM], 128
    jne     .unsupported
    cmp     qword [rbp + CTX_MAX_SEQ], 4096
    ja      .unsupported

    ; Save decode-time pointers.
    mov     rax, [rbp + CTX_BUF_Q]
    mov     [rsp + 136], rax
    mov     rax, [rbp + CTX_BUF_K]
    mov     [rsp + 144], rax
    mov     rax, [rbp + CTX_BUF_V]
    mov     [rsp + 152], rax
    mov     rax, [rbp + CTX_BUF_ATT_OUT]
    mov     [rsp + 160], rax

    mov     qword [rsp + 32], 0         ; chunk_start
.chunk_lp:
    mov     rax, [rsp + 32]
    cmp     rax, [rsp + 8]
    jae     .chunks_done

    mov     rcx, [rsp + 24]
    mov     rdx, [rsp + 8]
    sub     rdx, rax
    cmp     rcx, rdx
    cmova   rcx, rdx
    mov     [rsp + 40], rcx             ; bcount
    lea     rax, [rcx - 1]
    mov     [rsp + 168], rax            ; last token in chunk

    ; Embeddings for this chunk
    xor     r12d, r12d
.emb_lp:
    cmp     r12, [rsp + 40]
    jae     .emb_done
    mov     rcx, [rsp + 0]
    mov     rax, [rsp + 32]
    add     rax, r12
    mov     edi, [rcx + rax*4]
    mov     rax, [rbp + CTX_DIM]
    mov     ecx, [rbp + CTX_SCALE_SHIFT]
    mov     rdx, rax
    shr     rdx, cl
    add     rdx, rax
    imul    rdi, rdx
    add     rdi, [rbp + CTX_EMB_PTR]
    mov     rsi, r12
    imul    rsi, PB_DIM * 4
    add     rsi, pb_x
    mov     rdx, [rbp + CTX_DIM]
    call    dequant_row_q8_0
    inc     r12
    jmp     .emb_lp
.emb_done:

    mov     qword [rsp + 48], 0         ; layer
.layer_lp:
    mov     rax, [rsp + 48]
    cmp     rax, [rbp + CTX_N_LAYERS]
    jae     .layers_done

    ; blk
    imul    rax, [rbp + CTX_LAYER_STRIDE]
    add     rax, [rbp + CTX_LAYERS_PTR]
    mov     [rsp + 56], rax
    mov     rbx, rax

    ; norm pointers
    mov     rax, [rbp + CTX_DIM]
    shl     rax, 2
    lea     r12, [rbx + rax]            ; q_norm
    mov     [rsp + 112], r12
    mov     rax, [rbp + CTX_HEAD_DIM]
    shl     rax, 2
    add     rax, r12
    mov     [rsp + 120], rax            ; k_norm
    mov     rax, [rbp + CTX_DIM]
    shl     rax, 2
    lea     r12, [rbx + rax]            ; q_norm again
    mov     rax, [rbp + CTX_HEAD_DIM]
    shl     rax, 2
    lea     r13, [r12 + rax]            ; k_norm
    lea     r14, [r13 + rax]            ; post_norm
    mov     [rsp + 128], r14

    ; q_proj = align64(blk + 4*norm bytes)
    mov     rax, [rbp + CTX_DIM]
    mov     rcx, [rbp + CTX_HEAD_DIM]
    lea     rdx, [rax + rcx]
    shl     rdx, 3
    add     rdx, rbx
    add     rdx, 63
    and     rdx, -64
    mov     [rsp + 64], rdx             ; q_proj

    ; strides
    mov     r8,  [rbp + CTX_Q_DIM]
    mov     r9,  [rbp + CTX_KV_DIM]
    mov     r10, [rbp + CTX_DIM]
    mov     ecx, [rbp + CTX_SCALE_SHIFT]
    mov     r11, r10
    shr     r11, cl
    add     r11, r10                    ; dim_stride
    mov     r12, r8
    shr     r12, cl
    add     r12, r8                     ; q_dim_stride

    ; k_proj, v_proj, o_proj
    mov     rax, r8
    imul    rax, r11
    add     rax, rdx
    add     rax, 63
    and     rax, -64
    ; k_proj in rax
    mov     rcx, r9
    imul    rcx, r11
    add     rax, rcx
    add     rax, 63
    and     rax, -64
    ; v_proj in rax
    add     rax, rcx
    add     rax, 63
    and     rax, -64
    ; o_proj in rax
    mov     [rsp + 72], rax
    ; gate_proj = align64(o_proj + dim*q_dim_stride)
    mov     rdx, r10
    imul    rdx, r12
    add     rax, rdx
    add     rax, 63
    and     rax, -64
    mov     [rsp + 80], rax
    ; up_proj
    mov     rdx, [rbp + CTX_HIDDEN_DIM]
    imul    rdx, r11
    add     rax, rdx
    add     rax, 63
    and     rax, -64
    mov     [rsp + 88], rax
    ; down_proj
    add     rax, rdx
    add     rax, 63
    and     rax, -64
    mov     [rsp + 96], rax

    ; QKV stage: parallel RMSNorm all tokens, then one batch kernel call
    lea     rax, [pb_xb]
    mov     [rel pb_elem_a], rax
    lea     rax, [pb_x]
    mov     [rel pb_elem_b], rax
    mov     rax, [rsp + 56]
    mov     [rel pb_elem_w], rax
    mov     rax, [rbp + CTX_DIM]
    mov     [rel pb_elem_n], rax
    mov     qword [rel pb_elem_stride], PB_DIM * 4
    vmovss  xmm0, [rbp + CTX_RMS_EPS]
    vmovss  [rel pb_elem_eps], xmm0
    lea     rdi, [rel pb_elem_rmsnorm_slice]
    mov     rsi, [rsp + 40]
    call    tp_run_tokens
    mov     rdi, pb_xb
    mov     rsi, [rsp + 40]
    mov     rdx, [rbp + CTX_DIM]
    mov     rcx, PB_DIM * 4
    call    pb_quantize_batch
    lea     rdi, [pb_qkv]
    mov     rsi, PB_QKV * 4
    mov     rdx, [rsp + 40]
    call    pb_fill_out_ptrs
    mov     rdi, [rsp + 64]
    lea     rsi, [pb_xq_ptr]
    lea     rdx, [pb_xs_ptr]
    lea     rcx, [pb_out_ptr]
    mov     r8, [rbp + CTX_Q_DIM]
    add     r8, [rbp + CTX_KV_DIM]
    add     r8, [rbp + CTX_KV_DIM]
    mov     r9, [rbp + CTX_DIM]
    mov     r10, [rsp + 40]
    call    tp_matmul_q8_0_batch

    ; Attention stage: prepare all tokens, then run one batched attention job.
    mov     rax, [rsp + 48]             ; layer
    imul    rax, [rbp + CTX_MAX_SEQ]
    imul    rax, [rbp + CTX_KV_DIM]
    shl     rax, 2
    mov     [rsp + 176], rax            ; layer_kv_base

    mov     rax, [rbp + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel pb_one]
    vdivss  xmm1, xmm1, xmm0
    vmovd   eax, xmm1
    mov     rdx, [rbp + CTX_N_HEADS]
    mov     rcx, [rbp + CTX_N_KV_HEADS]
    mov     r8, rdx
    mov     rax, r8
    xor     edx, edx
    div     rcx                         ; rax = gqa_ratio
    shl     rax, 32
    vmovd   ecx, xmm1
    or      rax, rcx
    mov     [rsp + 184], rax            ; packed scale/gqa

    mov     rax, [rsp + 56]
    mov     [rel pb_attn_blk], rax
    mov     rax, [rsp + 48]
    mov     [rel pb_attn_layer], rax
    mov     rax, [rsp + 16]
    add     rax, [rsp + 32]
    mov     [rel pb_attn_start], rax
    lea     rdi, [rel pb_attn_prep_slice]
    mov     rsi, [rsp + 40]
    call    tp_run_tokens
    lea     rdi, [pb_attn_q_ptrs]
    lea     rsi, [pb_attn_out_ptrs]
    lea     rdx, [pb_attn_pos]
    mov     rcx, [rsp + 40]
    mov     r8,  [rsp + 176]
    mov     r9,  [rsp + 184]
    mov     r10, 8
    call    tp_gqa_attn_batch

    ; O projection, one batch kernel call
    mov     rdi, pb_att
    mov     rsi, [rsp + 40]
    mov     rdx, [rbp + CTX_Q_DIM]
    mov     rcx, PB_QDIM * 4
    call    pb_quantize_batch
    lea     rdi, [pb_xb]
    mov     rsi, PB_DIM * 4
    mov     rdx, [rsp + 40]
    call    pb_fill_out_ptrs
    mov     rdi, [rsp + 72]
    lea     rsi, [pb_xq_ptr]
    lea     rdx, [pb_xs_ptr]
    lea     rcx, [pb_out_ptr]
    mov     r8, [rbp + CTX_DIM]
    mov     r9, [rbp + CTX_Q_DIM]
    mov     r10, [rsp + 40]
    call    tp_matmul_q8_0_batch

    lea     rax, [pb_x]
    mov     [rel pb_elem_a], rax
    lea     rax, [pb_xb]
    mov     [rel pb_elem_b], rax
    mov     rax, [rbp + CTX_DIM]
    mov     [rel pb_elem_n], rax
    mov     qword [rel pb_elem_stride], PB_DIM * 4
    lea     rdi, [rel pb_elem_vecadd_slice]
    mov     rsi, [rsp + 40]
    call    tp_run_tokens

    ; post-attention norm, all tokens in parallel
    lea     rax, [pb_xb]
    mov     [rel pb_elem_a], rax
    lea     rax, [pb_x]
    mov     [rel pb_elem_b], rax
    mov     rax, [rsp + 128]
    mov     [rel pb_elem_w], rax
    mov     rax, [rbp + CTX_DIM]
    mov     [rel pb_elem_n], rax
    mov     qword [rel pb_elem_stride], PB_DIM * 4
    vmovss  xmm0, [rbp + CTX_RMS_EPS]
    vmovss  [rel pb_elem_eps], xmm0
    lea     rdi, [rel pb_elem_rmsnorm_slice]
    mov     rsi, [rsp + 40]
    call    tp_run_tokens

    ; fused gate+up projection, one batch kernel call
    mov     rdi, pb_xb
    mov     rsi, [rsp + 40]
    mov     rdx, [rbp + CTX_DIM]
    mov     rcx, PB_DIM * 4
    call    pb_quantize_batch
    lea     rdi, [pb_gate]
    mov     rsi, 2 * PB_HIDDEN * 4
    mov     rdx, [rsp + 40]
    call    pb_fill_out_ptrs
    mov     rdi, [rsp + 80]
    lea     rsi, [pb_xq_ptr]
    lea     rdx, [pb_xs_ptr]
    lea     rcx, [pb_out_ptr]
    mov     r8, [rbp + CTX_HIDDEN_DIM]
    add     r8, r8
    mov     r9, [rbp + CTX_DIM]
    mov     r10, [rsp + 40]
    call    tp_matmul_q8_0_batch

    lea     rax, [pb_gate]
    mov     [rel pb_elem_a], rax
    mov     rax, [rbp + CTX_HIDDEN_DIM]
    mov     [rel pb_elem_n], rax
    mov     qword [rel pb_elem_stride], 2 * PB_HIDDEN * 4
    lea     rdi, [rel pb_elem_silu_slice]
    mov     rsi, [rsp + 40]
    call    tp_run_tokens

    ; down projection, one batch kernel call
    mov     rdi, pb_gate
    mov     rsi, [rsp + 40]
    mov     rdx, [rbp + CTX_HIDDEN_DIM]
    mov     rcx, 2 * PB_HIDDEN * 4
    call    pb_quantize_batch
    lea     rdi, [pb_xb]
    mov     rsi, PB_DIM * 4
    mov     rdx, [rsp + 40]
    call    pb_fill_out_ptrs
    mov     rdi, [rsp + 96]
    lea     rsi, [pb_xq_ptr]
    lea     rdx, [pb_xs_ptr]
    lea     rcx, [pb_out_ptr]
    mov     r8, [rbp + CTX_DIM]
    mov     r9, [rbp + CTX_HIDDEN_DIM]
    mov     r10, [rsp + 40]
    call    tp_matmul_q8_0_batch

    lea     rax, [pb_x]
    mov     [rel pb_elem_a], rax
    lea     rax, [pb_xb]
    mov     [rel pb_elem_b], rax
    mov     rax, [rbp + CTX_DIM]
    mov     [rel pb_elem_n], rax
    mov     qword [rel pb_elem_stride], PB_DIM * 4
    lea     rdi, [rel pb_elem_vecadd_slice]
    mov     rsi, [rsp + 40]
    call    tp_run_tokens

    ; optional hidden-state dump for all tokens in this chunk
    mov     edi, [rel g_dbg_fd]
    test    edi, edi
    jle     .no_dbg_dump
    xor     r12d, r12d
.dbg_lp:
    cmp     r12, [rsp + 40]
    jae     .no_dbg_dump
    mov     rsi, r12
    imul    rsi, PB_DIM * 4
    lea     rsi, [pb_x + rsi]
    mov     rdx, [rbp + CTX_DIM]
    shl     rdx, 2
    mov     edi, [rel g_dbg_fd]
    call    sys_write_all
    inc     r12
    jmp     .dbg_lp
.no_dbg_dump:
    inc     qword [rsp + 48]
    jmp     .layer_lp
.layers_done:

    mov     rax, [rsp + 40]
    add     [rsp + 32], rax
    jmp     .chunk_lp

.chunks_done:
    ; final norm + LM head for the last prompt token only
    mov     r12, [rsp + 168]
    mov     rdi, [rbp + CTX_BUF_XB]
    mov     rsi, r12
    imul    rsi, PB_DIM * 4
    lea     rsi, [pb_x + rsi]
    mov     rdx, [rbp + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbp + CTX_DIM]
    vmovss  xmm0, [rbp + CTX_RMS_EPS]
    call    rmsnorm_avx2

    mov     rdi, [rbp + CTX_EMB_PTR]
    mov     rsi, [rbp + CTX_BUF_XB]
    mov     rdx, [rbp + CTX_BUF_LOGITS]
    mov     rcx, [rbp + CTX_VOCAB_SIZE]
    mov     r8,  [rbp + CTX_DIM]
    call    tp_matmul_q8_0

    ; restore decode pointers
    mov     rax, [rsp + 136]
    mov     [rbp + CTX_BUF_Q], rax
    mov     rax, [rsp + 144]
    mov     [rbp + CTX_BUF_K], rax
    mov     rax, [rsp + 152]
    mov     [rbp + CTX_BUF_V], rax
    mov     rax, [rsp + 160]
    mov     [rbp + CTX_BUF_ATT_OUT], rax
    xor     eax, eax
    jmp     .ret

.unsupported:
    mov     eax, 1
.ret:
    add     rsp, 200
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif
%else
transformer_prepare_prefill:
    ret
transformer_prefill_batch:
    mov     eax, 1
    ret
%endif

section .rodata
align 4
pb_one: dd 1.0
pb_one8: db 1
pb_one16: dw 1

section .bss
alignb 64
pb_x:     resb PB_MAX * PB_DIM * 4
pb_xb:    resb PB_MAX * PB_DIM * 4
pb_att:   resb PB_MAX * PB_QDIM * 4
pb_qkv:   resb PB_MAX * PB_QKV * 4
pb_gate:  resb PB_MAX * 2 * PB_HIDDEN * 4
pb_xq:    resb PB_MAX * 4096
pb_u8:    resb PB_MAX * 4096
pb_xs:    resb PB_MAX * 512
pb_xq_ptr: resq PB_MAX
pb_u8_ptr: resq PB_MAX
pb_xs_ptr: resq PB_MAX
pb_out_ptr: resq PB_MAX
pb_attn_q_ptrs: resq PB_MAX
pb_attn_out_ptrs: resq PB_MAX
pb_attn_pos: resq PB_MAX
pb_u7_ready: resd 1
alignb 8
pb_elem_a:      resq 1
pb_elem_b:      resq 1
pb_elem_w:      resq 1
pb_elem_n:      resq 1
pb_elem_stride: resq 1
pb_elem_eps:    resd 1
alignb 8
pb_attn_blk:    resq 1
pb_attn_layer:  resq 1
pb_attn_start:  resq 1
