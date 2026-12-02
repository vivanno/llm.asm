; ============================================================================
; attn_batch.asm — one explicit GQA head job for the batched prefill path.
; The math calls are the same dot/softmax/saxpy sequence as gqa_attn_range,
; so parallelising over (token, head) items stays bit-identical.
; ============================================================================
bits 64
default rel

%include "constants.inc"

extern g_ctx
extern dot_f32_avx2
extern softmax_avx2
extern saxpy_f32_avx2

section .text
global gqa_attn_head_desc

; void gqa_attn_head_desc(const uint64 *desc)
; desc: [0]=q_head [8]=out_head [16]=layer_kv_base [24]=pos
;       [32]=packed (gqa_ratio<<32 | att_scale_bits)
;       [40]=head [48]=scores scratch
gqa_attn_head_desc:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72
    ; [0] layer_kv_base [8] pos [16] scale [20] gqa_ratio
    ; [24] head [32] scores [40] q_head [48] out_head [56] v_base
    mov     rax, [rdi + 16]
    mov     [rsp + 0], rax
    mov     rax, [rdi + 24]
    mov     [rsp + 8], rax
    mov     eax, [rdi + 32]
    mov     [rsp + 16], eax
    mov     eax, [rdi + 36]
    mov     [rsp + 20], eax
    mov     rax, [rdi + 40]
    mov     [rsp + 24], rax
    mov     rax, [rdi + 48]
    mov     [rsp + 32], rax
    mov     rax, [rdi + 0]
    mov     [rsp + 40], rax
    mov     rax, [rdi + 8]
    mov     [rsp + 48], rax

    lea     rbx, [rel g_ctx]
    mov     r12, [rbx + CTX_HEAD_DIM]
    shl     r12, 2                      ; head_bytes
    mov     r13, [rbx + CTX_MAX_SEQ]
    imul    r13, r12                    ; kv_head_stride

    mov     eax, [rsp + 24]
    xor     edx, edx
    div     dword [rsp + 20]            ; kv_h = head / gqa_ratio
    imul    rax, r13
    add     rax, [rsp + 0]
    mov     r14, [rbx + CTX_BUF_K_CACHE]
    add     r14, rax                    ; k base
    mov     r15, [rbx + CTX_BUF_V_CACHE]
    add     r15, rax
    mov     [rsp + 56], r15             ; v base

    mov     r15, [rsp + 32]             ; scores
    xor     ebp, ebp
.score_lp:
    cmp     rbp, [rsp + 8]
    ja      .scores_done
    mov     rdi, [rsp + 40]
    mov     rsi, r14
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    dot_f32_avx2
    vmulss  xmm0, xmm0, [rsp + 16]
    vmovss  [r15 + rbp*4], xmm0
    add     r14, r12
    inc     rbp
    jmp     .score_lp
.scores_done:
    mov     rdi, r15
    mov     rsi, [rsp + 8]
    inc     rsi
    call    softmax_avx2

    ; Zero this head's output.
    mov     rdi, [rsp + 48]
    mov     rcx, r12
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
.zero_lp:
    cmp     rax, rcx
    jae     .value_lp
    vmovups [rdi + rax], ymm0
    add     rax, 32
    jmp     .zero_lp

.value_lp:
    mov     r14, [rsp + 56]
    xor     ebp, ebp
.val_lp:
    cmp     rbp, [rsp + 8]
    ja      .done
    vmovss  xmm0, [r15 + rbp*4]
    mov     rdi, [rsp + 48]
    mov     rsi, r14
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    saxpy_f32_avx2
    add     r14, r12
    inc     rbp
    jmp     .val_lp
.done:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
