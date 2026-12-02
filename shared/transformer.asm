; ============================================================================
%ifdef QWEN35
; transformer.asm: Qwen3 / Qwen3.5 Transformer Forward Pass & Model Loader
%else
; transformer.asm — Full Qwen3-0.6B Transformer Forward Pass & Model Loader
%endif
;
%ifdef QWEN35
; Qwen3.5 (hybrid) additions, all selected by the .asmbin v3 header / per-layer descriptor:
;   - layer type 1 = Gated DeltaNet (deltanet_layer), full-attn layers with output gate and partial RoPE
;   - KV cache only for full-attention layers; DeltaNet S + conv state zeroed when pos == 0
;   - optional per-layer debug taps (CTX_TAP_FN)
;
; Qwen3 architecture (all-full-attention path, unchanged math):
%else
; Implements exact Qwen3 architecture:
%endif
;   - Q8_0 tied embeddings + LM head
;   - 28 layers: RMSNorm -> Q/K/V (shared Q8_0 activation quant) -> per-head
;     QK-Norm -> split-half NeoX RoPE -> KV-cache -> GQA Attention (16Q/8KV)
;     -> O-proj + residual -> RMSNorm -> SwiGLU MLP + residual
;   - Final RMSNorm -> tied LM head logits
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "isa.inc"
%ifndef SSE2
%define SSE2 0
%endif
%if SSE2
%include "sse2_compat.inc"
%endif

%ifndef FAST_Q8
%define FAST_Q8 1
%endif
%ifndef AVX1
%define AVX1 0
%endif

; Batched prefill needs the AVX2 INT8 kernels of matmul.asm (FAST_Q8=1, not SSE2=1)
; and Qwen3 layers (QWEN35: descriptor-table layers, recurrent DeltaNet: per token)
%if FAST_Q8 && SSE2 == 0
%define PREFILL_BATCHED 1
%else
%define PREFILL_BATCHED 0
%endif
%if PREFILL_BATCHED && !AVX1
%ifdef QWEN35
%define HAVE_ATTN_BATCH 0
%else
%define HAVE_ATTN_BATCH 1
%endif
%else
%define HAVE_ATTN_BATCH 0
%endif

%ifndef BARE_METAL
extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
%endif
extern sys_mmap_anon
extern sys_munmap

extern init_rope_freqs
extern compute_rope_cs
extern rope_apply_avx2
extern rmsnorm_avx2
extern softmax_avx2
extern silu_mul_avx2
extern vec_add_avx2
%ifdef QWEN35
extern sigmoid_mul_avx2
extern scale_f32_avx2
extern conv4_step_avx2
extern deltanet_head_avx2
extern exp_f64
extern log_f64
%endif

extern matmul_set_fp16
extern dequant_row_q8_0
%ifndef QWEN35
%if FAST_Q8 && !SSE2
extern matmul_set_wq4
%if !AVX1
extern dequant_row_q4_0
%endif
%endif
%endif
extern dot_f32_avx2
extern saxpy_f32_avx2

extern tp_matmul_q8_0
%ifdef QWEN35
%ifdef BARE_METAL
extern tp_deltanet
%endif
%endif
%if PREFILL_BATCHED
extern quantize_x_q8_0_to
extern tp_run_tokens
extern q8b_xq
extern q8b_xs
extern q8b_n
extern q8b_out_stride
%endif
%if FAST_Q8
extern tp_gqa_attn
%endif
%if HAVE_ATTN_BATCH
extern gqa_attn_head_desc
%endif

section .text

global g_ctx
global g_model_err
global model_init
global model_free
global transformer_forward
%ifdef QWEN35
global deltanet_heads_range
%endif
%if PREFILL_BATCHED
global transformer_forward_batch
%endif
global transformer_prefill
global g_prefill_batch
%if FAST_Q8
global gqa_attn_range
%endif

; Select the weight type (Q4_0 / Q8_0) of the next layer matmul from CTX_Q4_LAYERS
%macro SET_WQ4 1
%ifndef QWEN35
%if FAST_Q8 && !SSE2
    xor     edi, edi                    ; 0 = Q8_0
    test    dword [rbx + CTX_Q4_LAYERS], %1
    jz      %%set
    mov     edi, [rbx + CTX_Q4_TYPE]    ; 1 = Q4_0, 2 = Q4_K
%%set:
    call    matmul_set_wq4
%endif
%endif
%endmacro

; %1 = dst (not rcx/rdx) = row_stride(K = %2) for projection group %3 (Q4C_*)
; Clobbers rcx, rdx. Needs rbx = g_ctx.
%macro ROW_STRIDE 3
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     %1, %2
    mov     rdx, %1
    shr     rdx, cl
    xor     ecx, ecx
    test    dword [rbx + CTX_Q4_LAYERS], %3
    setnz   cl
    shr     %1, cl
    add     %1, rdx
%endmacro

; Helper macro: align reg up to 64 bytes
%macro ALIGN64 1
    add     %1, 63
    and     %1, -64
%endmacro

%ifdef QWEN35
; Debug tap: if CTX_TAP_FN != 0 call it as tap(layer=%1 (-1 embed, -2 final norm), pos, buf_x, dim, token)
%macro TAP_CALL 1
    cmp     qword [rbx + CTX_TAP_FN], 0
    je      %%skip
    mov     rdi, %1
    mov     rsi, [rsp + 0]
    mov     rdx, [rbx + CTX_BUF_X]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rsp + 128]
    call    [rbx + CTX_TAP_FN]
%%skip:
%endmacro

; ctx[%2] = header[%1] if non-zero else the legacy Qwen3 constant %3
%macro LOAD_TOK 3
    mov     eax, [r15 + %1]
    test    eax, eax
    jnz     %%ok
    mov     eax, %3
%%ok:
    mov     [rbx + %2], rax
%endmacro

%endif
%ifndef QWEN35
; LAYER_PTRS: rax = layer index l -> the 11 tensor pointers of layer l at
; [rsp + 24 .. rsp + 104] (layout of export_weights.py). rbx = &g_ctx.
; Clobbers rax, rcx, rdx, r12, r13. Shared by the 1-token and batched forward.
%macro LAYER_PTRS 0
    ; Compute all 11 tensor pointers for layer l (matching export_weights.py layout)
    imul    rax, [rbx + CTX_LAYER_STRIDE]
    add     rax, [rbx + CTX_LAYERS_PTR]

    mov     [rsp + 24], rax             ; in_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 32], rax             ; q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 40], rax             ; k_norm
    add     rax, rcx
    mov     [rsp + 48], rax             ; post_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    ; row_stride(K) = (K >> q4) + (K >> scale_shift)
    ;   [scale_shift 3 for v1 fp32, 4 for fp16; q4 = 1 if that projection group is Q4_0]
    ROW_STRIDE r12, [rbx + CTX_DIM], Q4C_QKV   ; 1152 v1 / 1088 v2 / 576 Q4_0 (0.6B)

    ALIGN64 rax
    mov     [rsp + 56], rax             ; q_proj [q_dim, dim]
    mov     rcx, [rbx + CTX_Q_DIM]
    imul    rcx, r12
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 64], rax             ; k_proj [kv_dim, dim]
    mov     rcx, [rbx + CTX_KV_DIM]
    imul    rcx, r12
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 72], rax             ; v_proj [kv_dim, dim]
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 80], rax             ; o_proj [dim, q_dim]
    ROW_STRIDE r13, [rbx + CTX_Q_DIM], Q4C_O   ; 2304 v1 / 2176 v2 / 1152 Q4_0
    imul    r13, [rbx + CTX_DIM]
    add     rax, r13

    ALIGN64 rax
    mov     [rsp + 88], rax             ; gate_proj [hidden_dim, dim]
    ROW_STRIDE r12, [rbx + CTX_DIM], Q4C_GU
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    imul    rcx, r12
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 96], rax             ; up_proj [hidden_dim, dim]
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 104], rax            ; down_proj [dim, hidden_dim]
%endmacro
%endif

; ----------------------------------------------------------------------------
; Linux:      int64 model_init(const char *path, uint64 max_seq_override)
; Bare-Metal: int64 model_init(const void *base, uint64 size, uint64 max_seq_override)
; Returns 0 on success, negative error code on failure.
; ----------------------------------------------------------------------------
model_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, STAT_SIZE + 8          ; 6 pushes (48) + 152 + 8(ret) = 208 (16B aligned)

    lea     rbx, [rel g_ctx]
%ifdef BARE_METAL
    mov     r15, rdi                    ; base ptr in physical RAM
    mov     r14, rsi                    ; size
    mov     r12, rdx                    ; max_seq_override
%else
    mov     r12, rsi                    ; max_seq_override

    ; Open .asmbin read-only
    call    sys_openat_ro
    test    rax, rax
    js      .err
    mov     r13, rax                    ; fd

    ; fstat to get file size
    mov     rdi, r13
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .err_close
    mov     r14, [rsp + STAT_ST_SIZE]   ; file size

    ; mmap entire .asmbin read-only
    mov     rdi, r14
    mov     rsi, r13
    call    sys_mmap_file
    mov     r15, rax                    ; mmap_base

    ; Close fd (mmap keeps mapping alive)
    mov     rdi, r13
    call    sys_close

    test    r15, r15
    js      .err_mmap
%endif

    ; The whole fixed header must be there before any field is read
%ifdef QWEN35
    lea     rax, [rel me_short3]
    cmp     r14, ASMBIN_V3_HEADER_BYTES
%else
    lea     rax, [rel me_short]
    cmp     r14, ASMBIN_HEADER_BYTES
%endif
    jb      .err_shape

%ifdef QWEN35
    ; Verify header magic and version (v3 only; fp16 vs fp32 scales from HDR_FLAGS)
%else
    ; Verify header magic and version:
    ;   v1 = Q8_0 + fp32 scales, v2 = Q8_0 + fp16 scales,
    ;   v4 = v2 + Q4_0 / Q4_K tensors (HDR_FLAG_Q4_*; FAST_Q8=1, AVX1=0, SSE2=0 only).
    ;   v3 is reserved for Qwen3.5 hybrid and is rejected here.
%endif
    cmp     dword [r15 + HDR_MAGIC], ASMBIN_MAGIC
    jne     .err_bad_hdr
%ifdef QWEN35
    cmp     dword [r15 + HDR_VERSION], ASMBIN_VERSION_V3
    jne     .err_bad_hdr
%else
    xor     r8d, r8d                    ; q4_layers = 0
    xor     r9d, r9d                    ; q4_embed  = 0
    mov     dword [rbx + CTX_Q4_TYPE], 0
    mov     eax, [r15 + HDR_VERSION]
    cmp     eax, ASMBIN_VERSION
    je      .ver_ok
    cmp     eax, ASMBIN_VERSION_V2
    je      .ver_ok
%if FAST_Q8 && !AVX1 && !SSE2
    cmp     eax, ASMBIN_VERSION_V4
    jne     .err_bad_hdr
    mov     edx, [r15 + HDR_FLAGS]
    test    edx, HDR_FLAG_FP16_SCALES
    jz      .err_bad_hdr                ; Q4 always uses fp16 block scales
    test    edx, HDR_FLAG_Q4_EMBED
    setnz   r9b
    mov     r11d, 1                     ; Q4 layer type: 1 = Q4_0
    test    edx, HDR_FLAG_Q4K
    jz      .q4_type
    mov     r11d, 2                     ;                2 = Q4_K
.q4_type:
    mov     [rbx + CTX_Q4_TYPE], r11d
    test    edx, HDR_FLAG_Q4_LAYERS
    jz      .ver_ok
    mov     ecx, [r15 + HDR_Q4_MASK]    ; per-projection Q4 mask (q,k,v,o,gate,up,down)
    and     ecx, 0x7F
    jnz     .q4_mask_ok
    mov     ecx, 0x7F                   ; 0 = all seven
.q4_mask_ok:
    mov     r10d, ecx
    and     r10d, 0x07                  ; q|k|v run as one fused matmul: all or none
    jz      .q4_o
    cmp     r10d, 0x07
    jne     .err_bad_hdr
    or      r8d, Q4C_QKV
.q4_o:
    test    ecx, 0x08
    jz      .q4_gu
    or      r8d, Q4C_O
.q4_gu:
    mov     r10d, ecx
    and     r10d, 0x30                  ; gate|up fused as well
    jz      .q4_down
    cmp     r10d, 0x30
    jne     .err_bad_hdr
    or      r8d, Q4C_GU
.q4_down:
    test    ecx, 0x40
    jz      .ver_ok
    or      r8d, Q4C_DOWN
%else
    jmp     .err_bad_hdr                ; AVX1 / SSE2 / FAST_Q8=0 have no Q4 kernel
%endif
.ver_ok:
    mov     [rbx + CTX_Q4_LAYERS], r8d
    ; CTX_Q4_EMBED only applies when the head is tied (untied head is Q8_0)
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_TIED_EMB
    jnz     .q4e_store
    xor     r9d, r9d
.q4e_store:
    mov     [rbx + CTX_Q4_EMBED], r9d
%endif
    ; Shape / layout checks
    mov     rdi, r15
    mov     rsi, r14
    call    model_check
    test    rax, rax
    jnz     .err_shape
%ifndef QWEN35
    mov     eax, [r15 + HDR_VERSION]
%endif
    xor     ecx, ecx
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_FP16_SCALES
    setnz   cl
%ifndef QWEN35
    cmp     eax, ASMBIN_VERSION_V2
    jb      .store_scale_mode
    mov     ecx, 1
.store_scale_mode:
%endif
    mov     [rbx + CTX_FP16_SCALES], ecx
    mov     edx, 3
    add     edx, ecx                    ; 3 for fp32 (K>>3), 4 for fp16 (K>>4)
    mov     [rbx + CTX_SCALE_SHIFT], edx
    mov     edi, ecx
    call    matmul_set_fp16
%ifndef QWEN35
%if FAST_Q8 && !SSE2
    xor     edi, edi
    call    matmul_set_wq4              ; until transformer_forward selects per tensor
%endif
%endif

    mov     [rbx + CTX_MMAP_BASE], r15
    mov     [rbx + CTX_MMAP_SIZE], r14

    ; Load scalar dimensions from header
    mov     eax, [r15 + HDR_DIM]
    mov     [rbx + CTX_DIM], rax
    mov     eax, [r15 + HDR_HIDDEN_DIM]
    mov     [rbx + CTX_HIDDEN_DIM], rax
    mov     eax, [r15 + HDR_N_LAYERS]
    mov     [rbx + CTX_N_LAYERS], rax
    mov     eax, [r15 + HDR_N_HEADS]
    mov     [rbx + CTX_N_HEADS], rax
    mov     eax, [r15 + HDR_N_KV_HEADS]
    mov     [rbx + CTX_N_KV_HEADS], rax
    mov     eax, [r15 + HDR_HEAD_DIM]
    mov     [rbx + CTX_HEAD_DIM], rax

    ; q_dim = n_heads * head_dim; kv_dim = n_kv_heads * head_dim
    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_Q_DIM], rax
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_KV_DIM], rax

    mov     eax, [r15 + HDR_VOCAB_SIZE]
    mov     [rbx + CTX_VOCAB_SIZE], rax
    mov     eax, [r15 + HDR_MAX_SEQ_LEN]
    test    r12, r12
    jz      .use_hdr_seq
    cmp     r12, rax
    ja      .use_hdr_seq
    mov     rax, r12
.use_hdr_seq:
    mov     [rbx + CTX_MAX_SEQ], rax

%ifndef QWEN35
    mov     rax, [r15 + HDR_LAYER_STRIDE]
    mov     [rbx + CTX_LAYER_STRIDE], rax
%endif
    mov     eax, [r15 + HDR_HT_MASK]
    mov     [rbx + CTX_HT_MASK], rax
    mov     eax, [r15 + HDR_EOS_1]
    mov     [rbx + CTX_EOS_1], rax
    mov     eax, [r15 + HDR_EOS_2]
    mov     [rbx + CTX_EOS_2], rax
    mov     eax, [r15 + HDR_RMS_EPS]
    mov     [rbx + CTX_RMS_EPS], eax
    mov     eax, [r15 + HDR_ROPE_THETA]
    mov     [rbx + CTX_ROPE_THETA], eax
%ifdef QWEN35

    ; Qwen3.5 header extras (0 in Qwen3 files -> legacy defaults)
    mov     eax, [r15 + HDR_ROT_DIM]
    test    eax, eax
    jnz     .rot_ok
    mov     eax, [r15 + HDR_HEAD_DIM]
.rot_ok:
    mov     [rbx + CTX_ROT_DIM], rax
    mov     eax, [r15 + HDR_FLAGS2]
    mov     [rbx + CTX_FLAGS2], rax
    xor     eax, eax
    test    dword [r15 + HDR_FLAGS2], HDR_FLAG2_ATTN_OUT_GATE
    jz      .no_gate_dim
    mov     rax, [rbx + CTX_Q_DIM]
.no_gate_dim:
    mov     [rbx + CTX_GATE_DIM], rax
    mov     eax, [r15 + HDR_N_LIN_V_HEADS]
    mov     [rbx + CTX_LIN_HEADS], rax
    mov     ecx, [r15 + HDR_LIN_V_DIM]
    mov     [rbx + CTX_LIN_DIM], rcx
    imul    rax, rcx
    mov     [rbx + CTX_VAL_DIM], rax            ; Hv * Dv
    mov     edx, [r15 + HDR_N_LIN_K_HEADS]
    imul    edx, [r15 + HDR_LIN_K_DIM]          ; Hk * Dk
    lea     rdx, [rax + rdx*2]
    mov     [rbx + CTX_CONV_DIM], rdx           ; 2*Hk*Dk + Hv*Dv
    mov     eax, [r15 + HDR_ARGMAX_LIMIT]
    test    eax, eax
    jnz     .samp_ok
    mov     eax, [r15 + HDR_VOCAB_SIZE]
.samp_ok:
    mov     [rbx + CTX_SAMPLE_N], rax
    xor     eax, eax
    cmp     dword [r15 + HDR_TOK_IM_START], 0
    setnz   al
    mov     [rbx + CTX_TPL_THINK_NL], rax
    LOAD_TOK HDR_TOK_IM_START,    CTX_TOK_IM_START,    TOK_IM_START
    LOAD_TOK HDR_TOK_IM_END,      CTX_TOK_IM_END,      TOK_IM_END
    LOAD_TOK HDR_TOK_THINK_START, CTX_TOK_THINK_START, TOK_THINK_START
    LOAD_TOK HDR_TOK_THINK_END,   CTX_TOK_THINK_END,   TOK_THINK_END
    LOAD_TOK HDR_TOK_USER,        CTX_TOK_USER,        TOK_USER
    LOAD_TOK HDR_TOK_ASSISTANT,   CTX_TOK_ASSISTANT,   TOK_ASSISTANT
    LOAD_TOK HDR_TOK_NL,          CTX_TOK_NL,          TOK_NL
    LOAD_TOK HDR_TOK_NL2,         CTX_TOK_NL2,         TOK_NL2
%endif

    ; Resolve pointers into mmap'd .asmbin
    mov     rax, [r15 + HDR_OFF_TOKENIZER]
    add     rax, r15                    ; tok_base
    mov     rcx, [rax + TOKH_OFF_B2T]
    add     rcx, rax
    mov     [rbx + CTX_B2T_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_OFFSETS]
    add     rcx, rax
    mov     [rbx + CTX_TOK_OFFS_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_BYTES]
    add     rcx, rax
    mov     [rbx + CTX_TOK_BYTES_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_HT]
    add     rcx, rax
    mov     [rbx + CTX_HT_PTR], rcx

    mov     rax, [r15 + HDR_OFF_EMBED]
    add     rax, r15
    mov     [rbx + CTX_EMB_PTR], rax
%ifdef QWEN35
    mov     rax, [r15 + HDR_OFF_LAYER_TABLE]
%else
    mov     rax, [r15 + HDR_OFF_LAYERS]
%endif
    add     rax, r15
%ifdef QWEN35
    mov     [rbx + CTX_LAYER_TABLE], rax
%else
    mov     [rbx + CTX_LAYERS_PTR], rax
%endif
    mov     rax, [r15 + HDR_OFF_FINAL_NORM]
    add     rax, r15
    mov     [rbx + CTX_FINAL_NORM_PTR], rax

    ; LM head: embed_tokens when tied, else the untied lm_head at header
    ; off_lm_head (alignment and bounds already checked by model_check).
    mov     rax, [rbx + CTX_EMB_PTR]
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_TIED_EMB
    jnz     .lmh_set
    mov     rax, [r15 + HDR_OFF_LM_HEAD]
    add     rax, r15                    ; absolute 64-bit pointer
.lmh_set:
    mov     [rbx + CTX_LMHEAD_PTR], rax

%ifdef QWEN35
    ; Count full-attention / DeltaNet layers (model_check accepted every type and the DeltaNet shape)
    mov     rcx, [rbx + CTX_N_LAYERS]
    mov     rdx, [rbx + CTX_LAYER_TABLE]
    xor     r12d, r12d                  ; n_full
    xor     r13d, r13d                  ; n_lin
.type_chk_lp:
    test    rcx, rcx
    jz      .type_chk_done
    mov     eax, [rdx + DESC_TYPE]
    cmp     eax, LAYER_TYPE_FULL_ATTN
    jne     .t_not_full
    inc     r12
    jmp     .t_next
.t_not_full:
    inc     r13
.t_next:
    add     rdx, DESC_STRIDE
    dec     rcx
    jmp     .type_chk_lp
.type_chk_done:
    mov     [rbx + CTX_N_FULL], r12
    mov     [rbx + CTX_N_LIN], r13

%endif
    ; Compute single anonymous mmap arena size for all activation buffers + KV cache
    ; No sum or product below can wrap: model_check bounds dim, hidden_dim, q_dim
    ; and kv_dim by MODEL_MAX_K (2^14) and n_layers by 255, and vocab_size and
    ; max_seq are 32-bit, so the largest term (one KV cache) is below 2^56 bytes.
    ; An arena the machine cannot provide fails in sys_mmap_anon (-4).
    ; First pass: compute exact aligned offsets (stored temporarily as relative offsets!)
    xor     rbp, rbp                    ; running offset = 0

    %macro ALLOC_BUF 2
        ALIGN64 rbp
        mov     [rbx + %1], rbp
        add     rbp, %2
    %endmacro

    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2                      ; dim * 4
    ALLOC_BUF CTX_BUF_X, rax
    ALLOC_BUF CTX_BUF_XB, rax

%ifdef QWEN35
    ; One projection region, contiguous so each layer's projections run as ONE fused matmul:
    ;   full attn: [q | k | v | gate]    DeltaNet: [qkv | z]   (sized for the larger)
%else
    ; Place buf_q, buf_k, buf_v CONTIGUOUSLY so Q+K+V execute in ONE fused matmul!
%endif
    mov     rax, [rbx + CTX_Q_DIM]
%ifdef QWEN35
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_GATE_DIM]
    mov     rcx, [rbx + CTX_CONV_DIM]
    add     rcx, [rbx + CTX_VAL_DIM]
    cmp     rax, rcx
    jae     .proj_sz
    mov     rax, rcx
.proj_sz:
    shl     rax, 2
%else
    shl     rax, 2                      ; q_dim * 4
%endif
    ALLOC_BUF CTX_BUF_Q, rax
%ifdef QWEN35
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    add     rax, [rbx + CTX_BUF_Q]
    mov     [rbx + CTX_BUF_K], rax      ; (still an arena-relative offset here)
%endif
    mov     rax, [rbx + CTX_KV_DIM]
%ifdef QWEN35
    shl     rax, 2
    add     rax, [rbx + CTX_BUF_K]
    mov     [rbx + CTX_BUF_V], rax
%else
    shl     rax, 2                      ; kv_dim * 4
    ALLOC_BUF CTX_BUF_K, rax
    ALLOC_BUF CTX_BUF_V, rax
%endif

    mov     rax, [rbx + CTX_Q_DIM]
%ifdef QWEN35
    cmp     rax, [rbx + CTX_VAL_DIM]
    jae     .att_out_sz
    mov     rax, [rbx + CTX_VAL_DIM]
.att_out_sz:
    shl     rax, 2                      ; max(q_dim, Hv*Dv) * 4
%else
    shl     rax, 2                      ; q_dim * 4
%endif
    ALLOC_BUF CTX_BUF_ATT_OUT, rax

    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 2                      ; n_heads * max_seq * 4 (private per-head scores)
    ALLOC_BUF CTX_BUF_ATT_SCR, rax

    ; Place buf_gate and buf_up CONTIGUOUSLY so gate+up execute in ONE fused matmul!
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 2                      ; hidden_dim * 4
    ALLOC_BUF CTX_BUF_GATE, rax
    ALLOC_BUF CTX_BUF_UP, rax

    mov     rax, [rbx + CTX_VOCAB_SIZE]
    shl     rax, 2                      ; vocab_size * 4
    ALLOC_BUF CTX_BUF_LOGITS, rax
    ALLOC_BUF CTX_BUF_PROBS, rax

    ; Activation Q8_0 buffers (max K = max(dim, q_dim, hidden_dim) <= hidden_dim + 4096)
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    cmp     rax, [rbx + CTX_Q_DIM]
    jae     .kmax_ok
    mov     rax, [rbx + CTX_Q_DIM]
.kmax_ok:
    ALLOC_BUF CTX_BUF_XQ, rax           ; max_K int8
    mov     rcx, rax
    shr     rcx, 3                      ; (max_K / 32) * 4
    ALLOC_BUF CTX_BUF_XS, rcx

    ; RoPE buffers: inv_freq (head_dim/2 * 8), cos (head_dim/2 * 4), sin (head_dim/2 * 4)
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2                      ; (head_dim/2) * 8 = head_dim * 4
    ALLOC_BUF CTX_BUF_INV_FREQ, rax
    shr     rax, 1                      ; (head_dim/2) * 4
    ALLOC_BUF CTX_BUF_COS, rax
    ALLOC_BUF CTX_BUF_SIN, rax

    ; Prompt & gen token buffers
    ALLOC_BUF CTX_BUF_PROMPT, MAX_PROMPT_TOKENS * 4
    ALLOC_BUF CTX_BUF_GEN,    MAX_GEN_TOKENS * 4

%ifdef QWEN35
    ; KV-cache (full-attention layers only): each is n_full * max_seq * kv_dim * 4 bytes
    mov     rax, [rbx + CTX_N_FULL]
%else
    ; KV-cache: each is n_layers * max_seq * kv_dim * 4 bytes
    mov     rax, [rbx + CTX_N_LAYERS]
%endif
    imul    rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    ALLOC_BUF CTX_BUF_K_CACHE, rax
    ALLOC_BUF CTX_BUF_V_CACHE, rax

%ifdef QWEN35
    ; DeltaNet recurrent state S [n_lin][Hv][128][128] f32 + conv state [n_lin][3][conv_dim] f32,
    ; adjacent so ONE memset at pos == 0 clears both
    mov     rax, [rbx + CTX_LIN_HEADS]
    shl     rax, 16                     ; Hv * 128*128*4
    imul    rax, [rbx + CTX_N_LIN]
    ALLOC_BUF CTX_BUF_DN_STATE, rax
    mov     rax, [rbx + CTX_CONV_DIM]
    imul    rax, [rbx + CTX_N_LIN]
    imul    rax, 12                     ; 3 rows * 4 B
    ALLOC_BUF CTX_BUF_DN_CONV, rax
%endif
    ALIGN64 rbp
%ifdef QWEN35
    mov     rax, rbp
    sub     rax, [rbx + CTX_BUF_DN_STATE]
    mov     [rbx + CTX_DN_ZERO_BYTES], rax
    mov     eax, 1024
    ALLOC_BUF CTX_BUF_MISC, rax
    mov     rax, [rbx + CTX_CONV_DIM]
    shl     rax, 2
    ALLOC_BUF CTX_BUF_ONES, rax

    ALIGN64 rbp
%endif
    mov     [rbx + CTX_ARENA_SIZE], rbp

    ; Allocate arena via anonymous mmap
    mov     rdi, rbp
    call    sys_mmap_anon
    test    rax, rax
    js      .err_arena
    mov     [rbx + CTX_ARENA_BASE], rax

    ; Relocate all 20 CTX_BUF_* offsets -> absolute pointers
    lea     rcx, [rbx + CTX_BUF_X]
    mov     edx, 20
.reloc_lp:
    add     [rcx], rax
    add     rcx, 8
    dec     edx
    jnz     .reloc_lp
%ifdef QWEN35
    lea     rcx, [rbx + CTX_BUF_DN_STATE]
    mov     edx, CTX_N_RELOC2
.reloc2_lp:
    add     [rcx], rax
    add     rcx, 8
    dec     edx
    jnz     .reloc2_lp
%endif

%ifdef QWEN35
    ; ones[conv_dim] = 1.0f (silu(x) == silu_mul(x, ones))
    cld
    mov     rdi, [rbx + CTX_BUF_ONES]
    mov     rcx, [rbx + CTX_CONV_DIM]
    mov     eax, 0x3F800000
    rep stosd

    ; Precompute exact FP64 RoPE inverse frequencies (over the rotary dims only)
%else
    ; Precompute exact FP64 RoPE inverse frequencies
%endif
    mov     rdi, [rbx + CTX_BUF_INV_FREQ]
%ifdef QWEN35
    mov     rsi, [rbx + CTX_ROT_DIM]
%else
    mov     rsi, [rbx + CTX_HEAD_DIM]
%endif
    vmovss  xmm0, [rbx + CTX_ROPE_THETA]
    call    init_rope_freqs

%if PREFILL_BATCHED
    ; Batched-prefill activation buffers (PREFILL_BATCH_MAX tokens), separate
    ; allocation; on failure CTX_BB_X stays 0 and prefill runs per token.
    mov     qword [rbx + CTX_BB_X], 0
    mov     rdi, [rbx + CTX_DIM]
    shl     rdi, 3                      ; 2 x dim x 4 (X, XB)

    ; Projection slot: Qwen3 q|k|v; Qwen3.5 max(full q|k|v|gate, DeltaNet qkv|z)
%ifdef QWEN35
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_GATE_DIM]
    mov     rcx, [rbx + CTX_CONV_DIM]
    add     rcx, [rbx + CTX_VAL_DIM]
    cmp     rax, rcx
    cmovb   rax, rcx
%else
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
%endif
    shl     rax, 2
    add     rdi, rax

    ; Attention / DeltaNet output slot
%ifdef QWEN35
    mov     rax, [rbx + CTX_Q_DIM]
    cmp     rax, [rbx + CTX_VAL_DIM]
    cmovb   rax, [rbx + CTX_VAL_DIM]
%else
    mov     rax, [rbx + CTX_Q_DIM]
%endif
    shl     rax, 2
    add     rdi, rax                    ; + max(q, Hv*Dv) x 4
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3
    add     rdi, rax                    ; + 2 x hidden x 4
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    add     rdi, rax                    ; + cos + sin: 2 x (head_dim / 2) x 4
    imul    rdi, rdi, PREFILL_BATCH_MAX
    call    sys_mmap_anon
    test    rax, rax
    js      .bb_skip
    mov     [rbx + CTX_BB_X], rax
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rbx + CTX_BB_XB], rax
    add     rax, rcx
    mov     [rbx + CTX_BB_QKV], rax

%ifdef QWEN35
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_GATE_DIM]
    mov     rdx, [rbx + CTX_CONV_DIM]
    add     rdx, [rbx + CTX_VAL_DIM]
    cmp     rcx, rdx
    cmovb   rcx, rdx
%else
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
%endif
    shl     rcx, 2
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rbx + CTX_BB_ATT], rax

%ifdef QWEN35
    mov     rcx, [rbx + CTX_Q_DIM]
    cmp     rcx, [rbx + CTX_VAL_DIM]
    cmovb   rcx, [rbx + CTX_VAL_DIM]
%else
    mov     rcx, [rbx + CTX_Q_DIM]
%endif
    shl     rcx, 2
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rbx + CTX_BB_GU], rax
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    shl     rcx, 3
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rbx + CTX_BB_COS], rax
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 1                      ; (head_dim / 2) * 4
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rbx + CTX_BB_SIN], rax
.bb_skip:
%endif

    xor     eax, eax                    ; success!
    jmp     .ret

.err_arena:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -4
    jmp     .ret
.err_shape:
    mov     [rel g_model_err], rax
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -5
    jmp     .ret
.err_bad_hdr:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -3
    jmp     .ret
%ifndef BARE_METAL
.err_mmap:
    mov     rax, -2
    jmp     .ret
.err_close:
    mov     rdi, r13
    call    sys_close
.err:
    mov     rax, -1
%endif
.ret:
    add     rsp, STAT_SIZE + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; const char *model_check(const void *base, uint64 size)
; rdi = mapped .asmbin (magic and version already checked), rsi = file size.
%ifdef QWEN35
; v3: instead of the uniform layer stride, the per-layer descriptor table and
; every tensor extent it references are checked, plus the v3 header fields the
; kernel uses (flags, flags2, rotary dims, token ids, DeltaNet shape).
%endif
; Returns 0 if the engine supports the header's shape and every tensor and
; tokenizer table lies inside the file, else a NUL-terminated "error: ...\n"
; line (model_init then returns -5 and main prints it). All arithmetic is
; 64-bit. Offsets and lengths read from the file are never added before they
; are checked: a length is compared with what is left after its offset.
; ----------------------------------------------------------------------------
model_check:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r14, rsi                    ; file size

    lea     rax, [rel me_trunc]
    cmp     [rdi + HDR_FILE_SIZE], r14
    ja      .mc_ret
    mov     edx, [rdi + HDR_FLAGS]
    ; Output projection. Tied: the embedding matrix is the LM head and
    ; off_lm_head must be 0. Untied: off_lm_head locates a Q8_0 [vocab, dim]
    ; lm_head with the embedding's row layout, 64-byte aligned and past the
    ; header; its extent is checked with the other tensors below.
    mov     rcx, [rdi + HDR_OFF_LM_HEAD]
    test    edx, HDR_FLAG_TIED_EMB
    jz      .mc_untied
    lea     rax, [rel me_tiedhead]
    test    rcx, rcx
    jnz     .mc_ret
    jmp     .mc_head
.mc_untied:
    lea     rax, [rel me_nohead]
    test    rcx, rcx
    jz      .mc_ret
    lea     rax, [rel me_lmhead]
    test    ecx, 63
    jnz     .mc_ret
    cmp     rcx, ASMBIN_HEADER_BYTES
    jb      .mc_ret
.mc_head:
    lea     rax, [rel me_qknorm]
    test    edx, HDR_FLAG_QK_NORM
    jz      .mc_ret
    lea     rax, [rel me_ht]
    cmp     dword [rdi + HDR_HT_MASK], MODEL_HT_MASK
    jne     .mc_ret
    ; dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim, vocab, max_seq
    lea     rax, [rel me_zero]
    xor     ecx, ecx
.mc_zero:
    cmp     dword [rdi + HDR_DIM + rcx*4], 0
    je      .mc_ret
    inc     ecx
    cmp     ecx, 8
    jb      .mc_zero

    mov     r9d, [rdi + HDR_DIM]
    mov     r10d, [rdi + HDR_HIDDEN_DIM]
    mov     r11d, [rdi + HDR_HEAD_DIM]
    mov     r12d, [rdi + HDR_N_LAYERS]
    lea     rax, [rel me_layers]
    cmp     r12, MODEL_MAX_LAYERS
    ja      .mc_ret
    lea     rax, [rel me_mul32]
    test    r9d, 31
    jnz     .mc_ret
    test    r10d, 31
    jnz     .mc_ret
    lea     rax, [rel me_hd]
    test    r11d, 31
    jnz     .mc_ret
    mov     eax, [rdi + HDR_N_HEADS]
    xor     edx, edx
    div     dword [rdi + HDR_N_KV_HEADS]
    lea     rax, [rel me_gqa]
    test    edx, edx
    jnz     .mc_ret
    mov     ebx, [rdi + HDR_N_HEADS]
    imul    rbx, r11                    ; q_dim (64-bit)
    mov     r13d, [rdi + HDR_N_KV_HEADS]
    imul    r13, r11                    ; kv_dim
    lea     rax, [rel me_maxk]
    cmp     r9, MODEL_MAX_K
    ja      .mc_ret
    cmp     r10, MODEL_MAX_K
    ja      .mc_ret
    cmp     rbx, MODEL_MAX_K
    ja      .mc_ret
    lea     rax, [rel me_vocab]
    mov     edx, [rdi + HDR_VOCAB_SIZE]
    cmp     edx, TOK_THINK_END
    jbe     .mc_ret
    cmp     [rdi + HDR_EOS_1], edx
    jae     .mc_ret
    cmp     [rdi + HDR_EOS_2], edx
    jae     .mc_ret

%ifndef QWEN35
    ; v1/v2 cannot carry Q4 flags (those would lie about row sizes). v4 must
    ; have at least one Q4 flag, fp16 scales, a valid per-projection mask at
    ; offset 120, and Q4 K multiples (64 for Q4_0, 256 for Q4_K; embed Q4 is
    ; always Q4_0). r15d holds the 7-bit mask for the layer-stride walk (0 = all Q8).
    xor     r15d, r15d
    mov     edx, [rdi + HDR_FLAGS]
    cmp     dword [rdi + HDR_VERSION], ASMBIN_VERSION_V4
    je      .mc_v4
    lea     rax, [rel me_q4flag]
    test    edx, HDR_FLAG_Q4_LAYERS | HDR_FLAG_Q4_EMBED | HDR_FLAG_Q4K
    jnz     .mc_ret
    jmp     .mc_scale
.mc_v4:
    lea     rax, [rel me_q4]
    test    edx, HDR_FLAG_FP16_SCALES
    jz      .mc_ret
    test    edx, HDR_FLAG_Q4_LAYERS | HDR_FLAG_Q4_EMBED
    jz      .mc_ret
    test    edx, HDR_FLAG_Q4K
    jz      .mc_v4mask
    test    edx, HDR_FLAG_Q4_LAYERS
    jz      .mc_ret                     ; Q4_K with no Q4 layers
.mc_v4mask:
    test    edx, HDR_FLAG_Q4_LAYERS
    jz      .mc_v4k
    mov     r15d, [rdi + HDR_Q4_MASK]
    and     r15d, 0x7F
    jnz     .mc_v4grp
    mov     r15d, 0x7F
.mc_v4grp:
    mov     ecx, r15d
    and     ecx, 0x07
    jz      .mc_v4o
    cmp     ecx, 0x07
    jne     .mc_ret
.mc_v4o:
    mov     ecx, r15d
    and     ecx, 0x30
    jz      .mc_v4k
    cmp     ecx, 0x30
    jne     .mc_ret
.mc_v4k:
    ; Q4 inner dimensions must match the block size (power-of-two, so AND)
    mov     esi, 63                     ; K % 64 == 0
    test    edx, HDR_FLAG_Q4K
    jz      .mc_v4kchk
    mov     esi, 255                    ; K % 256 == 0
.mc_v4kchk:
    test    r15d, 0x37                  ; q,k,v,gate,up share K=dim
    jz      .mc_v4ko
    test    r9d, esi
    jnz     .mc_ret
.mc_v4ko:
    test    r15d, 0x08                  ; o_proj K = q_dim
    jz      .mc_v4kd
    test    ebx, esi
    jnz     .mc_ret
.mc_v4kd:
    test    r15d, 0x40                  ; down_proj K = hidden_dim
    jz      .mc_v4ke
    test    r10d, esi
    jnz     .mc_ret
.mc_v4ke:
    test    edx, HDR_FLAG_Q4_EMBED      ; embedding Q4 is always Q4_0 (K % 64)
    jz      .mc_scale
    test    r9d, 63
    jnz     .mc_ret
    ; CTX_Q4_EMBED only applies when the head is tied; an untied head is Q8_0
    test    edx, HDR_FLAG_TIED_EMB
    jnz     .mc_scale
    lea     rax, [rel me_q4embed]
    jmp     .mc_ret
%endif

    ; scale shift: v2 or the fp16 flag -> 4, else 3 (as model_init). v4 is fp16.
.mc_scale:
    mov     ecx, 3
%ifndef QWEN35
    cmp     dword [rdi + HDR_VERSION], ASMBIN_VERSION_V2
    je      .mc_sh4
%endif
    test    dword [rdi + HDR_FLAGS], HDR_FLAG_FP16_SCALES
    jz      .mc_sh
.mc_sh4:
    mov     ecx, 4
.mc_sh:
%ifdef QWEN35
    mov     r8, r9
    shr     r8, cl
    add     r8, r9                      ; r8 = row_stride(dim)
    ; v3 header fields: no unknown flag bits
    lea     rax, [rel me_flags]
    test    dword [rdi + HDR_FLAGS], ~(HDR_FLAG_TIED_EMB | HDR_FLAG_QK_NORM | HDR_FLAG_FP16_SCALES)
    jnz     .mc_ret
    test    dword [rdi + HDR_FLAGS2], ~(HDR_FLAG2_ATTN_OUT_GATE | HDR_FLAG2_NORMS_1PW_BAKED)
    jnz     .mc_ret
    ; rotary dims: 0 (= head_dim) or a multiple of 16 up to head_dim
    lea     rax, [rel me_rot]
    mov     edx, [rdi + HDR_ROT_DIM]
    test    edx, 15
    jnz     .mc_ret
    cmp     rdx, r11
    ja      .mc_ret
    ; chat token ids (0 = built-in Qwen3 id) and the argmax limit within the vocabulary
    lea     rax, [rel me_tokid]
    mov     edx, [rdi + HDR_VOCAB_SIZE]
    cmp     [rdi + HDR_ARGMAX_LIMIT], edx
    ja      .mc_ret
    mov     esi, HDR_TOK_ENDOFTEXT
.mc_tokid:
    cmp     [rdi + rsi], edx
    jae     .mc_ret
    add     esi, 4
    cmp     esi, HDR_TOK_NL2
    jbe     .mc_tokid
    ; DeltaNet dims: all zero (then no DeltaNet layer may appear), or the one
    ; shape the kernel runs: Hk == Hv in 1..32, Dk == Dv == 128, conv kernel 4
    lea     rax, [rel me_lin]
    mov     edx, [rdi + HDR_N_LIN_K_HEADS]
    or      edx, [rdi + HDR_N_LIN_V_HEADS]
    or      edx, [rdi + HDR_LIN_K_DIM]
    or      edx, [rdi + HDR_LIN_V_DIM]
    or      edx, [rdi + HDR_CONV_K]
    jz      .mc_lin_ok
    mov     edx, [rdi + HDR_N_LIN_V_HEADS]
    cmp     edx, [rdi + HDR_N_LIN_K_HEADS]
    jne     .mc_ret
    test    edx, edx
    jz      .mc_ret
    cmp     edx, 32
    ja      .mc_ret
    cmp     dword [rdi + HDR_LIN_K_DIM], 128
    jne     .mc_ret
    cmp     dword [rdi + HDR_LIN_V_DIM], 128
    jne     .mc_ret
    cmp     dword [rdi + HDR_CONV_K], 4
    jne     .mc_ret
.mc_lin_ok:
%else
    ; one layer, same pointer walk as transformer_forward. r15d bits select
    ; Q4 vs Q8 row stride per projection. The sum stays below 2^33.
    lea     rax, [r9 + r11]
    shl     rax, 3                      ; 4 norms: (2*dim + 2*head_dim) * 4
    ALIGN64 rax
    mov     rsi, r9                     ; q_proj [q_dim, dim]
    mov     edx, 1
    call    .mc_rs
    imul    r8, rbx
    add     rax, r8
    ALIGN64 rax
    mov     rsi, r9                     ; k_proj [kv_dim, dim]
    mov     edx, 2
    call    .mc_rs
    imul    r8, r13
    add     rax, r8
    ALIGN64 rax
    mov     rsi, r9                     ; v_proj [kv_dim, dim]
    mov     edx, 4
    call    .mc_rs
    imul    r8, r13
    add     rax, r8
    ALIGN64 rax
    mov     rsi, rbx                    ; o_proj [dim, q_dim]
    mov     edx, 8
    call    .mc_rs
    imul    r8, r9
    add     rax, r8
    ALIGN64 rax
    mov     rsi, r9                     ; gate_proj [hidden, dim]
    mov     edx, 16
    call    .mc_rs
    imul    r8, r10
    add     rax, r8
    ALIGN64 rax
    mov     rsi, r9                     ; up_proj [hidden, dim]
    mov     edx, 32
    call    .mc_rs
    imul    r8, r10
    add     rax, r8
    ALIGN64 rax
    mov     rsi, r10                    ; down_proj [dim, hidden]
    mov     edx, 64
    call    .mc_rs
    imul    r8, r9
    add     rax, r8
    cmp     rax, [rdi + HDR_LAYER_STRIDE]
    lea     rax, [rel me_stride]
    ja      .mc_ret

    ; embed row stride: Q8 unless HDR_FLAG_Q4_EMBED (tied head only; rejected if untied)
    mov     rsi, r9
    xor     edx, edx                    ; bit 0 in a zero mask -> Q8 path
    test    dword [rdi + HDR_FLAGS], HDR_FLAG_Q4_EMBED
    jz      .mc_emb_rs
    mov     edx, 1
    push    r15
    mov     r15d, 1                     ; force Q4 stride for the embed row
    call    .mc_rs
    pop     r15
    jmp     .mc_emb_done
.mc_emb_rs:
    call    .mc_rs
.mc_emb_done:
    ; r8 = row_stride(dim) for the embedding / LM head
%endif

    ; every section inside the file: off <= size && len <= size - off
    mov     r15, r14                    ; .mc_in bound = file size
%ifdef QWEN35
    ; The layer descriptor table, then every tensor each descriptor references.
    ; A Q8 matrix [M, K] takes M * row_stride(K) bytes, which equals
    ; K * row_stride(dim) when M == dim (dim and K are multiples of 32), so every
    ; size below is (rows or K) * r8. All products stay below 2^31.
    lea     rax, [rel me_ltab]
    imul    rsi, r12, DESC_STRIDE       ; n_layers <= 255
    mov     rdx, [rdi + HDR_OFF_LAYER_TABLE]
    call    .mc_in
    xor     r12d, r12d                  ; layer index
.mc_layer:
    cmp     r12d, [rdi + HDR_N_LAYERS]
    jae     .mc_layers_ok
    imul    r14, r12, DESC_STRIDE
    add     r14, [rdi + HDR_OFF_LAYER_TABLE]
    add     r14, rdi                    ; descriptor (inside the file, checked above)
    lea     rax, [rel me_lrange]
    lea     rsi, [r9 * 4]               ; in_norm, post_norm f32[dim]
    mov     rdx, [r14 + DSLOT_IN_NORM]
    call    .mc_in
    mov     rdx, [r14 + DSLOT_POST_NORM]
    call    .mc_in
    lea     rsi, [r10 + r10]
    imul    rsi, r8                     ; gate | up: 2 * hidden_dim rows
    mov     rdx, [r14 + DSLOT_W_GATEUP]
    call    .mc_in
    mov     rsi, r10
    imul    rsi, r8                     ; down [dim, hidden_dim]
    mov     rdx, [r14 + DSLOT_W_DOWN]
    call    .mc_in
    mov     edx, [r14 + DESC_TYPE]
    cmp     edx, LAYER_TYPE_FULL_ATTN
    je      .mc_full
    lea     rax, [rel me_ltype]
    cmp     edx, LAYER_TYPE_LINEAR_ATTN
    jne     .mc_ret
    ; DeltaNet: the header's shape was checked above; Hv == 0 means it has none
    lea     rax, [rel me_lin]
    mov     esi, [rdi + HDR_N_LIN_V_HEADS]
    test    esi, esi
    jz      .mc_ret
    lea     rax, [rel me_lrange]
    shl     rsi, 9                      ; [qkv | z]: 2*Hk*Dk + 2*Hv*Dv = 512*Hv rows
    imul    rsi, r8
    mov     rdx, [r14 + DSLOT_W_PROJ]
    call    .mc_in
    mov     esi, [rdi + HDR_N_LIN_V_HEADS]
    shl     rsi, 7                      ; out_proj [dim, Hv*Dv]
    imul    rsi, r8
    mov     rdx, [r14 + DSLOT_W_OUT]
    call    .mc_in
    imul    esi, [rdi + HDR_N_LIN_V_HEADS], 4 * 384 * 4   ; conv_w f32 [4][2*Hk*Dk + Hv*Dv]
    mov     rdx, [r14 + DESC_OFFS + 6*8]
    call    .mc_in
    mov     esi, [rdi + HDR_N_LIN_V_HEADS]
    shl     esi, 2                      ; negExpA, dt_bias f32[Hv]
    mov     rdx, [r14 + DESC_OFFS + 7*8]
    call    .mc_in
    mov     rdx, [r14 + DESC_OFFS + 8*8]
    call    .mc_in
    mov     esi, 128 * 4                ; gnorm_w f32[Dv]
    mov     rdx, [r14 + DESC_OFFS + 9*8]
    call    .mc_in
    mov     esi, [rdi + HDR_N_LIN_V_HEADS]
    imul    rsi, r9
    shl     rsi, 2                      ; W_b, W_a f32 [Hv][dim]
    mov     rdx, [r14 + DESC_OFFS + 10*8]
    call    .mc_in
    mov     rdx, [r14 + DESC_OFFS + 11*8]
    call    .mc_in
    jmp     .mc_next
.mc_full:
    lea     rsi, [rbx + r13*2]          ; q | k | v rows
    test    dword [rdi + HDR_FLAGS2], HDR_FLAG2_ATTN_OUT_GATE
    jz      .mc_nogate
    add     rsi, rbx                    ; + output gate rows
.mc_nogate:
    imul    rsi, r8
    mov     rdx, [r14 + DSLOT_W_PROJ]
    call    .mc_in
    mov     rsi, rbx
    imul    rsi, r8                     ; o_proj [dim, q_dim]
    mov     rdx, [r14 + DSLOT_W_OUT]
    call    .mc_in
    lea     rsi, [r11 * 4]              ; q_norm, k_norm f32[head_dim]
    mov     rdx, [r14 + DSLOT_Q_NORM]
    call    .mc_in
    mov     rdx, [r14 + DSLOT_K_NORM]
    call    .mc_in
.mc_next:
    inc     r12d
    jmp     .mc_layer
.mc_layers_ok:
    lea     rax, [rel me_range]
%else
    lea     rax, [rel me_range]
    xor     esi, esi
    mov     rdx, [rdi + HDR_OFF_LAYERS]
    call    .mc_in                      ; rcx = size - off_layers
    mov     rax, rcx
    xor     edx, edx
    div     r12                         ; room per layer (n_layers != 0)
    cmp     [rdi + HDR_LAYER_STRIDE], rax
    lea     rax, [rel me_range]
    ja      .mc_ret
%endif
    mov     esi, [rdi + HDR_VOCAB_SIZE]
    imul    rsi, r8                     ; vocab * row_stride(dim) < 2^32 * 2^15
    mov     rdx, [rdi + HDR_OFF_EMBED]
    call    .mc_in
    mov     rdx, [rdi + HDR_OFF_LM_HEAD]   ; untied lm_head: same size as embed
    test    rdx, rdx                    ; (rsi unchanged by .mc_in)
    jz      .mc_no_lmh
    call    .mc_in
.mc_no_lmh:
    lea     rsi, [r9 * 4]
    mov     rdx, [rdi + HDR_OFF_FINAL_NORM]
    call    .mc_in

    ; Tokenizer section: its fixed header first, then the four tables the
    ; header points to (offsets relative to the section start), bounded by
    ; what is left of the file after the section start.
    lea     rax, [rel me_tokhdr]
    mov     esi, TOK_HEADER_BYTES
    mov     rdx, [rdi + HDR_OFF_TOKENIZER]
    call    .mc_in
    mov     r15, rcx                    ; .mc_in bound = size - off_tokenizer
    lea     r12, [rdi + rdx]            ; tok_base
    lea     rax, [rel me_tok]
    mov     esi, TOK_B2T_BYTES
    mov     rdx, [r12 + TOKH_OFF_B2T]
    call    .mc_in
    mov     esi, TOK_HT_BYTES
    mov     rdx, [r12 + TOKH_OFF_HT]
    call    .mc_in
    mov     ebx, [rdi + HDR_VOCAB_SIZE]
    lea     rsi, [rbx*4 + 4]            ; uint32 tok_offsets[vocab + 1]
    mov     rdx, [r12 + TOKH_OFF_OFFSETS]
    call    .mc_in
    lea     r13, [r12 + rdx]            ; tok_offsets
    xor     esi, esi
    mov     rdx, [r12 + TOKH_OFF_BYTES]
    call    .mc_in                      ; rcx = room for tok_bytes
    ; tok_offsets must not descend, and the last one (the length of
    ; tok_bytes) must fit: then every token's bytes lie inside the file
    lea     rax, [rel me_tokoffs]
    mov     edx, [r13]
    xor     esi, esi
.mc_offs:
    inc     rsi
    mov     r8d, [r13 + rsi*4]
    cmp     r8d, edx
    jb      .mc_ret
    mov     edx, r8d
    cmp     rsi, rbx
    jb      .mc_offs
    cmp     rdx, rcx
    ja      .mc_ret
    xor     eax, eax
.mc_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; rsi = K, edx = one-hot mask bit, r15d = Q4 projection mask, cl = Q8 scale
; shift. Returns r8 = row_stride(K) for Q8 or Q4_0/Q4_K (same Q4 stride).
.mc_rs:
    test    r15d, edx
    jnz     .mc_rs_q4
    mov     r8, rsi
    shr     r8, cl
    add     r8, rsi
    ret
.mc_rs_q4:
    mov     r8, rsi
    shr     r8, 1
    shr     rsi, 4
    add     r8, rsi
    ret

; rdx = offset, rsi = length, r15 = bound, rax = error message. Returns with
; rcx = bound - offset if offset <= bound and length <= bound - offset;
; otherwise drops its return address and leaves model_check through .mc_ret
; with rax unchanged.
.mc_in:
    cmp     rdx, r15
    ja      .mc_out
    mov     rcx, r15
    sub     rcx, rdx
    cmp     rsi, rcx
    ja      .mc_out
    ret
.mc_out:
    add     rsp, 8
    jmp     .mc_ret

; ----------------------------------------------------------------------------
; void model_free(void)
; Unmaps arena and .asmbin file cleanly.
; ----------------------------------------------------------------------------
model_free:
    push    rbx
    lea     rbx, [rel g_ctx]
    mov     rdi, [rbx + CTX_ARENA_BASE]
    test    rdi, rdi
    jz      .unmap_model
    mov     rsi, [rbx + CTX_ARENA_SIZE]
    call    sys_munmap
.unmap_model:
    mov     rdi, [rbx + CTX_MMAP_BASE]
    test    rdi, rdi
    jz      .done
    mov     rsi, [rbx + CTX_MMAP_SIZE]
    call    sys_munmap
.done:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void transformer_forward(uint32 token_id, uint64 pos, int compute_logits)
; rdi = token_id, rsi = pos, rdx = compute_logits (0 during non-final prefill)
; ----------------------------------------------------------------------------
transformer_forward:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
%ifdef QWEN35
    ; 6 pushes (48) + 264 + 8 (ret) = 320 -> 16B aligned
    sub     rsp, 264
%else
    ; Reserve 128 bytes of stack locals (6 pushes=48 + 128 + 8(ret)=184 -> use 136 for 16B align!)
    sub     rsp, 136
%endif
    ; Stack locals:
    ;   [rsp + 0]  = pos
    ;   [rsp + 8]  = compute_logits
    ;   [rsp + 16] = layer_idx l
%ifdef QWEN35
    ;   [rsp + 24] = full-attention layer ordinal (KV cache index)
    ;   [rsp + 32] = DeltaNet layer ordinal (state index)
    ;   [rsp + 40] = current layer type
%else
    ;   [rsp + 24] = p_in_norm
    ;   [rsp + 32] = p_q_norm
    ;   [rsp + 40] = p_k_norm
    ;   [rsp + 48] = p_post_norm
    ;   [rsp + 56] = p_q_proj
    ;   [rsp + 64] = p_k_proj
    ;   [rsp + 72] = p_v_proj
    ;   [rsp + 80] = p_o_proj
    ;   [rsp + 88] = p_gate_proj
    ;   [rsp + 96] = p_up_proj
    ;   [rsp + 104]= p_down_proj
%endif
    ;   [rsp + 112]= att_scale (float32)
    ;   [rsp + 116]= gqa_ratio (uint32)
%ifdef QWEN35
    ;   [rsp + 120]= layer_kv_base_bytes (full_ord * max_seq * kv_dim * 4)
    ;   [rsp + 128]= token id (for taps)
    ;   [rsp + SLOT(i)] = absolute pointer of descriptor slot i (0..11), see constants.inc DSLOT_*
%define SLOT(i) (136 + 8*(i))
%else
    ;   [rsp + 120]= layer_kv_base_bytes (l * max_seq * kv_dim * 4)
%endif

    mov     [rsp + 0], rsi              ; pos
    mov     [rsp + 8], rdx              ; compute_logits
%ifdef QWEN35
    mov     [rsp + 128], rdi            ; token
%endif
    lea     rbx, [rel g_ctx]

%ifdef QWEN35
    ; Start of a sequence: clear the DeltaNet state + conv history (covers /clear, ctx-full, bench)
    test    rsi, rsi
    jnz     .no_state_zero
    mov     rcx, [rbx + CTX_DN_ZERO_BYTES]
    shr     rcx, 3
    jz      .no_state_zero
    cld
    mov     rdi, [rbx + CTX_BUF_DN_STATE]
    xor     eax, eax
    rep stosq
    mov     rdi, [rsp + 128]
.no_state_zero:

%endif
    ; Precompute att_scale = 1.0f / sqrt(head_dim) and gqa_ratio = n_heads / n_kv_heads
    mov     rax, [rbx + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel t_one]
    vdivss  xmm1, xmm1, xmm0
    vmovss  [rsp + 112], xmm1

    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [rsp + 116], eax

    ; 1. Embedding lookup: dequantize row token_id of embed_tokens into buf_x
    ;    emb_row_stride = (dim >> q4_embed) + (dim >> scale_shift)  (Q4 only when !QWEN35)
    mov     rax, [rbx + CTX_DIM]
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rdx, rax
    shr     rdx, cl
%ifndef QWEN35
    mov     ecx, [rbx + CTX_Q4_EMBED]
    mov     r8, rax
    shr     r8, cl
    add     rdx, r8
%else
    add     rdx, rax
%endif
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, rax                    ; dim
%ifndef QWEN35
%if FAST_Q8 && !AVX1 && !SSE2
    test    ecx, ecx
    jz      .emb_q8
    call    dequant_row_q4_0
    jmp     .emb_done
.emb_q8:
%endif
%endif
    call    dequant_row_q8_0
.emb_done:
%ifdef QWEN35
    TAP_CALL -1
%endif

%ifdef QWEN35
    ; 2. Compute RoPE cos/sin tables ONCE for this position (reused by all layers!)
%else
    ; 2. Compute RoPE cos/sin tables ONCE for this position (reused by all 28 layers!)
%endif
    mov     rdi, [rbx + CTX_BUF_COS]
    mov     rsi, [rbx + CTX_BUF_SIN]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
%ifdef QWEN35
    mov     rcx, [rbx + CTX_ROT_DIM]
    shr     rcx, 1                      ; half_dim of the rotary part
%else
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1                      ; half_dim
%endif
    mov     r8,  [rsp + 0]              ; pos
    call    compute_rope_cs

    ; 3. Transformer Layer Loop (l = 0 .. n_layers - 1)
    mov     qword [rsp + 16], 0
%ifdef QWEN35
    mov     qword [rsp + 24], 0
    mov     qword [rsp + 32], 0
%endif

.layer_lp:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done

%ifdef QWEN35
    ; Load the layer's tensor pointers from its v3 descriptor (absolute = file base + offset)
    imul    rax, rax, DESC_STRIDE
    add     rax, [rbx + CTX_LAYER_TABLE]
    mov     rdx, [rbx + CTX_MMAP_BASE]
    mov     ecx, [rax + DESC_TYPE]
    mov     [rsp + 40], rcx
%assign i 0
%rep N_DESC_SLOTS
    mov     rcx, [rax + DESC_OFFS + 8*i]
    add     rcx, rdx
    mov     [rsp + SLOT(i)], rcx
%assign i i+1
%endrep
%else
    LAYER_PTRS

%endif
    ; --- 3a. Input RMSNorm: buf_xb = rmsnorm(buf_x, in_norm) ---
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
%ifdef QWEN35
    mov     rdx, [rsp + SLOT(0)]
%else
    mov     rdx, [rsp + 24]
%endif
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

%ifdef QWEN35
    cmp     qword [rsp + 40], LAYER_TYPE_LINEAR_ATTN
    jne     .full_attn
    ; --- Gated DeltaNet mixer: BUF_XB (normed) -> BUF_XB (out_proj result) ---
    lea     rdi, [rsp + SLOT(0)]
    mov     rsi, [rsp + 32]
    call    deltanet_layer
    inc     qword [rsp + 32]
    jmp     .attn_residual

.full_attn:
    ; --- 3b. Fused Q + K + V (+ output gate) projection in ONE parallel matmul ---
    mov     rdi, [rsp + SLOT(2)]        ; W_proj rows [q | k | v | gate?]
%else
    ; --- 3b. Fused Q + K + V projection in ONE parallel matmul (zero padding between q/k/v!) ---
    SET_WQ4 Q4C_QKV
    mov     rdi, [rsp + 56]             ; q_proj (contiguous with k_proj, v_proj)
%endif
    mov     rsi, [rbx + CTX_BUF_XB]
%ifdef QWEN35
    mov     rdx, [rbx + CTX_BUF_Q]      ; buf_q (contiguous with buf_k, buf_v, gate)
%else
    mov     rdx, [rbx + CTX_BUF_Q]      ; buf_q (contiguous with buf_k, buf_v)
%endif
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
%ifdef QWEN35
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_GATE_DIM]   ; M = q_dim + 2*kv_dim (+ q_dim if output gate)
%else
    add     rcx, [rbx + CTX_KV_DIM]     ; M = q_dim + 2*kv_dim (4096)
%endif
    mov     r8,  [rbx + CTX_DIM]        ; K = dim (1024)
    call    tp_matmul_q8_0

    ; --- 3c. Qwen3 QK-Norm (RMSNorm per head over head_dim, in-place) ---
    mov     r12, [rbx + CTX_BUF_Q]
    mov     r13, [rbx + CTX_N_HEADS]
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes
.qnorm_lp:
    mov     rdi, r12
    mov     rsi, r12
%ifdef QWEN35
    mov     rdx, [rsp + SLOT(6)]        ; q_norm
%else
    mov     rdx, [rsp + 32]             ; q_norm
%endif
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .qnorm_lp

    mov     r12, [rbx + CTX_BUF_K]
    mov     r13, [rbx + CTX_N_KV_HEADS]
.knorm_lp:
    mov     rdi, r12
    mov     rsi, r12
%ifdef QWEN35
    mov     rdx, [rsp + SLOT(7)]        ; k_norm
%else
    mov     rdx, [rsp + 40]             ; k_norm
%endif
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .knorm_lp

%ifdef QWEN35
    ; --- 3d. Split-half RoPE on the first rot_dim dims of every Q and K head ---
%else
    ; --- 3d. Split-half RoPE on Q and K ---
%endif
    mov     rdi, [rbx + CTX_BUF_Q]
%ifndef QWEN35
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
%endif
    mov     rcx, [rbx + CTX_N_HEADS]
%ifdef QWEN35
    call    rope_heads
%else
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2

%endif
    mov     rdi, [rbx + CTX_BUF_K]
%ifndef QWEN35
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
%endif
    mov     rcx, [rbx + CTX_N_KV_HEADS]
%ifdef QWEN35
    call    rope_heads
%else
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2
%endif

%ifdef QWEN35
    ; --- 3e. Store K, V at contiguous cache[full_ord, kv_h, pos, head_dim] ---
    ; layer_kv_base_bytes = full_ord * max_seq * kv_dim * 4
    mov     rax, [rsp + 24]             ; full-attention layer ordinal
    inc     qword [rsp + 24]
%else
    ; --- 3e. Store K, V at contiguous cache[l, kv_h, pos, head_dim] ---
    ; layer_kv_base_bytes = l * max_seq * kv_dim * 4
    mov     rax, [rsp + 16]             ; l
%endif
    imul    rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    mov     [rsp + 120], rax

%if FAST_Q8
    ; Head-major contiguous KV layout: cache[l, kv_h, pos, head_dim]
    ; Eliminates 4KB L1D set aliasing & TLB thrashing across timesteps!
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes (512)
    mov     r15, [rbx + CTX_MAX_SEQ]
    imul    r15, r14                    ; kv_head_stride = max_seq * head_bytes
    mov     rcx, [rsp + 0]              ; pos
    imul    rcx, r14                    ; pos_off = pos * head_bytes
    add     rax, rcx                    ; layer_kv_base + pos_off

    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     rsi, [rbx + CTX_BUF_K]
    mov     r8,  [rbx + CTX_BUF_V]
    mov     r12, [rbx + CTX_N_KV_HEADS]
.kv_head_lp:
    xor     r9d, r9d
.kv_copy_lp:
    cmp     r9, r14
    jae     .kv_head_next
%if SSE2
    movups  xmm0, [rsi + r9]
    movups  xmm2, [rsi + r9 + 16]
    movups  xmm1, [r8 + r9]
    movups  xmm3, [r8 + r9 + 16]
    movups  [rdi + r9], xmm0
    movups  [rdi + r9 + 16], xmm2
    movups  [rdx + r9], xmm1
    movups  [rdx + r9 + 16], xmm3
%else
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
%endif
    add     r9, 32
    jmp     .kv_copy_lp
.kv_head_next:
    add     rsi, r14
    add     r8,  r14
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kv_head_lp

    ; --- 3f. Parallel GQA Attention over heads h = 0 .. n_heads - 1 ---
    mov     rdi, [rsp + 120]            ; layer_kv_base
    mov     rsi, [rsp + 0]              ; pos
    mov     edx, [rsp + 116]            ; gqa_ratio (upper 32 bits)
    shl     rdx, 32
    mov     eax, [rsp + 112]            ; att_scale float32 bits (lower 32 bits)
    or      rdx, rax
    mov     rcx, [rbx + CTX_N_HEADS]
%if SSE2 == 0
    ; an even GQA ratio: each item is two query heads of one KV head
    mov     eax, [rsp + 116]
    not     eax
    and     eax, 1                      ; 1: pairs
    mov     [rel ga_pair], rax
    jz      .ga_single
    shr     rcx, 1
.ga_single:
%endif
    call    tp_gqa_attn
%if SSE2 == 0
    mov     qword [rel ga_pair], 0
%endif
%else
    ; Legacy layout: cache[l, pos, kv_h, head_dim]
    mov     rcx, [rsp + 0]              ; pos
    imul    rcx, [rbx + CTX_KV_DIM]
    shl     rcx, 2
    add     rax, rcx                    ; total byte offset into k_cache / v_cache

    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rsi, [rbx + CTX_BUF_K]
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     r8,  [rbx + CTX_BUF_V]
    mov     rcx, [rbx + CTX_KV_DIM]
    shl     rcx, 2                      ; kv_bytes
    xor     r9d, r9d
.kv_copy_lp:
    cmp     r9, rcx
    jae     .kv_copy_done
%if SSE2
    movups  xmm0, [rsi + r9]
    movups  xmm2, [rsi + r9 + 16]
    movups  xmm1, [r8 + r9]
    movups  xmm3, [r8 + r9 + 16]
    movups  [rdi + r9], xmm0
    movups  [rdi + r9 + 16], xmm2
    movups  [rdx + r9], xmm1
    movups  [rdx + r9 + 16], xmm3
%else
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
%endif
    add     r9, 32
    jmp     .kv_copy_lp
.kv_copy_done:

    ; --- 3f. GQA Attention over all heads h = 0 .. n_heads - 1 ---
    xor     r12d, r12d                  ; h = 0
.head_lp:
    cmp     r12, [rbx + CTX_N_HEADS]
    jae     .att_done

    ; kv_h = h / gqa_ratio
    mov     eax, r12d
    xor     edx, edx
    div     dword [rsp + 116]           ; eax = kv_h
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2                      ; kv_h_bytes = kv_h * head_dim * 4
    mov     r13, rax                    ; r13 = kv_h_bytes

    ; q_head = buf_q + h * head_dim * 4
    mov     rax, r12
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax                    ; r14 = q_head

    ; Compute attention scores[0..pos]: dot(q_head, k_cache[l, t, kv_h]) * att_scale
    mov     r15, [rbx + CTX_BUF_K_CACHE]
    add     r15, [rsp + 120]            ; layer_k_base
    add     r15, r13                    ; k_ptr for t = 0
    mov     rbp, [rbx + CTX_KV_DIM]
    shl     rbp, 2                      ; step per timestep t = kv_dim * 4

    xor     ecx, ecx                    ; t = 0
    mov     r11, [rbx + CTX_BUF_ATT_SCR]
.score_lp:
    cmp     rcx, [rsp + 0]
    ja      .scores_done
    push    rcx
    push    r11                         ; 2 pushes -> 16B aligned
    mov     rdi, r14                    ; q_head
    mov     rsi, r15                    ; k_vec
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    dot_f32_avx2                ; xmm0 = dot
    pop     r11
    pop     rcx
    vmulss  xmm0, xmm0, [rsp + 112]     ; * att_scale
    vmovss  [r11 + rcx*4], xmm0
    add     r15, rbp
    inc     rcx
    jmp     .score_lp

.scores_done:
    ; Softmax scores[0..pos] (length = pos + 1)
    mov     rdi, [rbx + CTX_BUF_ATT_SCR]
    mov     rsi, [rsp + 0]
    inc     rsi
    call    softmax_avx2

    ; Zero att_head = buf_att_out + h * head_dim * 4
    mov     rax, r12
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     r14, [rbx + CTX_BUF_ATT_OUT]
    add     r14, rax                    ; r14 = att_head

    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
%if SSE2
    xorps   xmm0, xmm0
%else
    vxorps  ymm0, ymm0, ymm0
%endif
    xor     eax, eax
.zero_att:
    cmp     rax, rcx
    jae     .val_accum
%if SSE2
    movups  [r14 + rax], xmm0
    movups  [r14 + rax + 16], xmm0
%else
    vmovups [r14 + rax], ymm0
%endif
    add     rax, 32
    jmp     .zero_att

.val_accum:
    ; Weighted sum of V vectors: att_head += probs[t] * v_cache[l, t, kv_h]
    mov     r15, [rbx + CTX_BUF_V_CACHE]
    add     r15, [rsp + 120]
    add     r15, r13                    ; v_ptr for t = 0
    xor     ecx, ecx
    mov     r11, [rbx + CTX_BUF_ATT_SCR]
.val_lp:
    cmp     rcx, [rsp + 0]
    ja      .head_next
    vmovss  xmm0, [r11 + rcx*4]         ; prob[t]
    push    rcx
    push    r11
    mov     rdi, r14                    ; att_head
    mov     rsi, r15                    ; v_vec
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    saxpy_f32_avx2
    pop     r11
    pop     rcx
    add     r15, rbp
    inc     rcx
    jmp     .val_lp

.head_next:
    inc     r12
    jmp     .head_lp
%endif

.att_done:
%ifdef QWEN35
    ; --- 3f'. Output gate (Qwen3.5): att_out *= sigmoid(gate), gate rows follow v in the proj region ---
    cmp     qword [rbx + CTX_GATE_DIM], 0
    je      .no_out_gate
    mov     rdi, [rbx + CTX_BUF_ATT_OUT]
    mov     rsi, [rbx + CTX_KV_DIM]
    shl     rsi, 2
    add     rsi, [rbx + CTX_BUF_V]
    mov     rdx, [rbx + CTX_Q_DIM]
    call    sigmoid_mul_avx2
.no_out_gate:
%endif
    ; --- 3g. Output projection + residual: buf_x += o_proj @ buf_att_out ---
%ifdef QWEN35
    mov     rdi, [rsp + SLOT(3)]        ; o_proj
%else
    SET_WQ4 Q4C_O
    mov     rdi, [rsp + 80]             ; o_proj
%endif
    mov     rsi, [rbx + CTX_BUF_ATT_OUT]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_Q_DIM]
    call    tp_matmul_q8_0

%ifdef QWEN35
.attn_residual:
%endif
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2

    ; --- 3h. Post-attention RMSNorm + SwiGLU MLP + residual ---
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
%ifdef QWEN35
    mov     rdx, [rsp + SLOT(1)]        ; post_norm
%else
    mov     rdx, [rsp + 48]             ; post_norm
%endif
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    ; Fused gate_proj + up_proj in ONE parallel matmul (contiguous in weights & arena!)
%ifdef QWEN35
    mov     rdi, [rsp + SLOT(4)]        ; gate_proj (contiguous with up_proj)
%else
    SET_WQ4 Q4C_GU
    mov     rdi, [rsp + 88]             ; gate_proj (contiguous with up_proj)
%endif
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_GATE]   ; buf_gate (contiguous with buf_up)
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, rcx                    ; M = 2 * hidden_dim (6144)
    mov     r8,  [rbx + CTX_DIM]        ; K = dim (1024)
    call    tp_matmul_q8_0

    ; SwiGLU: buf_gate = silu(buf_gate) * buf_up
    mov     rdi, [rbx + CTX_BUF_GATE]
    mov     rsi, [rbx + CTX_BUF_UP]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    call    silu_mul_avx2

    ; down_proj + residual
%ifdef QWEN35
    mov     rdi, [rsp + SLOT(5)]        ; down_proj
%else
    SET_WQ4 Q4C_DOWN
    mov     rdi, [rsp + 104]            ; down_proj
%endif
    mov     rsi, [rbx + CTX_BUF_GATE]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_HIDDEN_DIM]
    call    tp_matmul_q8_0

    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2

%ifdef QWEN35
    TAP_CALL [rsp + 16]
%endif
    inc     qword [rsp + 16]
    jmp     .layer_lp

.layers_done:
    cmp     qword [rsp + 8], 0
    je      .done

    ; 4. Final RMSNorm + LM-head projection -> buf_logits
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
%ifdef QWEN35
    TAP_CALL -2
%endif

%ifndef QWEN35
%if FAST_Q8 && !AVX1 && !SSE2
    mov     edi, [rbx + CTX_Q4_EMBED]   ; Q4 only when the head is tied
    call    matmul_set_wq4
%endif
%endif
    mov     rdi, [rbx + CTX_LMHEAD_PTR] ; lm_head (== embed when tied)
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_q8_0

.done:
%ifdef QWEN35
    add     rsp, 264
%else
    add     rsp, 136
%endif
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
%ifdef QWEN35
    pop     rbx
    ret


; ----------------------------------------------------------------------------
; void rope_heads(float *vec /*rdi*/, uint64 n_heads /*rcx*/)
; Split-half RoPE on the first rot_dim dims of each head (stride head_dim); cos/sin from g_ctx.
; ----------------------------------------------------------------------------
rope_heads:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes + ret = 48 -> 16B aligned
    lea     rbx, [rel g_ctx]
    mov     r12, rdi
    mov     r13, rcx
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2
.lp:
    test    r13, r13
    jz      .done
    mov     rdi, r12
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     ecx, 1
    mov     r8,  [rbx + CTX_ROT_DIM]
    call    rope_apply_avx2
    add     r12, r14
    dec     r13
    jmp     .lp
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
%endif
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void transformer_prefill(const uint32 *tokens, uint64 n, uint64 pos0)
; Prefills n prompt tokens at positions pos0 .. pos0+n-1 and computes the
; logits of the last one. Uses transformer_forward_batch in chunks of
; g_prefill_batch tokens (bit-identical to the per-token path), or the
; per-token transformer_forward when batching is off (g_prefill_batch == 1),
; unsupported (FAST_Q8=0, SSE2=1, QWEN35, Q4 weights: the batched matmul is
; Q8_0-only) or its buffers are missing. Every K fits: PREFILL_MAX_K =
; MODEL_MAX_K, which model_init enforces (me_maxk).
; ----------------------------------------------------------------------------
transformer_prefill:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; tokens
    mov     r13, rsi                    ; remaining
    mov     r14, rdx                    ; pos
    lea     rbx, [rel g_ctx]
%if PREFILL_BATCHED
    mov     r15d, [rel g_prefill_batch]
    test    r15, r15
    jz      .bsz_max                    ; 0 = default
    cmp     r15, PREFILL_BATCH_MAX
    jbe     .bsz_ok
.bsz_max:
    mov     r15, PREFILL_BATCH_MAX
.bsz_ok:
    cmp     r15, 2
    jb      .per_token
    cmp     qword [rbx + CTX_BB_X], 0
    je      .per_token
%ifdef QWEN35
    cmp     qword [rbx + CTX_TAP_FN], 0  ; layer taps need the per-token walk
    jne     .per_token
%endif
%ifndef QWEN35
    cmp     dword [rbx + CTX_Q4_LAYERS], 0  ; Q4_0 / Q4_K projections (.asmbin v4)
    jne     .per_token
    cmp     dword [rbx + CTX_Q4_EMBED], 0   ; Q4_0 embedding / LM head
    jne     .per_token
%endif

.chunk_lp:
    test    r13, r13
    jz      .done
    mov     rdx, r15                    ; c = min(remaining, batch)
    cmp     r13, rdx
    jae     .c_ok
    mov     rdx, r13
.c_ok:
    xor     ecx, ecx
    cmp     r13, rdx
    sete    cl                          ; logits only for the last chunk
    mov     rdi, r12
    mov     rsi, r14
    push    rdx
    sub     rsp, 8
    call    transformer_forward_batch
    add     rsp, 8
    pop     rdx
    lea     r12, [r12 + rdx * 4]
    add     r14, rdx
    sub     r13, rdx
    jmp     .chunk_lp
%endif

.per_token:
    test    r13, r13
    jz      .done
    mov     edi, [r12]
    mov     rsi, r14
    xor     edx, edx
    cmp     r13, 1
    sete    dl                          ; compute_logits for the last token
    call    transformer_forward
    add     r12, 4
    inc     r14
    dec     r13
    jmp     .per_token

.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%if PREFILL_BATCHED
; ----------------------------------------------------------------------------
; Token-range callbacks used by tp_run_tokens.  They read their arguments
; from the bb_* globals and never enter the thread pool themselves.
; ----------------------------------------------------------------------------
bb_quant_slice:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, [rel bb_quant_src]
    mov     r13, [rel bb_quant_stride]
    mov     r14, [rel bb_quant_k]
.lp:
    cmp     rbx, rbp
    jae     .done
    mov     rdi, rbx
    imul    rdi, r13
    add     rdi, r12
    mov     rsi, r14
    mov     rdx, rbx
    imul    rdx, Q8B_XQ_STRIDE
    lea     rax, [rel q8b_xq]
    add     rdx, rax
    mov     rcx, rbx
    imul    rcx, Q8B_XS_STRIDE
    lea     rax, [rel q8b_xs]
    add     rcx, rax
    call    quantize_x_q8_0_to
    inc     rbx
    jmp     .lp
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

bb_rmsnorm_slice:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, [rel bb_elem_dst]
    mov     r13, [rel bb_elem_src]
    mov     r14, [rel bb_elem_w]
    mov     r15, [rel bb_elem_stride]
.lp:
    cmp     rbx, rbp
    jae     .done
    mov     rax, rbx
    imul    rax, r15
    mov     rdi, rax
    add     rdi, r12
    mov     rsi, rax
    add     rsi, r13
    mov     rdx, r14
    mov     rcx, [rel bb_elem_n]
    vmovss  xmm0, [rel bb_elem_eps]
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

bb_silu_slice:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, [rel bb_elem_dst]
    mov     r13, [rel bb_elem_stride]
    mov     r14, [rel bb_elem_n]
.lp:
    cmp     rbx, rbp
    jae     .done
    mov     rdi, rbx
    imul    rdi, r13
    add     rdi, r12
    mov     rsi, r14
    shl     rsi, 2
    add     rsi, rdi
    mov     rdx, r14
    call    silu_mul_avx2
    inc     rbx
    jmp     .lp
.done:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

bb_residual_slice:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, [rel bb_elem_dst]
    mov     r13, [rel bb_elem_src]
    mov     r14, [rel bb_elem_stride]
    mov     r15, [rel bb_elem_n]
.lp:
    cmp     rbx, rbp
    jae     .done
    mov     rax, rbx
    imul    rax, r14
    mov     rdi, rax
    mov     rsi, rax
    add     rdi, r12
    add     rsi, r13
    mov     rdx, r15
    call    vec_add_avx2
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

; rdi=dst, rsi=src, rdx=weight, rcx=stride, r8=n, xmm0=eps
bb_parallel_rmsnorm:
    mov     [rel bb_elem_dst], rdi
    mov     [rel bb_elem_src], rsi
    mov     [rel bb_elem_w], rdx
    mov     [rel bb_elem_stride], rcx
    mov     [rel bb_elem_n], r8
    vmovss  [rel bb_elem_eps], xmm0
    lea     rdi, [rel bb_rmsnorm_slice]
    mov     rsi, [rel bb_n]
    jmp     tp_run_tokens

; rdi=dst, rsi=stride, rdx=n
bb_parallel_silu:
    mov     [rel bb_elem_dst], rdi
    mov     [rel bb_elem_stride], rsi
    mov     [rel bb_elem_n], rdx
    lea     rdi, [rel bb_silu_slice]
    mov     rsi, [rel bb_n]
    jmp     tp_run_tokens

; rdi=dst, rsi=src, rdx=stride, rcx=n
bb_parallel_residual:
    mov     [rel bb_elem_dst], rdi
    mov     [rel bb_elem_src], rsi
    mov     [rel bb_elem_stride], rdx
    mov     [rel bb_elem_n], rcx
    lea     rdi, [rel bb_residual_slice]
    mov     rsi, [rel bb_n]
    jmp     tp_run_tokens

%if HAVE_ATTN_BATCH
; ----------------------------------------------------------------------------
; Parallel pre-token attention preparation: QK RMSNorm, RoPE, head-major KV
; store, and publication of q/out/pos arrays for the batch attention pass.
; ----------------------------------------------------------------------------
bb_attn_prep_slice:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    ; [0] qbase [8] kptr [16] vptr [24] head_bytes [32] pos [40] cos [48] sin
    mov     rbx, rdi
    mov     rbp, rsi
    lea     r13, [rel g_ctx]
    mov     r12, rbx
.lp:
    cmp     r12, rbp
    jae     .done
    mov     rax, r12
    imul    rax, [rel bb_attn_sqkv]
    add     rax, [rel bb_attn_qkv]
    mov     [rsp + 0], rax              ; qbase
    mov     rcx, [r13 + CTX_Q_DIM]
    shl     rcx, 2
    add     rcx, rax
    mov     [rsp + 8], rcx              ; kptr
    mov     rcx, [r13 + CTX_KV_DIM]
    shl     rcx, 2
    add     rcx, [rsp + 8]
    mov     [rsp + 16], rcx             ; vptr
    mov     rcx, [r13 + CTX_HEAD_DIM]
    shl     rcx, 2
    mov     [rsp + 24], rcx             ; head_bytes
    mov     rax, [rel bb_attn_pos0]
    add     rax, r12
    mov     [rsp + 32], rax             ; pos

    mov     r15, [rsp + 0]
    mov     r14, [r13 + CTX_N_HEADS]
.qn_lp:
    mov     rdi, r15
    mov     rsi, r15
    mov     rdx, [rel bb_attn_q_norm]
    mov     rcx, [r13 + CTX_HEAD_DIM]
    vmovss  xmm0, [r13 + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r15, [rsp + 24]
    dec     r14
    jnz     .qn_lp

    mov     r15, [rsp + 8]
    mov     r14, [r13 + CTX_N_KV_HEADS]
.kn_lp:
    mov     rdi, r15
    mov     rsi, r15
    mov     rdx, [rel bb_attn_k_norm]
    mov     rcx, [r13 + CTX_HEAD_DIM]
    vmovss  xmm0, [r13 + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r15, [rsp + 24]
    dec     r14
    jnz     .kn_lp

    mov     rax, r12
    imul    rax, [rel bb_attn_rope_stride]
    mov     rcx, rax
    add     rcx, [r13 + CTX_BB_COS]
    mov     [rsp + 40], rcx
    add     rax, [r13 + CTX_BB_SIN]
    mov     [rsp + 48], rax
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 40]
    mov     rdx, [rsp + 48]
    mov     rcx, [r13 + CTX_N_HEADS]
    mov     r8,  [r13 + CTX_HEAD_DIM]
    call    rope_apply_avx2
    mov     rdi, [rsp + 8]
    mov     rsi, [rsp + 40]
    mov     rdx, [rsp + 48]
    mov     rcx, [r13 + CTX_N_KV_HEADS]
    mov     r8,  [r13 + CTX_HEAD_DIM]
    call    rope_apply_avx2

    mov     rcx, [rsp + 24]
    mov     rax, [rsp + 32]
    imul    rax, rcx
    add     rax, [rel bb_attn_layer_kv_base]
    mov     rdi, [r13 + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rdx, [r13 + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     rsi, [rsp + 8]
    mov     r8,  [rsp + 16]
    mov     r9,  [r13 + CTX_MAX_SEQ]
    imul    r9, rcx
    mov     r10, [r13 + CTX_N_KV_HEADS]
.kvh_lp:
    xor     r11d, r11d
.kvc_lp:
    cmp     r11, rcx
    jae     .kvh_next
    vmovups ymm0, [rsi + r11]
    vmovups ymm1, [r8 + r11]
    vmovups [rdi + r11], ymm0
    vmovups [rdx + r11], ymm1
    add     r11, 32
    jmp     .kvc_lp
.kvh_next:
    add     rsi, rcx
    add     r8,  rcx
    add     rdi, r9
    add     rdx, r9
    dec     r10
    jnz     .kvh_lp

    lea     rax, [rel bb_attn_q_ptrs]
    mov     rcx, [rsp + 0]
    mov     [rax + r12*8], rcx
    mov     rax, r12
    imul    rax, [rel bb_attn_satt]
    add     rax, [rel bb_attn_att]
    lea     rcx, [rel bb_attn_out_ptrs]
    mov     [rcx + r12*8], rax
    mov     rax, [rsp + 32]
    lea     rcx, [rel bb_attn_pos_arr]
    mov     [rcx + r12*8], rax
    inc     r12
    jmp     .lp
.done:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Item = token * n_heads + head.  Each item runs the exact one-head kernel.
bb_attn_head_slice:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r15, rdx
    mov     rax, r15
    shl     rax, 16                     ; * 65536 scratch bytes
    lea     rcx, [rel bb_attn_scratch]
    add     rax, rcx
    mov     [rsp + 64], rax
    mov     r12, rbx
.item_lp:
    cmp     r12, rbp
    jae     .item_done
    mov     rax, r12
    xor     edx, edx
    div     qword [rel bb_attn_n_heads] ; rax=token, rdx=head
    mov     r13, rax
    mov     r14, rdx

    ; q/out pointers are the token base; offset by head.
    lea     rax, [rel bb_attn_q_ptrs]
    mov     rcx, [rax + r13*8]
    mov     rax, [rel bb_attn_head_bytes]
    imul    rax, r14
    add     rcx, rax
    mov     [rsp + 0], rcx
    lea     rax, [rel bb_attn_out_ptrs]
    mov     rcx, [rax + r13*8]
    mov     rax, [rel bb_attn_head_bytes]
    imul    rax, r14
    add     rcx, rax
    mov     [rsp + 8], rcx
    mov     rcx, [rel bb_attn_layer_kv_base]
    mov     [rsp + 16], rcx
    lea     rax, [rel bb_attn_pos_arr]
    mov     rcx, [rax + r13*8]
    mov     [rsp + 24], rcx
    mov     rax, [rel bb_attn_packed]
    mov     [rsp + 32], rax
    mov     [rsp + 40], r14
    mov     rcx, [rsp + 64]
    mov     [rsp + 48], rcx
    mov     rdi, rsp
    call    gqa_attn_head_desc
    inc     r12
    jmp     .item_lp
.item_done:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; Internal: bb_matmul(W rdi, src rsi, src_stride rdx, K rcx, out r8,
;                     out_stride r9, M rax)
; For b in [0, bb_n): quantize src + b*src_stride into batch slot b, then one
; thread-pool matmul over all rows for all bb_n tokens:
;   out + b*out_stride = W[M x K] @ src_b
; ----------------------------------------------------------------------------
bb_matmul:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi                    ; W
    mov     r13, rsi                    ; src
    mov     r14, rdx                    ; src_stride
    mov     r15, rcx                    ; K
    mov     rbp, r8                     ; out
    mov     [rel q8b_out_stride], r9
    mov     [rsp], rax                  ; M

    mov     [rel bb_quant_src], r13
    mov     [rel bb_quant_stride], r14
    mov     [rel bb_quant_k], r15
    lea     rdi, [rel bb_quant_slice]
    mov     rsi, [rel bb_n]
    call    tp_run_tokens
    mov     rax, [rel bb_n]
    mov     [rel q8b_n], rax            ; workers now run the batched kernel
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, rbp
    mov     rcx, [rsp]
    mov     r8,  r15
    call    tp_matmul_q8_0
    mov     qword [rel q8b_n], 0

    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%ifndef QWEN35
; ----------------------------------------------------------------------------
; void transformer_forward_batch(const uint32 *tokens, uint64 pos0, uint64 B,
;                                int compute_logits)
; Forward pass for B (<= PREFILL_BATCH_MAX) consecutive tokens at positions
; pos0 .. pos0+B-1, layer by layer: the 7 weight matrices of each layer are
; streamed once for all B tokens (bb_matmul), per-token ops (norms, RoPE,
; KV store, causal attention over 0..pos0+b) reuse the 1-token routines, so
; every token's result is bit-identical to transformer_forward. Logits are
; computed only for the last token (into CTX_BUF_LOGITS), when requested.
; ----------------------------------------------------------------------------
transformer_forward_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 216
    ; [rsp + 0]   = pos0             [rsp + 128] = tokens
    ; [rsp + 8]   = compute_logits   [rsp + 136] = B
    ; [rsp + 16]  = layer l          [rsp + 144] = b (token loop)
    ; [rsp + 24 .. 104] = layer ptrs [rsp + 152] = SX   (dim * 4)
    ; [rsp + 112] = att_scale (f32)  [rsp + 160] = SQKV ((q + 2kv) * 4)
    ; [rsp + 116] = gqa_ratio (u32)  [rsp + 168] = SATT (q_dim * 4)
    ; [rsp + 120] = layer_kv_base    [rsp + 176] = SGU  (2 * hidden * 4)
    ;                                [rsp + 184] = SCS  ((head_dim / 2) * 4)
    ;                                [rsp + 192] = saved CTX_BUF_Q
    ;                                [rsp + 200] = saved CTX_BUF_ATT_OUT
    mov     [rsp + 0], rsi
    mov     [rsp + 8], rcx
    mov     [rsp + 128], rdi
    mov     [rsp + 136], rdx
    mov     [rel bb_n], rdx
    lea     rbx, [rel g_ctx]

    mov     rax, [rbx + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel t_one]
    vdivss  xmm1, xmm1, xmm0
    vmovss  [rsp + 112], xmm1           ; att_scale = 1 / sqrt(head_dim)
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [rsp + 116], eax            ; gqa_ratio

    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    mov     [rsp + 152], rax
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    mov     [rsp + 160], rax
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    mov     [rsp + 168], rax
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3
    mov     [rsp + 176], rax
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 1
    mov     [rsp + 184], rax
    mov     rax, [rbx + CTX_BUF_Q]
    mov     [rsp + 192], rax
    mov     rax, [rbx + CTX_BUF_ATT_OUT]
    mov     [rsp + 200], rax

    ; 1. Per token: embedding row -> BX[b], RoPE cos/sin for pos0 + b
    xor     r12d, r12d
.emb_lp:
    cmp     r12, [rsp + 136]
    jae     .emb_done
    mov     rax, [rsp + 128]
    mov     edi, [rax + r12 * 4]        ; token id
    mov     rax, [rbx + CTX_DIM]
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rdx, rax
    shr     rdx, cl
    add     rdx, rax                    ; emb_row_stride
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, r12
    imul    rsi, [rsp + 152]
    add     rsi, [rbx + CTX_BB_X]
    mov     rdx, rax
    call    dequant_row_q8_0

    mov     rdi, r12
    imul    rdi, [rsp + 184]
    mov     rsi, rdi
    add     rdi, [rbx + CTX_BB_COS]
    add     rsi, [rbx + CTX_BB_SIN]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1
    mov     r8,  [rsp + 0]
    add     r8,  r12                    ; pos0 + b
    call    compute_rope_cs
    inc     r12
    jmp     .emb_lp
.emb_done:

    ; 2. Layers
    mov     qword [rsp + 16], 0
.layer_lp:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done
    LAYER_PTRS
    mov     rax, [rsp + 16]
    imul    rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    mov     [rsp + 120], rax            ; layer_kv_base

    ; 2a. BXB[b] = rmsnorm(BX[b], in_norm), one token range per thread.
    mov     rdi, [rbx + CTX_BB_XB]
    mov     rsi, [rbx + CTX_BB_X]
    mov     rdx, [rsp + 24]
    mov     rcx, [rsp + 152]
    mov     r8,  [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    bb_parallel_rmsnorm

    ; 2b. Fused Q|K|V for all tokens: BQKV[b] = Wqkv @ BXB[b]
    mov     rdi, [rsp + 56]
    mov     rsi, [rbx + CTX_BB_XB]
    mov     rdx, [rsp + 152]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_BB_QKV]
    mov     r9,  [rsp + 160]
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    call    bb_matmul

%if HAVE_ATTN_BATCH
    cmp     qword [rbx + CTX_MAX_SEQ], 16384
    ja      .att_tok_old

    mov     rax, [rbx + CTX_BB_QKV]
    mov     [rel bb_attn_qkv], rax
    mov     rax, [rsp + 160]
    mov     [rel bb_attn_sqkv], rax
    mov     rax, [rbx + CTX_BB_ATT]
    mov     [rel bb_attn_att], rax
    mov     rax, [rsp + 168]
    mov     [rel bb_attn_satt], rax
    mov     rax, [rsp + 120]
    mov     [rel bb_attn_layer_kv_base], rax
    mov     rax, [rsp + 0]
    mov     [rel bb_attn_pos0], rax
    mov     rax, [rsp + 32]
    mov     [rel bb_attn_q_norm], rax
    mov     rax, [rsp + 40]
    mov     [rel bb_attn_k_norm], rax
    mov     rax, [rsp + 184]
    mov     [rel bb_attn_rope_stride], rax
    mov     edx, [rsp + 116]
    shl     rdx, 32
    mov     eax, [rsp + 112]
    or      rdx, rax
    mov     [rel bb_attn_packed], rdx

    lea     rdi, [rel bb_attn_prep_slice]
    mov     rsi, [rsp + 136]
    call    tp_run_tokens

    mov     rax, [rbx + CTX_N_HEADS]
    mov     [rel bb_attn_n_heads], rax
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    mov     [rel bb_attn_head_bytes], rcx
    imul    rax, [rsp + 136]
    lea     rdi, [rel bb_attn_head_slice]
    mov     rsi, rax
    call    tp_run_tokens
    jmp     .att_tok_done

.att_tok_old:
%endif
    ; 2c. Per token: QK-norm, RoPE, KV store at pos0 + b, causal attention
    mov     qword [rsp + 144], 0
.att_tok_lp:
    mov     rax, [rsp + 144]
    cmp     rax, [rsp + 136]
    jae     .att_tok_done
    imul    rax, [rsp + 160]
    add     rax, [rbx + CTX_BB_QKV]
    mov     rbp, rax                    ; rbp = q_b (k_b, v_b follow)

    mov     r12, rbp
    mov     r13, [rbx + CTX_N_HEADS]
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes
.qn_lp:
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [rsp + 32]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .qn_lp

    mov     r12, [rbx + CTX_Q_DIM]
    shl     r12, 2
    add     r12, rbp                    ; k_b
    mov     r13, [rbx + CTX_N_KV_HEADS]
.kn_lp:
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [rsp + 40]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .kn_lp

    mov     rsi, [rsp + 144]
    imul    rsi, [rsp + 184]
    mov     rdx, rsi
    add     rsi, [rbx + CTX_BB_COS]
    add     rdx, [rbx + CTX_BB_SIN]
    mov     rdi, rbp
    mov     rcx, [rbx + CTX_N_HEADS]
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2

    mov     rsi, [rsp + 144]
    imul    rsi, [rsp + 184]
    mov     rdx, rsi
    add     rsi, [rbx + CTX_BB_COS]
    add     rdx, [rbx + CTX_BB_SIN]
    mov     rdi, [rbx + CTX_Q_DIM]
    shl     rdi, 2
    add     rdi, rbp                    ; k_b
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2

    ; KV store: cache[l, kv_h, pos0 + b, head_dim] (head-major)
    mov     rax, [rsp + 120]
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes
    mov     r15, [rbx + CTX_MAX_SEQ]
    imul    r15, r14                    ; kv_head_stride
    mov     rcx, [rsp + 0]
    add     rcx, [rsp + 144]
    imul    rcx, r14
    add     rax, rcx
    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     rsi, [rbx + CTX_Q_DIM]
    shl     rsi, 2
    add     rsi, rbp                    ; k_b
    mov     r8,  [rbx + CTX_KV_DIM]
    shl     r8,  2
    add     r8,  rsi                    ; v_b
    mov     r12, [rbx + CTX_N_KV_HEADS]
.kvh_lp:
    xor     r9d, r9d
.kvc_lp:
    cmp     r9, r14
    jae     .kvh_next
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
    jmp     .kvc_lp
.kvh_next:
    add     rsi, r14
    add     r8,  r14
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kvh_lp

    ; Attention reads q from CTX_BUF_Q and writes CTX_BUF_ATT_OUT: point
    ; both at this token's slots (restored after the token loop).
    mov     [rbx + CTX_BUF_Q], rbp
    mov     rax, [rsp + 144]
    imul    rax, [rsp + 168]
    add     rax, [rbx + CTX_BB_ATT]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    mov     rdi, [rsp + 120]
    mov     rsi, [rsp + 0]
    add     rsi, [rsp + 144]            ; pos0 + b
    mov     edx, [rsp + 116]
    shl     rdx, 32
    mov     eax, [rsp + 112]
    or      rdx, rax
    mov     rcx, [rbx + CTX_N_HEADS]
    call    tp_gqa_attn

    inc     qword [rsp + 144]
    jmp     .att_tok_lp
.att_tok_done:
    mov     rax, [rsp + 192]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rsp + 200]
    mov     [rbx + CTX_BUF_ATT_OUT], rax

    ; 2d. Output projection BXB[b] = Wo @ BATT[b]; BX[b] += BXB[b]
    mov     rdi, [rsp + 80]
    mov     rsi, [rbx + CTX_BB_ATT]
    mov     rdx, [rsp + 168]
    mov     rcx, [rbx + CTX_Q_DIM]
    mov     r8,  [rbx + CTX_BB_XB]
    mov     r9,  [rsp + 152]
    mov     rax, [rbx + CTX_DIM]
    call    bb_matmul
    call    bb_residual

    ; 2e. BXB[b] = rmsnorm(BX[b], post_norm)
    mov     rdi, [rbx + CTX_BB_XB]
    mov     rsi, [rbx + CTX_BB_X]
    mov     rdx, [rsp + 48]
    mov     rcx, [rsp + 152]
    mov     r8,  [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    bb_parallel_rmsnorm

    ; 2f. Fused gate|up: BGU[b] = Wgu @ BXB[b]; SwiGLU in place per token
    mov     rdi, [rsp + 88]
    mov     rsi, [rbx + CTX_BB_XB]
    mov     rdx, [rsp + 152]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_BB_GU]
    mov     r9,  [rsp + 176]
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    add     rax, rax
    call    bb_matmul

    mov     rdi, [rbx + CTX_BB_GU]
    mov     rsi, [rsp + 176]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    call    bb_parallel_silu

    ; 2g. Down projection BXB[b] = Wdown @ gate_b; BX[b] += BXB[b]
    mov     rdi, [rsp + 104]
    mov     rsi, [rbx + CTX_BB_GU]
    mov     rdx, [rsp + 176]
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    mov     r8,  [rbx + CTX_BB_XB]
    mov     r9,  [rsp + 152]
    mov     rax, [rbx + CTX_DIM]
    call    bb_matmul
    call    bb_residual

    inc     qword [rsp + 16]
    jmp     .layer_lp

.layers_done:
    cmp     qword [rsp + 8], 0
    je      .done

    ; 3. Last token only: BX[B-1] -> CTX_BUF_X, final RMSNorm + tied LM head
    mov     rsi, [rsp + 136]
    dec     rsi
    imul    rsi, [rsp + 152]
    add     rsi, [rbx + CTX_BB_X]
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rcx, [rbx + CTX_DIM]
    rep     movsd

    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    mov     rdi, [rbx + CTX_LMHEAD_PTR] ; lm_head (== embed when tied)
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_q8_0

.done:
    add     rsp, 216
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; Internal: for b in [0, bb_n): BX[b] += BXB[b]  (rbx = &g_ctx)
bb_residual:
    mov     rdx, [rbx + CTX_DIM]
    shl     rdx, 2                      ; SX
    mov     rcx, [rbx + CTX_DIM]
    mov     rdi, [rbx + CTX_BB_X]
    mov     rsi, [rbx + CTX_BB_XB]
    jmp     bb_parallel_residual
%endif

%ifdef QWEN35
; ----------------------------------------------------------------------------
; void l2norm128(float *x /*rdi*/):  x *= 1/sqrt(sum(x^2) + 1e-6)   (n = 128)
; ----------------------------------------------------------------------------
l2norm128:
    push    rbx
    mov     rbx, rdi
    mov     rsi, rdi
    mov     edx, 128
    call    dot_f32_avx2                ; xmm0 = sum(x^2)
    vaddss  xmm0, xmm0, [rel t_l2eps]
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel t_one]
    vdivss  xmm0, xmm1, xmm0
    mov     rdi, rbx
    mov     esi, 128
    call    scale_f32_avx2
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void deltanet_layer(const u64 *slots /*rdi: 12 absolute descriptor-slot pointers*/, u64 lin_ord /*rsi*/)
; Gated DeltaNet mixer, BSP only. In: BUF_XB = normed input. Out: BUF_XB = out_proj result
; (residual not added). Slots: 2 W_proj[qkv|z] 3 W_out 6 conv_w 7 negExpA 8 dt_bias 9 gnorm_w 10 W_b 11 W_a.
; ----------------------------------------------------------------------------
deltanet_layer:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                     ; 6 pushes + 56 + ret = 112 -> 16B aligned
    ; [rsp + 24] dec f32, [rsp + 28] beta f32, [rsp + 32] sp f64, [rsp + 40] qscale f32, [rsp + 48] row bytes
    lea     rbx, [rel g_ctx]
    mov     rbp, rdi
    mov     r13, rsi                    ; lin_ord

    ; q scale = (float)(1.0 / sqrt(Dk))   (f64 math, as in the numpy reference)
    vcvtsi2sd xmm0, xmm0, qword [rbx + CTX_LIN_DIM]
    vsqrtsd xmm0, xmm0, xmm0
    vmovsd  xmm1, [rel d_one]
    vdivsd  xmm1, xmm1, xmm0
    vcvtsd2ss xmm1, xmm1, xmm1
    vmovss  [rsp + 40], xmm1

    ; [qkv | z] = W_proj @ xb  (one fused matmul)
    mov     rdi, [rbp + 8*2]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_Q]
    mov     rcx, [rbx + CTX_CONV_DIM]
    add     rcx, [rbx + CTX_VAL_DIM]
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_q8_0

    ; a[h] = W_a[h] . xb, b[h] = W_b[h] . xb  (fp32 weights, fp32 dots) -> MISC[0..], MISC[128..]
    mov     r14, [rbp + 8*11]           ; W_a row ptr
    mov     r15, [rbp + 8*10]           ; W_b row ptr
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    mov     [rsp + 48], rax             ; row bytes
    xor     r12d, r12d
.ab_lp:
    cmp     r12, [rbx + CTX_LIN_HEADS]
    jae     .ab_done
    mov     rdi, r14
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    dot_f32_avx2
    mov     rax, [rbx + CTX_BUF_MISC]
    vmovss  [rax + r12*4], xmm0
    mov     rdi, r15
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    dot_f32_avx2
    mov     rax, [rbx + CTX_BUF_MISC]
    vmovss  [rax + 128 + r12*4], xmm0
    add     r14, [rsp + 48]
    add     r15, [rsp + 48]
    inc     r12
    jmp     .ab_lp
.ab_done:

    ; causal depthwise conv (k=4) over the 6144 qkv channels, then SiLU
    mov     rsi, [rbx + CTX_CONV_DIM]
    imul    rsi, r13
    imul    rsi, 12                     ; lin_ord * conv_dim * 3 rows * 4 B
    add     rsi, [rbx + CTX_BUF_DN_CONV]
    mov     rdi, [rbx + CTX_BUF_Q]
    mov     rdx, [rbp + 8*6]
    mov     rcx, [rbx + CTX_CONV_DIM]
    call    conv4_step_avx2
    mov     rdi, [rbx + CTX_BUF_Q]
    mov     rsi, [rbx + CTX_BUF_ONES]
    mov     rdx, [rbx + CTX_CONV_DIM]
    call    silu_mul_avx2

    ; heads are independent: l2norm, g/beta, recurrence, gated rmsnorm -> BUF_ATT_OUT (SMP job kind K=1)
    lea     rax, [rel g_dn_job]
    mov     [rax + 0], r13              ; lin_ord
    mov     rcx, [rbp + 8*7]
    mov     [rax + 8], rcx              ; negExpA
    mov     rcx, [rbp + 8*8]
    mov     [rax + 16], rcx             ; dt_bias
    mov     rcx, [rbp + 8*9]
    mov     [rax + 24], rcx             ; gnorm_w
    mov     ecx, [rsp + 40]
    mov     [rax + 32], ecx             ; q scale
    mov     rdi, [rbx + CTX_LIN_HEADS]
%ifdef BARE_METAL
    call    tp_deltanet
%else
    mov     rsi, rdi
    xor     edi, edi
    call    deltanet_heads_range
%endif
    mov     r14, [rbx + CTX_CONV_DIM]
    shl     r14, 2
    add     r14, [rbx + CTX_BUF_Q]      ; z region
    mov     rdi, r14
    mov     rsi, [rbx + CTX_BUF_ATT_OUT]
    mov     rdx, [rbx + CTX_VAL_DIM]
    call    silu_mul_avx2               ; z = silu(z) * on

    mov     rdi, [rbp + 8*3]            ; out_proj
    mov     rsi, r14
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_VAL_DIM]
    call    tp_matmul_q8_0

    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret


; ----------------------------------------------------------------------------
; void deltanet_heads_range(uint64 h0 /*rdi*/, uint64 h1 /*rsi*/)   (thread-safe, heads are independent)
; Per head h in [h0,h1): l2norm q,k ; g, beta ; state recurrence ; gated-norm rmsnorm -> BUF_ATT_OUT[h*128].
; Job parameters from g_dn_job (written by deltanet_layer), the rest from g_ctx.
; ----------------------------------------------------------------------------
deltanet_heads_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 584                    ; 6 pushes + 584 + ret = 640 -> 16B aligned
    ; [rsp + 0] dec f32, [rsp + 4] beta f32, [rsp + 64..575] delta scratch
    lea     rbx, [rel g_ctx]
    lea     rbp, [rel g_dn_job]
    mov     r12, rdi                    ; h
    mov     [rsp + 8], rsi              ; h1
    mov     r13, [rbp + 0]              ; lin_ord
.hd_lp:
    cmp     r12, [rsp + 8]
    jae     .hd_done
    mov     r14, r12
    shl     r14, 9                      ; h * 128 * 4
    add     r14, [rbx + CTX_BUF_Q]      ; q_h
    mov     r15, [rbx + CTX_VAL_DIM]    ; key_dim == value_dim
    shl     r15, 2
    add     r15, r14                    ; k_h
    mov     rdi, r14
    call    l2norm128
    mov     rdi, r14
    mov     esi, 128
    vmovss  xmm0, [rbp + 32]
    call    scale_f32_avx2
    mov     rdi, r15
    call    l2norm128

    ; sp = a + dt_bias ; softplus = sp > 20 ? sp : log(1 + exp(sp))  (f64)
    mov     rax, [rbx + CTX_BUF_MISC]
    vmovss  xmm0, [rax + r12*4]
    vcvtss2sd xmm0, xmm0, xmm0
    mov     rax, [rbp + 16]
    vmovss  xmm1, [rax + r12*4]
    vcvtss2sd xmm1, xmm1, xmm1
    vaddsd  xmm0, xmm0, xmm1
    vucomisd xmm0, [rel d_twenty]
    ja      .sp_done                    ; softplus(sp) = sp
    call    exp_f64
    vaddsd  xmm0, xmm0, [rel d_one]
    call    log_f64
.sp_done:
    mov     rax, [rbp + 8]
    vmovss  xmm1, [rax + r12*4]
    vcvtss2sd xmm1, xmm1, xmm1          ; negExpA[h] = -exp(A_log)
    vmulsd  xmm0, xmm0, xmm1            ; g
    call    exp_f64
    vcvtsd2ss xmm0, xmm0, xmm0
    vmovss  [rsp + 0], xmm0             ; dec = exp(g)
    mov     rax, [rbx + CTX_BUF_MISC]
    vmovss  xmm0, [rax + 128 + r12*4]
    vcvtss2sd xmm0, xmm0, xmm0
    vxorpd  xmm0, xmm0, [rel d_signmask]
    call    exp_f64                     ; exp(-b)
    vaddsd  xmm0, xmm0, [rel d_one]
    vmovsd  xmm1, [rel d_one]
    vdivsd  xmm1, xmm1, xmm0
    vcvtsd2ss xmm1, xmm1, xmm1
    vmovss  [rsp + 4], xmm1             ; beta = sigmoid(b)

    mov     rdi, r13
    imul    rdi, [rbx + CTX_LIN_HEADS]
    add     rdi, r12
    shl     rdi, 16                     ; (lin_ord*H + h) * 64 KiB
    add     rdi, [rbx + CTX_BUF_DN_STATE]
    mov     rsi, r14                    ; q
    mov     rdx, r15                    ; k
    mov     rcx, [rbx + CTX_VAL_DIM]
    shl     rcx, 2
    add     rcx, r15                    ; v_h
    mov     r8, r12
    shl     r8, 9
    add     r8, [rbx + CTX_BUF_ATT_OUT]
    mov     r14, r8                     ; o_h
    lea     r9, [rsp + 64]
    vmovss  xmm0, [rsp + 0]
    vmovss  xmm1, [rsp + 4]
    call    deltanet_head_avx2

    ; gated norm part 1: o_h = rmsnorm(o_h) * w  (the silu(z) factor is applied after the join)
    mov     rdi, r14
    mov     rsi, r14
    mov     rdx, [rbp + 24]
    mov     ecx, 128
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    inc     r12
    jmp     .hd_lp
.hd_done:
    add     rsp, 584
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if PREFILL_BATCHED
; ----------------------------------------------------------------------------
; void transformer_forward_batch(const uint32 *tokens, uint64 pos0, uint64 B,
;                                int compute_logits)              [QWEN35]
; Layer-wise Qwen3.5 prefill.  Dense projections and the MLP run for all B
; tokens through bb_matmul; the recurrent DeltaNet mixer stays sequential,
; token by token, because its state and short convolution depend on order.
; Full-attention layers use the same per-token QK-norm/RoPE/KV/attention code
; as transformer_forward.  Results are therefore bit-identical to --no-batch
; (or batch=1 in the bare-metal kernel).
; ----------------------------------------------------------------------------
transformer_forward_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 296                    ; 6 pushes + 296 + ret = 352 -> 16B aligned
    ; [0] pos0             [8] compute_logits   [16] layer
    ; [24] layer type      [32] lin_ord           [40] full_ord
    ; [48] layer_kv_base   [56] att_scale (f32)  [60] gqa_ratio (u32)
    ; [64] tokens          [72] B                 [80] b
    ; [88] SX              [96] SQKV              [104] SATT
    ; [112] SROPE          [120] saved Q          [128] saved ATT
    ; [136..232] descriptor slots [240] desc      [248] qbase
    ; [256] saved COS      [264] saved SIN        [272] reserved
    mov     [rsp + 0], rsi
    mov     [rsp + 8], rcx
    mov     [rsp + 64], rdi
    mov     [rsp + 72], rdx
    mov     [rel bb_n], rdx
    lea     rbx, [rel g_ctx]
    cld

    mov     rax, [rbx + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel t_one]
    vdivss  xmm1, xmm1, xmm0
    vmovss  [rsp + 56], xmm1
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [rsp + 60], eax

    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    mov     [rsp + 88], rax             ; SX
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_GATE_DIM]
    mov     rcx, [rbx + CTX_CONV_DIM]
    add     rcx, [rbx + CTX_VAL_DIM]
    cmp     rax, rcx
    cmovb   rax, rcx
    shl     rax, 2
    mov     [rsp + 96], rax             ; SQKV
    mov     rax, [rbx + CTX_Q_DIM]
    cmp     rax, [rbx + CTX_VAL_DIM]
    cmovb   rax, [rbx + CTX_VAL_DIM]
    shl     rax, 2
    mov     [rsp + 104], rax            ; SATT
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 1
    mov     [rsp + 112], rax            ; one cos/sin table
    mov     rax, [rbx + CTX_BUF_Q]
    mov     [rsp + 120], rax
    mov     rax, [rbx + CTX_BUF_ATT_OUT]
    mov     [rsp + 128], rax
    mov     rax, [rbx + CTX_BUF_COS]
    mov     [rsp + 256], rax
    mov     rax, [rbx + CTX_BUF_SIN]
    mov     [rsp + 264], rax

    ; Embeddings and per-position RoPE tables.
    xor     r12d, r12d
.emb_lp:
    cmp     r12, [rsp + 72]
    jae     .emb_done
    mov     rax, [rsp + 64]
    mov     edi, [rax + r12*4]
    mov     rax, [rbx + CTX_DIM]
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rdx, rax
    shr     rdx, cl
    add     rdx, rax
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, r12
    imul    rsi, [rsp + 88]
    add     rsi, [rbx + CTX_BB_X]
    mov     rdx, [rbx + CTX_DIM]
    call    dequant_row_q8_0

    mov     rdi, r12
    imul    rdi, [rsp + 112]
    mov     rsi, rdi
    add     rdi, [rbx + CTX_BB_COS]
    add     rsi, [rbx + CTX_BB_SIN]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     rcx, [rbx + CTX_ROT_DIM]
    shr     rcx, 1
    mov     r8, [rsp + 0]
    add     r8, r12
    call    compute_rope_cs
    inc     r12
    jmp     .emb_lp
.emb_done:

    mov     qword [rsp + 16], 0
    mov     qword [rsp + 32], 0
    mov     qword [rsp + 40], 0
.layer_lp:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done

    imul    rax, rax, DESC_STRIDE
    add     rax, [rbx + CTX_LAYER_TABLE]
    mov     [rsp + 240], rax
    mov     ecx, [rax + DESC_TYPE]
    mov     [rsp + 24], rcx
    mov     rdx, [rbx + CTX_MMAP_BASE]
%assign qbi 0
%rep N_DESC_SLOTS
    mov     rcx, [rax + DESC_OFFS + 8*qbi]
    add     rcx, rdx
    mov     [rsp + 136 + 8*qbi], rcx
%assign qbi qbi+1
%endrep

    ; Input RMSNorm for every token.
    mov     rdi, [rbx + CTX_BB_XB]
    mov     rsi, [rbx + CTX_BB_X]
    mov     rdx, [rsp + 136]
    mov     rcx, [rsp + 88]
    mov     r8,  [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    bb_parallel_rmsnorm

    cmp     qword [rsp + 24], LAYER_TYPE_LINEAR_ATTN
    jne     .full_attn

    ; Recurrent DeltaNet: one token at a time, in order.
    xor     r12d, r12d
.dn_tok_lp:
    cmp     r12, [rsp + 72]
    jae     .dn_done
    mov     rsi, r12
    imul    rsi, [rsp + 88]
    add     rsi, [rbx + CTX_BB_XB]
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    rep     movsd

    mov     rax, r12
    imul    rax, [rsp + 96]
    add     rax, [rbx + CTX_BB_QKV]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, r12
    imul    rax, [rsp + 104]
    add     rax, [rbx + CTX_BB_ATT]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    lea     rdi, [rsp + 136]
    mov     rsi, [rsp + 32]
    call    deltanet_layer

    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdi, r12
    imul    rdi, [rsp + 88]
    add     rdi, [rbx + CTX_BB_XB]
    mov     rcx, [rbx + CTX_DIM]
    rep     movsd

    mov     rax, r12
    imul    rax, [rsp + 88]
    mov     rdi, rax
    mov     rsi, rax
    add     rdi, [rbx + CTX_BB_X]
    add     rsi, [rbx + CTX_BB_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    inc     r12
    jmp     .dn_tok_lp
.dn_done:
    inc     qword [rsp + 32]
    mov     rax, [rsp + 120]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rsp + 128]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    jmp     .post_attn

.full_attn:
    ; One fused Q|K|V|gate projection for all tokens.
    mov     rdi, [rsp + 136 + 2*8]
    mov     rsi, [rbx + CTX_BB_XB]
    mov     rdx, [rsp + 88]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_BB_QKV]
    mov     r9,  [rsp + 96]
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_GATE_DIM]
    call    bb_matmul

    mov     rax, [rsp + 40]
    imul    rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    mov     [rsp + 48], rax             ; layer_kv_base

    xor     r12d, r12d
.ft_tok_lp:
    cmp     r12, [rsp + 72]
    jae     .ft_tok_done
    mov     rbp, r12
    imul    rbp, [rsp + 96]
    add     rbp, [rbx + CTX_BB_QKV]

    ; QK RMSNorm, per head, in place.
    mov     r13, rbp
    mov     r14, [rbx + CTX_N_HEADS]
    mov     r15, [rbx + CTX_HEAD_DIM]
    shl     r15, 2
.qn_lp:
    mov     rdi, r13
    mov     rsi, r13
    mov     rdx, [rsp + 136 + 6*8]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r13, r15
    dec     r14
    jnz     .qn_lp

    mov     r13, [rbx + CTX_Q_DIM]
    shl     r13, 2
    add     r13, rbp
    mov     r14, [rbx + CTX_N_KV_HEADS]
.kn_lp:
    mov     rdi, r13
    mov     rsi, r13
    mov     rdx, [rsp + 136 + 7*8]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r13, r15
    dec     r14
    jnz     .kn_lp

    ; Point the split-half RoPE helper at this token's tables.
    mov     rax, r12
    imul    rax, [rsp + 112]
    mov     rcx, rax
    add     rcx, [rbx + CTX_BB_COS]
    mov     [rbx + CTX_BUF_COS], rcx
    add     rax, [rbx + CTX_BB_SIN]
    mov     [rbx + CTX_BUF_SIN], rax

    mov     rdi, rbp
    mov     rcx, [rbx + CTX_N_HEADS]
    call    rope_heads
    mov     rdi, [rbx + CTX_Q_DIM]
    shl     rdi, 2
    add     rdi, rbp
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    call    rope_heads

    ; Store K/V head-major at cache[full_ord, kv_h, pos0 + b].
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2                      ; head_bytes
    mov     rax, [rsp + 0]
    add     rax, r12
    imul    rax, rcx
    add     rax, [rsp + 48]
    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     rsi, [rbx + CTX_Q_DIM]
    shl     rsi, 2
    add     rsi, rbp                    ; k
    mov     r8, [rbx + CTX_KV_DIM]
    shl     r8, 2
    add     r8, rsi                     ; v
    mov     r9, [rbx + CTX_MAX_SEQ]
    imul    r9, rcx                     ; kv_head_stride
    mov     r10, [rbx + CTX_N_KV_HEADS]
.kv_h_lp:
    xor     r11d, r11d
.kv_c_lp:
    cmp     r11, rcx
    jae     .kv_h_next
    vmovups ymm0, [rsi + r11]
    vmovups ymm1, [r8 + r11]
    vmovups [rdi + r11], ymm0
    vmovups [rdx + r11], ymm1
    add     r11, 32
    jmp     .kv_c_lp
.kv_h_next:
    add     rsi, rcx
    add     r8, rcx
    add     rdi, r9
    add     rdx, r9
    dec     r10
    jnz     .kv_h_lp

    mov     [rbx + CTX_BUF_Q], rbp
    mov     rax, r12
    imul    rax, [rsp + 104]
    add     rax, [rbx + CTX_BB_ATT]
    mov     [rbx + CTX_BUF_ATT_OUT], rax

    ; Attention over the full cache; two GQA heads per item when the ratio is even.
    mov     eax, [rsp + 60]
    not     eax
    and     eax, 1
    mov     [rel ga_pair], rax
    mov     rcx, [rbx + CTX_N_HEADS]
    test    eax, eax
    jz      .ga_single
    shr     rcx, 1
.ga_single:
    mov     edx, [rsp + 60]
    shl     rdx, 32
    mov     eax, [rsp + 56]
    or      rdx, rax
    mov     rdi, [rsp + 48]
    mov     rsi, [rsp + 0]
    add     rsi, r12
    call    tp_gqa_attn
    mov     qword [rel ga_pair], 0

    ; Output gate: att_out *= sigmoid(gate).
    cmp     qword [rbx + CTX_GATE_DIM], 0
    je      .no_gate
    mov     rsi, [rbx + CTX_Q_DIM]
    shl     rsi, 2
    add     rsi, rbp
    mov     rcx, [rbx + CTX_KV_DIM]
    shl     rcx, 2
    add     rsi, rcx
    add     rsi, rcx
    mov     rdi, [rbx + CTX_BUF_ATT_OUT]
    mov     rdx, [rbx + CTX_Q_DIM]
    call    sigmoid_mul_avx2
.no_gate:
    inc     r12
    jmp     .ft_tok_lp
.ft_tok_done:

    mov     rax, [rsp + 120]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rsp + 128]
    mov     [rbx + CTX_BUF_ATT_OUT], rax

    ; Output projection and residual for all tokens.
    mov     rdi, [rsp + 136 + 3*8]
    mov     rsi, [rbx + CTX_BB_ATT]
    mov     rdx, [rsp + 104]
    mov     rcx, [rbx + CTX_Q_DIM]
    mov     r8,  [rbx + CTX_BB_XB]
    mov     r9,  [rsp + 88]
    mov     rax, [rbx + CTX_DIM]
    call    bb_matmul
    call    bb_residual
    inc     qword [rsp + 40]

.post_attn:
    ; Post-attention RMSNorm for all tokens.
    mov     rdi, [rbx + CTX_BB_XB]
    mov     rsi, [rbx + CTX_BB_X]
    mov     rdx, [rsp + 144]
    mov     rcx, [rsp + 88]
    mov     r8,  [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    bb_parallel_rmsnorm

    ; Fused gate|up for all tokens.
    mov     rdi, [rsp + 136 + 4*8]
    mov     rsi, [rbx + CTX_BB_XB]
    mov     rdx, [rsp + 88]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_BB_GU]
    mov     r9,  [rbx + CTX_HIDDEN_DIM]
    shl     r9, 3
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    add     rax, rax
    call    bb_matmul

    mov     rdi, [rbx + CTX_BB_GU]
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
    shl     rsi, 3
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    call    bb_parallel_silu

    ; Down projection and residual for all tokens.
    mov     rdi, [rsp + 136 + 5*8]
    mov     rsi, [rbx + CTX_BB_GU]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    shl     rdx, 3
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    mov     r8,  [rbx + CTX_BB_XB]
    mov     r9,  [rsp + 88]
    mov     rax, [rbx + CTX_DIM]
    call    bb_matmul
    call    bb_residual

    inc     qword [rsp + 16]
    jmp     .layer_lp

.layers_done:
    cmp     qword [rsp + 8], 0
    je      .done

    mov     rsi, [rsp + 72]
    dec     rsi
    imul    rsi, [rsp + 88]
    add     rsi, [rbx + CTX_BB_X]
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rcx, [rbx + CTX_DIM]
    rep     movsd

    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     rdi, [rbx + CTX_LMHEAD_PTR]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_q8_0

.done:
    mov     rax, [rsp + 120]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rsp + 128]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    mov     rax, [rsp + 256]
    mov     [rbx + CTX_BUF_COS], rax
    mov     rax, [rsp + 264]
    mov     [rbx + CTX_BUF_SIN], rax
    add     rsp, 296
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif
%endif
%if FAST_Q8
; ----------------------------------------------------------------------------
; void gqa_attn_range(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
;                     uint64 h0, uint64 h1)
; rdi = layer_kv_base, rsi = pos, rdx = (gqa_ratio << 32) | att_scale_bits,
; rcx = h0, r8 = h1
; Thread-safe parallel GQA attention over contiguous cache[l, kv_h, pos, hd].
; ----------------------------------------------------------------------------
gqa_attn_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
%if SSE2
    sub     rsp, 40                     ; 6 pushes(48) + 40 + ret(8) = 96 (16B aligned)
%else
    sub     rsp, 72                     ; 6 pushes(48) + 72 + ret(8) = 128 (16B aligned)
%endif
    ; [rsp + 0]  = layer_kv_base
    ; [rsp + 8]  = pos
    ; [rsp + 16] = att_scale (f32)
    ; [rsp + 20] = gqa_ratio (u32)
    ; [rsp + 24] = h1
    ; [rsp + 32] = kv_head_stride (max_seq * head_dim * 4)
    ; [rsp + 40] = head (pair items), [rsp + 48] / [rsp + 56] = scores of h + 1 / h

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], edx             ; att_scale bits
    shr     rdx, 32
    mov     [rsp + 20], edx             ; gqa_ratio
    mov     [rsp + 24], r8              ; h1

    lea     rbx, [rel g_ctx]
    mov     rbp, [rbx + CTX_HEAD_DIM]
    shl     rbp, 2                      ; rbp = head_bytes (step per t = 512B contiguous!)
    mov     rax, [rbx + CTX_MAX_SEQ]
    imul    rax, rbp
    mov     [rsp + 32], rax             ; kv_head_stride

    mov     r12, rcx                    ; h = h0
.h_lp:
    cmp     r12, [rsp + 24]
    jae     .h_done
%if SSE2 == 0
    cmp     qword [rel ga_pair], 0
    jne     .p_item
%endif

    ; kv_h = h / gqa_ratio; r13 = layer_kv_base + kv_h * kv_head_stride
    mov     eax, r12d
    xor     edx, edx
    div     dword [rsp + 20]
    imul    rax, [rsp + 32]
    add     rax, [rsp + 0]
    mov     r13, rax

    ; q_head = buf_q + h * head_bytes
    mov     rax, r12
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax

    ; Private score buffer scr_h = buf_att_scr + h * max_seq * 4
    mov     r11, r12
    imul    r11, [rbx + CTX_MAX_SEQ]
    shl     r11, 2
    add     r11, [rbx + CTX_BUF_ATT_SCR]

    ; Scores[0..pos]: dot(q_head, k_cache[l, kv_h, t]) * att_scale
    mov     r15, [rbx + CTX_BUF_K_CACHE]
    add     r15, r13
    xor     ecx, ecx
.sc_lp:
    cmp     rcx, [rsp + 8]
    ja      .sc_done
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    dot_f32_avx2
    pop     r11
    pop     rcx
    vmulss  xmm0, xmm0, [rsp + 16]
    vmovss  [r11 + rcx*4], xmm0
    add     r15, rbp                    ; contiguous +512B!
    inc     rcx
    jmp     .sc_lp

.sc_done:
    push    r11
    sub     rsp, 8                      ; 16B align
    mov     rdi, r11
    mov     rsi, [rsp + 24]             ; pos (rsp+8 + 16 = rsp+24)
    inc     rsi
    call    softmax_avx2
    add     rsp, 8
    pop     r11

    ; Zero att_head = buf_att_out + h * head_bytes
    mov     rax, r12
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_ATT_OUT]
    add     r14, rax
%if SSE2
    xorps   xmm0, xmm0
%else
    vxorps  ymm0, ymm0, ymm0
%endif
    xor     eax, eax
.z_lp:
    cmp     rax, rbp
    jae     .v_acc
%if SSE2
    movups  [r14 + rax], xmm0
    movups  [r14 + rax + 16], xmm0
%else
    vmovups [r14 + rax], ymm0
%endif
    add     rax, 32
    jmp     .z_lp

.v_acc:
    mov     r15, [rbx + CTX_BUF_V_CACHE]
    add     r15, r13
    xor     ecx, ecx
.v_lp:
    cmp     rcx, [rsp + 8]
    ja      .h_next
    vmovss  xmm0, [r11 + rcx*4]
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    saxpy_f32_avx2
    pop     r11
    pop     rcx
    add     r15, rbp                    ; contiguous +512B!
    inc     rcx
    jmp     .v_lp

.h_next:
    inc     r12
    jmp     .h_lp


%if SSE2 == 0
    ; Item r12 = query heads h = 2 * r12 and h + 1 of one KV head: one pass
    ; over the cached K for both heads' scores and one over V for both
    ; outputs; per head the operations and their order are dot_f32_avx2's,
    ; softmax_avx2's and saxpy_f32_avx2's.
.p_item:
    lea     rax, [r12 + r12]
    mov     [rsp + 40], rax
    xor     edx, edx
    div     dword [rsp + 20]            ; kv_h = h / gqa_ratio
    imul    rax, [rsp + 32]
    add     rax, [rsp + 0]
    mov     r13, rax
    mov     rax, [rsp + 40]
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax                    ; q of h
    mov     r11, [rsp + 40]
    imul    r11, [rbx + CTX_MAX_SEQ]
    shl     r11, 2
    add     r11, [rbx + CTX_BUF_ATT_SCR] ; scores of h
    mov     [rsp + 56], r11
    mov     rax, [rbx + CTX_MAX_SEQ]
    lea     rax, [r11 + rax*4]
    mov     [rsp + 48], rax             ; scores of h + 1
    lea     r10, [r14 + rbp]            ; q of h + 1
    mov     r15, [rbx + CTX_BUF_K_CACHE]
    add     r15, r13
    xor     ecx, ecx
.p_sc:
    cmp     rcx, [rsp + 8]
    ja      .p_soft
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm4, ymm4, ymm4
    vxorps  ymm5, ymm5, ymm5
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7
    xor     eax, eax
.p_c:
    vmovups ymm12, [r15 + rax]
    vmovups ymm13, [r15 + rax + 32]
    vmovups ymm14, [r15 + rax + 64]
    vmovups ymm15, [r15 + rax + 96]
    VFMADD231PS ymm0, ymm12, [r14 + rax], ymm8
    VFMADD231PS ymm1, ymm13, [r14 + rax + 32], ymm8
    VFMADD231PS ymm2, ymm14, [r14 + rax + 64], ymm8
    VFMADD231PS ymm3, ymm15, [r14 + rax + 96], ymm8
    VFMADD231PS ymm4, ymm12, [r10 + rax], ymm8
    VFMADD231PS ymm5, ymm13, [r10 + rax + 32], ymm8
    VFMADD231PS ymm6, ymm14, [r10 + rax + 64], ymm8
    VFMADD231PS ymm7, ymm15, [r10 + rax + 96], ymm8
    add     rax, 128
    cmp     rax, rbp
    jb      .p_c
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmulss  xmm0, xmm0, [rsp + 16]
    vmovss  [r11 + rcx*4], xmm0
    vaddps  ymm4, ymm4, ymm5
    vaddps  ymm6, ymm6, ymm7
    vaddps  ymm4, ymm4, ymm6
    vextractf128 xmm5, ymm4, 1
    vaddps  xmm4, xmm4, xmm5
    vhaddps xmm4, xmm4, xmm4
    vhaddps xmm4, xmm4, xmm4
    vmulss  xmm4, xmm4, [rsp + 16]
    mov     rdx, [rsp + 48]
    vmovss  [rdx + rcx*4], xmm4
    add     r15, rbp
    inc     rcx
    jmp     .p_sc
.p_soft:
    mov     rdi, [rsp + 56]
    mov     rsi, [rsp + 8]
    inc     rsi
    call    softmax_avx2
    mov     rdi, [rsp + 48]
    mov     rsi, [rsp + 8]
    inc     rsi
    call    softmax_avx2
    mov     rax, [rsp + 40]
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_ATT_OUT]
    add     r14, rax                    ; out of h; out of h + 1 = r14 + rbp
    mov     r11, [rsp + 56]
    mov     r10, [rsp + 48]
    add     r13, [rbx + CTX_BUF_V_CACHE]
    xor     r8d, r8d                    ; column byte offset
.p_vc:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm4, ymm4, ymm4
    vxorps  ymm5, ymm5, ymm5
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7
    lea     r9, [r13 + r8]
    xor     ecx, ecx
.p_vt:
    vbroadcastss ymm8, [r11 + rcx*4]
    vbroadcastss ymm9, [r10 + rcx*4]
    VFMADD231PS ymm0, ymm8, [r9], ymm10
    VFMADD231PS ymm1, ymm8, [r9 + 32], ymm10
    VFMADD231PS ymm2, ymm8, [r9 + 64], ymm10
    VFMADD231PS ymm3, ymm8, [r9 + 96], ymm10
    VFMADD231PS ymm4, ymm9, [r9], ymm10
    VFMADD231PS ymm5, ymm9, [r9 + 32], ymm10
    VFMADD231PS ymm6, ymm9, [r9 + 64], ymm10
    VFMADD231PS ymm7, ymm9, [r9 + 96], ymm10
    add     r9, rbp
    inc     rcx
    cmp     rcx, [rsp + 8]
    jbe     .p_vt
    vmovups [r14 + r8], ymm0
    vmovups [r14 + r8 + 32], ymm1
    vmovups [r14 + r8 + 64], ymm2
    vmovups [r14 + r8 + 96], ymm3
    lea     rdx, [r14 + rbp]
    vmovups [rdx + r8], ymm4
    vmovups [rdx + r8 + 32], ymm5
    vmovups [rdx + r8 + 64], ymm6
    vmovups [rdx + r8 + 96], ymm7
    add     r8, 128
    cmp     r8, rbp
    jb      .p_vc
    inc     r12
    jmp     .h_lp
%endif

.h_done:
%if SSE2
    add     rsp, 40
%else
    add     rsp, 72
%endif
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

section .rodata
%ifdef QWEN35
align 16
t_one:      dd 1.0
t_l2eps:    dd 1.0e-6
align 16
d_one:      dq 1.0
d_twenty:   dq 20.0
d_signmask: dq 0x8000000000000000, 0
%else
align 4
t_one: dd 1.0
%endif

; model_check messages
me_trunc:  db "error: model file is shorter than its header says (truncated or incomplete copy)", 10, 0
me_short:  db "error: model file is shorter than the 128-byte .asmbin header", 10, 0
me_tiedhead: db "error: model header sets both tied embeddings and an lm_head offset", 10, 0
me_lmhead: db "error: lm_head offset (header off_lm_head) is not 64-byte aligned or points into the header", 10, 0
me_nohead: db "error: model header has neither tied embeddings nor an lm_head", 10, 0
me_qknorm: db "error: model header lacks the QK-norm flag: not a Qwen3 .asmbin", 10, 0
me_ht:     db "error: tokenizer merge table is not 2^19 slots", 10, 0
me_zero:   db "error: model header has a zero dimension", 10, 0
me_layers: db "error: model has more than 255 layers", 10, 0
me_mul32:  db "error: dim and hidden_dim must be multiples of 32", 10, 0
me_hd:     db "error: head_dim must be a multiple of 32", 10, 0
me_gqa:    db "error: n_heads must be a multiple of n_kv_heads", 10, 0
me_maxk:   db "error: dim, hidden_dim and n_heads*head_dim must be at most 16384", 10, 0
me_vocab:  db "error: vocab_size is too small for the Qwen3 special tokens", 10, 0
me_stride: db "error: layer_stride is smaller than one layer's tensors", 10, 0
me_range:  db "error: a tensor in the model header lies outside the file", 10, 0
me_tokhdr: db "error: tokenizer section header lies outside the file", 10, 0
me_tok:    db "error: a tokenizer table lies outside the file", 10, 0
me_tokoffs: db "error: tokenizer token offsets descend or run past the token bytes", 10, 0
%ifdef QWEN35
me_short3: db "error: model file is shorter than the 256-byte .asmbin v3 header", 10, 0
me_flags:  db "error: model header has unknown bits in flags or flags2", 10, 0
me_rot:    db "error: rot_dim must be 0 or a multiple of 16 up to head_dim", 10, 0
me_tokid:  db "error: a chat token id or the argmax limit in the v3 header is outside the vocabulary", 10, 0
me_lin:    db "error: DeltaNet layers need Hk == Hv in 1..32, Dk == Dv == 128 and conv kernel 4", 10, 0
me_ltab:   db "error: layer descriptor table lies outside the file", 10, 0
me_ltype:  db "error: unknown layer type in the descriptor table", 10, 0
me_lrange: db "error: a layer tensor in the descriptor table lies outside the file", 10, 0
%else
me_q4flag: db "error: Q4 flags are not valid on a v1/v2 .asmbin", 10, 0
me_q4:     db "error: Q4 version, mask or block size is invalid", 10, 0
me_q4embed: db "error: Q4 embedding / LM head flag is only valid when embeddings are tied", 10, 0
%endif

section .bss
alignb 64
g_ctx: resb CTX_SIZE
alignb 8
g_model_err: resq 1                    ; message of the last model_init -5
bb_n:  resq 1                           ; tokens in the current batched forward
%if HAVE_ATTN_BATCH
bb_attn_qkv:            resq 1
bb_attn_sqkv:           resq 1
bb_attn_att:            resq 1
bb_attn_satt:           resq 1
bb_attn_layer_kv_base:  resq 1
bb_attn_pos0:           resq 1
bb_attn_q_norm:         resq 1
bb_attn_k_norm:         resq 1
bb_attn_rope_stride:    resq 1
bb_attn_n_heads:        resq 1
bb_attn_head_bytes:     resq 1
bb_attn_packed:         resq 1
bb_attn_q_ptrs:         resq PREFILL_BATCH_MAX
bb_attn_out_ptrs:       resq PREFILL_BATCH_MAX
bb_attn_pos_arr:        resq PREFILL_BATCH_MAX
alignb 64
bb_attn_scratch:        resb MAX_THREADS * 65536
%endif
%if PREFILL_BATCHED
bb_quant_src:    resq 1
bb_quant_stride: resq 1
bb_quant_k:      resq 1
bb_elem_dst:     resq 1
bb_elem_src:     resq 1
bb_elem_w:       resq 1
bb_elem_stride:  resq 1
bb_elem_n:       resq 1
bb_elem_eps:     resd 1
%endif
g_prefill_batch: resd 1                 ; prefill chunk size: 0 = PREFILL_BATCH_MAX, 1 = per token
%if SSE2 == 0
ga_pair: resq 1                        ; gqa_attn_range items are pairs of heads
%endif
%ifdef QWEN35
alignb 64
g_dn_job: resq 8                  ; deltanet_layer -> deltanet_heads_range job parameters
%endif
