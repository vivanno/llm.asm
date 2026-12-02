; ============================================================================
; ctxshift.asm - context shift for a full chat context (Phase 2)
;
; When the next turn would not fit, drop the oldest whole turns instead of the
; whole conversation. Nothing is re-computed: the K/V strips of every layer and
; kv head are slid down inside the KV-cache and the stored keys are rotated back
; by the dropped distance (RoPE is a rotation, so only the angle changes).
;
; The first CS_KEEP tokens stay where they are. Qwen3 uses the first token of the
; context as an attention anchor ("attention sink"); without it the model answers
; with an empty reply. The kept head is only <|im_start|>user\n plus one token.
;
; The result is approximate: the kept tokens' deeper-layer states were computed
; while the dropped tokens were visible. (Re-reading the kept tokens instead is
; exact but needs a full prefill of them, about 1000x slower.)
;
; API (no I/O, so any phase can use it):
;   void   cs_note_turn(uint64 pos)          a user turn starts at KV position pos
;   uint64 cs_shift(uint64 chat_pos, uint64 need, uint64 pct)
;          -> rax = new chat_pos (0 = could not shift, nothing was changed),
;             rdx = number of turns dropped
;          keeps the newest whole turns that fit in pct percent of the context and
;          leave room for `need` new prompt tokens plus a margin
; ============================================================================

bits 64
default rel

%include "constants.inc"

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%define CS_KEEP     4                   ; leading tokens that always stay (attention sink)
%define CS_TURN_CAP 2048                ; turns remembered

extern g_ctx
extern compute_rope_cs
extern rope_apply_avx2

global cs_note_turn
global cs_shift

section .text

; ----------------------------------------------------------------------------
; void cs_note_turn(uint64 pos in rdi)
; pos == 0 means a fresh chat: the list starts again.
; ----------------------------------------------------------------------------
cs_note_turn:
    test    rdi, rdi
    jnz     .have
    mov     qword [rel g_cs_n], 0
.have:
    mov     rax, [rel g_cs_n]
    cmp     rax, CS_TURN_CAP
    jae     .ret
    lea     rdx, [rel g_cs_starts]
    mov     [rdx + rax*8], rdi
    inc     rax
    mov     [rel g_cs_n], rax
.ret:
    ret

; ----------------------------------------------------------------------------
; int cs_kv_shift(uint64 drop in rdi, uint64 kept in rsi)
; Positions [CS_KEEP + drop, CS_KEEP + drop + kept) move to [CS_KEEP, CS_KEEP + kept)
; in every K and V strip; the moved keys are rotated back by `drop` positions.
; Needs the head-major layout (FAST_Q8=1). Returns 1 on success, 0 if unsupported.
; Uses the RoPE cos/sin buffers as scratch. Preserves rbx, rbp, r12-r15.
; ----------------------------------------------------------------------------
cs_kv_shift:
%if FAST_Q8
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    lea     rbx, [rel g_ctx]
    mov     r12, rdi                    ; drop
    mov     r13, rsi                    ; kept
    ; cos/sin of the distance `drop`, sin negated: rotation by -drop
    mov     rdi, [rbx + CTX_BUF_COS]
    mov     rsi, [rbx + CTX_BUF_SIN]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1
    mov     r8, r12
    call    compute_rope_cs
    mov     rdi, [rbx + CTX_BUF_SIN]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1
.neg:
    xor     dword [rdi], 0x80000000
    add     rdi, 4
    dec     rcx
    jnz     .neg
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes
    mov     r15, [rbx + CTX_MAX_SEQ]
    imul    r15, r14                    ; strip stride = max_seq * head_bytes
    mov     rax, r14
    imul    rax, CS_KEEP
    mov     [rsp + 16], rax             ; byte offset of the first moved position
    mov     rax, [rbx + CTX_N_LAYERS]
    imul    rax, [rbx + CTX_N_KV_HEADS]
    mov     [rsp], rax                  ; number of (layer, kv_head) strips
    xor     ebp, ebp
.strip:
    cmp     rbp, [rsp]
    jae     .done
    mov     rax, rbp
    imul    rax, r15
    mov     [rsp + 8], rax              ; strip byte offset
    cld
    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    add     rdi, [rsp + 16]
    mov     rsi, r12
    imul    rsi, r14
    add     rsi, rdi                    ; src = dst + drop * head_bytes
    mov     rcx, r13
    imul    rcx, r14
    shr     rcx, 3
    rep movsq
    mov     rax, [rsp + 8]
    mov     rdi, [rbx + CTX_BUF_V_CACHE]
    add     rdi, rax
    add     rdi, [rsp + 16]
    mov     rsi, r12
    imul    rsi, r14
    add     rsi, rdi
    mov     rcx, r13
    imul    rcx, r14
    shr     rcx, 3
    rep movsq
    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, [rsp + 8]
    add     rdi, [rsp + 16]
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     rcx, r13                    ; one "head" per kept position
    mov     r8, [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2
    inc     rbp
    jmp     .strip
.done:
    mov     eax, 1
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%else
    xor     eax, eax
    ret
%endif

; ----------------------------------------------------------------------------
; uint64 cs_shift(uint64 chat_pos in rdi, uint64 need in rsi, uint64 pct in rdx)
; Preserves rbx, rbp, r12-r15.
; ----------------------------------------------------------------------------
cs_shift:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi                    ; chat_pos
    lea     rbx, [rel g_ctx]
%ifdef QWEN35
    ; Gated DeltaNet layers keep a recurrent state that has already absorbed
    ; the dropped turns and cannot be rolled back, and only the full-attention
    ; layers have a KV-cache: always fall back to the full reset.
    jmp     .no
%endif
    mov     rax, [rel g_cs_n]
    test    rax, rax
    jz      .no
    cmp     rax, CS_TURN_CAP
    jae     .no                         ; turn list overflowed: not trustworthy
    ; budget = min(max_seq * pct / 100, max_seq - need - 64) - CS_KEEP
    mov     rcx, rdx
    mov     rax, [rbx + CTX_MAX_SEQ]
    mul     rcx
    mov     rcx, 100
    div     rcx
    mov     r14, rax
    mov     rdx, [rbx + CTX_MAX_SEQ]
    lea     rcx, [rsi + 64]
    cmp     rdx, rcx
    jbe     .no
    sub     rdx, rcx
    cmp     r14, rdx
    cmova   r14, rdx
    cmp     r14, CS_KEEP
    jbe     .no
    sub     r14, CS_KEEP
    ; first turn whose tail (chat_pos - start) fits in the budget
    xor     ebp, ebp
    lea     rsi, [rel g_cs_starts]
.find:
    cmp     rbp, [rel g_cs_n]
    jae     .no                         ; even the last turn is too big
    mov     rax, r12
    sub     rax, [rsi + rbp*8]
    cmp     rax, r14
    jbe     .found
    inc     rbp
    jmp     .find
.found:
    mov     r15, [rsi + rbp*8]          ; start of the first kept turn
    cmp     r15, CS_KEEP
    jbe     .no                         ; nothing between the head and it to drop
    sub     r15, CS_KEEP                ; r15 = tokens dropped
    mov     r13, r12
    sub     r13, r15                    ; r13 = new chat_pos
    mov     rdi, r15
    lea     rsi, [r13 - CS_KEEP]        ; tokens that move
    call    cs_kv_shift
    test    eax, eax
    jz      .no
    ; forget the dropped turns and re-base the others
    mov     rcx, [rel g_cs_n]
    sub     rcx, rbp
    mov     [rel g_cs_n], rcx
    lea     rdi, [rel g_cs_starts]
    lea     rsi, [rdi + rbp*8]
.rebase:
    test    rcx, rcx
    jz      .ok
    mov     rax, [rsi]
    sub     rax, r15
    mov     [rdi], rax
    add     rsi, 8
    add     rdi, 8
    dec     rcx
    jmp     .rebase
.ok:
    mov     rax, r13
    mov     rdx, rbp
    jmp     .ret
.no:
    xor     eax, eax
    xor     edx, edx
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .bss
alignb 8
g_cs_n:         resq 1
g_cs_starts:    resq CS_TURN_CAP
