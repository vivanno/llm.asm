; ============================================================================
; threads.asm — Zero-libc Linux clone() + futex() thread pool for matmul_q8_0
;
; Architecture:
;   - Spawns (n_threads - 1) workers via raw SYS_clone (CLONE_VM|CLONE_FS|
;     CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD) with private mmap stacks.
;   - Lock-free cache-line-isolated completion array (tp_done_arr[tid * 64]):
;     each worker signals completion with a plain TSO release store to its own
;     64-byte cache line — eliminating cross-CCX atomic contention on EPYC!
;   - Hybrid spin-then-futex wakeup with Dekker fence: zero kernel syscalls
;     during active generation, zero idle CPU burn when paused.
;   - Deterministic 4-row-aligned static partitioning: outputs are BIT-FOR-BIT
;     identical across 1T..64T.
; ============================================================================

bits 64
default rel

%include "constants.inc"

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%define SPIN_LIMIT_FAST     12000
%define SPIN_LIMIT_CONTEND  128
%define WAIT_SPIN_FAST      8000
%define WAIT_SPIN_CONTEND   64
%define WAIT_SPIN_RETRY     32
%define CONTEND_LATCH_YIELDS 8
%define DEFAULT_MAX_THREADS 32
%define CG_PATH_BYTES       4096
%define CG_PROC_BYTES       4096

; Base paths of the cgroup CPU quota lookup (override with -D to test)
%ifndef CGROUP_ROOT
%define CGROUP_ROOT         "/sys/fs/cgroup"
%endif
%ifndef PROC_CGROUP
%define PROC_CGROUP         "/proc/self/cgroup"
%endif

extern sys_mmap_anon
extern sys_detect_cpus
extern sys_openat_ro
extern sys_close
extern parse_u64
extern matmul_q8_0_range
%if FAST_Q8
extern matmul_q8_0_range_xq
extern matmul_q8_0_range_xq2
extern matmul_q8_0_range_4x2
extern matmul_q8_0_range_4x2_u7
extern g_fp16_scales
extern g_corr4_ptr
extern g_u8_arr
extern quantize_x_q8_0
extern gqa_attn_range
extern gqa_attn_pair_range
extern gqa_attn_pair_desc
extern pb_quantize_batch_range
%endif

section .text

global tp_init
global tp_shutdown
global tp_matmul_q8_0
global tp_matmul_q8_0_batch
%if FAST_Q8 && !AVX1
global tp_quantize_batch
global tp_run_tokens
%endif
%if FAST_Q8
global tp_gqa_attn
%if !AVX1
global tp_gqa_attn_pairs
global tp_gqa_attn_batch
%endif
%endif

; ----------------------------------------------------------------------------
; uint64 tp_init(uint64 n_threads)
; rdi = requested total thread count (0 = auto; clamped to [1, MAX_THREADS])
; Returns actual thread count in rax.
; ----------------------------------------------------------------------------
tp_init:
    push    rbx
    push    r12
    push    r13

    mov     r12, rdi                    ; save requested n_threads (0 = auto)
    call    sys_detect_cpus
    mov     r13, rax                    ; avail_cpus

    test    r12, r12
    jnz     .chk_min
    ; Auto: cap avail_cpus by the cgroup CPU quota (docker --cpus, k8s limits)
    call    tp_cgroup_cpus
    test    rax, rax
    jz      .auto_avail
    cmp     rax, r13
    jae     .auto_avail
    mov     r13, rax
.auto_avail:
    ; Auto default: min(32, max(1, avail_cpus - 1)) to leave 1 OS headroom core
    mov     rdi, r13
    cmp     rdi, 1
    jbe     .auto_one
    dec     rdi
    jmp     .auto_cap
.auto_one:
    mov     rdi, 1
.auto_cap:
    cmp     rdi, DEFAULT_MAX_THREADS
    jle     .chk_max
    mov     rdi, DEFAULT_MAX_THREADS
    jmp     .chk_max

.chk_min:
    mov     rdi, r12
    cmp     rdi, 1
    jge     .chk_max
    mov     rdi, 1
.chk_max:
    cmp     rdi, MAX_THREADS
    jle     .store_n
    mov     rdi, MAX_THREADS
.store_n:
    mov     [rel tp_n_threads], rdi
    mov     dword [rel tp_gen], 0
    mov     dword [rel tp_stop], 0
    mov     dword [rel tp_waiters], 0
    mov     dword [rel tp_yields], 0

    ; Clear per-worker completion slots
    lea     rax, [rel tp_done_arr]
    xor     ecx, ecx
.clr_lp:
    cmp     rcx, MAX_THREADS
    jae     .clr_done
    mov     rdx, rcx
    shl     rdx, 6                      ; tid * 64 bytes
    mov     dword [rax + rdx], 0
    inc     rcx
    jmp     .clr_lp
.clr_done:

    cmp     rdi, 1
    jle     .set_spin

    mov     r12, rdi                    ; total threads
    mov     rbx, 1                      ; worker tid = 1 .. n_threads - 1
.spawn_lp:
    cmp     rbx, r12
    jae     .set_spin

    mov     rdi, WORKER_STACK_SIZE
    call    sys_mmap_anon
    test    rax, rax
    js      .spawn_fail

    lea     rsi, [rax + WORKER_STACK_SIZE - 16]
    mov     [rsi], rbx                  ; pass tid on worker's own stack

    mov     edi, CLONE_THREAD_FLAGS
    xor     edx, edx
    xor     r10d, r10d
    xor     r8d, r8d
    mov     eax, SYS_clone
    syscall

    test    rax, rax
    jz      .worker_entry
    js      .spawn_fail

    inc     rbx
    jmp     .spawn_lp

.spawn_fail:
    mov     [rel tp_n_threads], rbx
.set_spin:
    mov     dword [rel tp_worker_spin], SPIN_LIMIT_FAST
    mov     dword [rel tp_wait_spin], WAIT_SPIN_FAST
.done:
    mov     rax, [rel tp_n_threads]
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Worker thread entrypoint (runs on its own private mmap stack!)
; ----------------------------------------------------------------------------
.worker_entry:
    pop     r12                         ; r12 = worker tid (1 .. n_threads-1)
    and     rsp, -16
    xor     r13d, r13d                  ; r13d = my_gen = 0

.worker_wait:
    mov     ecx, [rel tp_worker_spin]
    test    ecx, ecx
    jz      .enter_futex
.spin_lp:
    mov     eax, [rel tp_gen]
    cmp     eax, r13d
    jne     .got_job
    pause
    dec     ecx
    jnz     .spin_lp

.enter_futex:
    lock inc dword [rel tp_waiters]
    mov     eax, [rel tp_gen]
    cmp     eax, r13d
    jne     .unwait

    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAIT_PRIVATE
    mov     edx, r13d
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall

.unwait:
    lock dec dword [rel tp_waiters]
    jmp     .worker_wait

.got_job:
    cmp     dword [rel tp_stop], 0
    jne     .worker_exit
    mov     r13d, eax                   ; latch new generation

    ; Deterministic balanced row/head slice [r0, r1) for tid = r12
    mov     rcx, [rel tp_M]
    mov     r8, [rel tp_n_threads]
%if FAST_Q8
    ; Batch matmul uses the 4x2 kernel, whose scale table is packed per
    ; 4-row tile.  Partition rows on tile boundaries for that task so every
    ; thread starts at a multiple of four.  This matters because M may not
    ; be divisible by the thread count (e.g. 1024 rows / 6 threads).
    cmp     dword [rel tp_task], 2
    je      .batch_tile_partition

    ; Ceiling-balanced partitioning: r0 = (tid*M + N - 1) / N, r1 = ((tid+1)*M + N - 1) / N
    ; Guarantees tid=0 always gets work first and 1-row/1-head balance across 1..64T.
    lea     r9, [r8 - 1]                ; N - 1
    mov     rax, rcx
    imul    rax, r12
    add     rax, r9
    xor     edx, edx
    div     r8
    mov     r14, rax                    ; r0

    lea     rax, [r12 + 1]
    cmp     rax, r8
    je      .last_slice
    imul    rax, rcx
    add     rax, r9
    xor     edx, edx
    div     r8
    mov     r15, rax                    ; r1
    jmp     .run_slice

.batch_tile_partition:
    mov     r9, rcx
    shr     r9, 2                       ; number of complete 4-row tiles
    lea     r10, [r8 - 1]               ; N - 1
    mov     rax, r9
    imul    rax, r12
    add     rax, r10
    xor     edx, edx
    div     r8
    shl     rax, 2
    mov     r14, rax                    ; r0, tile aligned

    lea     rax, [r12 + 1]
    cmp     rax, r8
    je      .last_slice
    imul    rax, r9
    add     rax, r10
    xor     edx, edx
    div     r8
    shl     rax, 2
    mov     r15, rax                    ; r1, tile aligned
    jmp     .run_slice
%else
    mov     r9, rcx
    shr     r9, 2                       ; blocks4 = M / 4

    mov     rax, r9
    imul    rax, r12
    xor     edx, edx
    div     r8
    shl     rax, 2
    mov     r14, rax                    ; r0

    lea     rax, [r12 + 1]
    cmp     rax, r8
    je      .last_slice
    imul    rax, r9
    xor     edx, edx
    div     r8
    shl     rax, 2
    mov     r15, rax                    ; r1
    jmp     .run_slice
%endif
.last_slice:
    mov     r15, rcx                    ; r1 = M

.run_slice:
    cmp     r15, r14
    jle     .job_done

%if FAST_Q8 && !AVX1
    cmp     dword [rel tp_task], 5
    je      .run_quant
    cmp     dword [rel tp_task], 4
    je      .run_batch_attn
    cmp     dword [rel tp_task], 3
    je      .run_attn_pairs
%endif
    cmp     dword [rel tp_task], 2
    je      .run_batch
%if FAST_Q8
    cmp     dword [rel tp_task], 1
    je      .run_attn
%endif
    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    mov     rcx, [rel tp_K]
    mov     r8,  r14                    ; r0
    mov     r9,  r15                    ; r1
    call    matmul_q8_0_range
    jmp     .job_done
.run_batch:
    mov     rdi, r14
    mov     rsi, r15
    call    tp_batch_slice
    jmp     .job_done
%if FAST_Q8 && !AVX1
.run_quant:
    mov     rdi, r14
    mov     rsi, r15
    call    tp_quant_slice
    jmp     .job_done
%endif
%if FAST_Q8
.run_attn:
    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    mov     rcx, r14                    ; h0
    mov     r8,  r15                    ; h1
    call    gqa_attn_range
    jmp     .job_done
%endif
%if FAST_Q8 && !AVX1
.run_batch_attn:
    mov     rdi, r14
    mov     rsi, r15
    lea     rdx, [rel tp_attn_scratch]
    mov     rax, r12
    shl     rax, 15                     ; TP_ATTN_SCRATCH_BYTES (32768)
    add     rdx, rax
    call    tp_attn_batch_slice
    jmp     .job_done
.run_attn_pairs:
    mov     rdi, [rel tp_W]             ; layer_kv_base
    mov     rsi, [rel tp_x]             ; pos
    mov     rdx, [rel tp_out]           ; packed scale
    mov     rcx, r14                    ; pair0
    mov     r8,  r15                    ; pair1
    call    gqa_attn_pair_range
    jmp     .job_done
%endif

.job_done:
    ; Lock-free TSO release store to worker's private 64B cache line!
    lea     rax, [rel tp_done_arr]
    mov     rcx, r12
    shl     rcx, 6                      ; tid * 64
    mov     [rax + rcx], r13d
    jmp     .worker_wait

.worker_exit:
    xor     edi, edi
    mov     eax, SYS_exit
    syscall
    hlt

; ----------------------------------------------------------------------------
; void tp_shutdown(void)
; ----------------------------------------------------------------------------
tp_shutdown:
    cmp     qword [rel tp_n_threads], 1
    jle     .ret
    mov     dword [rel tp_stop], 1
    lock inc dword [rel tp_gen]
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall
.ret:
    ret

; ----------------------------------------------------------------------------
; void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64 M, uint64 K)
; rdi = W, rsi = x (f32), rdx = out (f32), rcx = M, r8 = K
; ----------------------------------------------------------------------------
tp_matmul_q8_0:
%if FAST_Q8
    ; Quantize input vector x[0..K-1] to Q8_0 ONCE for all worker threads
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    push    r8
    mov     rdi, rsi                    ; x
    mov     rsi, r8                     ; K
    call    quantize_x_q8_0
    pop     r8
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi
%endif
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .single_thread

    push    rbx
    push    r12
    sub     rsp, 8                      ; 16B aligned
    mov     rbx, rax                    ; n_threads

    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_M], rcx
    mov     [rel tp_K], r8
    mov     dword [rel tp_task], 0

    ; Release barrier: atomically increment generation and capture new gen in r12d
    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d                        ; r12d = new_gen

    cmp     dword [rel tp_waiters], 0
    je      .run_main_slice
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall

.run_main_slice:
    mov     rax, [rel tp_M]
%if FAST_Q8
    lea     rax, [rax + rbx - 1]
    xor     edx, edx
    div     rbx                         ; r1 for tid = 0: ceil(M / N)
%else
    shr     rax, 2                      ; blocks4
    xor     edx, edx
    div     rbx
    shl     rax, 2                      ; r1 for tid = 0
%endif
    test    rax, rax
    jz      .wait_workers
%if FAST_Q8 && !AVX1
    cmp     dword [rel tp_task], 4
    je      .main_batch_attn
    cmp     dword [rel tp_task], 3
    je      .main_attn_pairs
%endif

    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    mov     rcx, [rel tp_K]
%if FAST_Q8
    test    rcx, rcx
    jz      .main_attn
%endif
    xor     r8d, r8d                    ; r0 = 0
    mov     r9,  rax                    ; r1
    call    matmul_q8_0_range
    jmp     .wait_workers
%if FAST_Q8
.main_attn:
    xor     ecx, ecx                    ; h0 = 0
    mov     r8,  rax                    ; h1
    call    gqa_attn_range
    jmp     .wait_workers
%endif
%if FAST_Q8 && !AVX1
.main_attn_pairs:
    mov     rdi, [rel tp_W]             ; layer_kv_base
    mov     rsi, [rel tp_x]             ; pos
    mov     rdx, [rel tp_out]           ; packed scale
    xor     ecx, ecx                    ; pair0 = 0
    mov     r8,  rax                    ; pair1
    call    gqa_attn_pair_range
    jmp     .wait_workers
.main_batch_attn:
    xor     edi, edi
    mov     rsi, rax
    lea     rdx, [rel tp_attn_scratch]
    call    tp_attn_batch_slice
    jmp     .wait_workers
%endif

.wait_workers:
    ; Wait for each worker tid = 1 .. n_threads-1 to store new_gen in its cache line
    lea     rdi, [rel tp_done_arr]
    mov     r8, 1
    mov     r9d, [rel tp_wait_spin]
.wait_tid:
    cmp     r8, rbx
    jae     .all_done
    mov     rdx, r8
    shl     rdx, 6                      ; tid * 64
.spin_tid:
    cmp     dword [rdi + rdx], r12d
    je      .next_tid
    test    r9d, r9d
    jz      .yield_tid
    pause
    dec     r9d
    jmp     .spin_tid
.yield_tid:
    cmp     dword [rel tp_worker_spin], SPIN_LIMIT_CONTEND
    je      .do_yield
    inc     dword [rel tp_yields]
    cmp     dword [rel tp_yields], CONTEND_LATCH_YIELDS
    jb      .do_yield
    mov     dword [rel tp_worker_spin], SPIN_LIMIT_CONTEND
    mov     dword [rel tp_wait_spin], WAIT_SPIN_CONTEND
.do_yield:
    mov     eax, SYS_sched_yield
    syscall
    mov     r9d, WAIT_SPIN_RETRY
    jmp     .spin_tid
.next_tid:
    inc     r8
    jmp     .wait_tid

.all_done:
    lfence
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

.single_thread:
    mov     r9,  rcx                    ; r1 = M
    mov     rcx, r8                     ; K
    xor     r8d, r8d                    ; r0 = 0
    jmp     matmul_q8_0_range

%if FAST_Q8
; ----------------------------------------------------------------------------
; void tp_gqa_attn(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
;                  uint64 n_heads)
; Dispatches GQA attention across the thread pool (tp_K = 0 signals attn job).
; ----------------------------------------------------------------------------
tp_gqa_attn:
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .attn_single

    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rax

    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_M], rcx
    mov     qword [rel tp_K], 0         ; K == 0 -> gqa_attn_range job
    mov     dword [rel tp_task], 1

    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d

    cmp     dword [rel tp_waiters], 0
    je      tp_matmul_q8_0.run_main_slice
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall
    jmp     tp_matmul_q8_0.run_main_slice

.attn_single:
    mov     r8, rcx                     ; h1 = n_heads
    xor     ecx, ecx                    ; h0 = 0
    jmp     gqa_attn_range
%endif

; ----------------------------------------------------------------------------
; void tp_gqa_attn_pairs(uint64 layer_kv_base, uint64 pos,
;                        uint64 scale_gqa_packed, uint64 n_pairs)
; Splits KV-head pairs across the pool for the prefill pair kernel.
; ----------------------------------------------------------------------------
%if FAST_Q8 && !AVX1

tp_gqa_attn_pairs:
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .pairs_single

    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rax

    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_M], rcx
    mov     dword [rel tp_task], 3

    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d

    cmp     dword [rel tp_waiters], 0
    je      tp_matmul_q8_0.run_main_slice
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall
    jmp     tp_matmul_q8_0.run_main_slice

.pairs_single:
    mov     r8, rcx
    xor     ecx, ecx
    jmp     gqa_attn_pair_range

%endif

%if FAST_Q8 && !AVX1
; ----------------------------------------------------------------------------
; void tp_gqa_attn_batch(const void **q_ptrs, const void **out_ptrs,
;                        const uint64 *pos_arr, uint64 n_tokens,
;                        uint64 layer_kv_base, uint64 packed, uint64 n_pairs)
; Batch attention: work items are (token, KV-head pair).
; ----------------------------------------------------------------------------
tp_gqa_attn_batch:
    mov     [rel tp_ntok], rcx
    mov     rax, rcx
    imul    rax, r10
    mov     [rel tp_M], rax
    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_K], r8
    mov     [rel tp_B], r9
    mov     [rel tp_pairs], r10
    mov     dword [rel tp_task], 4

    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .batch_single

    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rax

    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d

    cmp     dword [rel tp_waiters], 0
    je      tp_matmul_q8_0.run_main_slice
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall
    jmp     tp_matmul_q8_0.run_main_slice

.batch_single:
    xor     edi, edi
    mov     rsi, [rel tp_M]
    lea     rdx, [rel tp_attn_scratch]
    jmp     tp_attn_batch_slice

; ----------------------------------------------------------------------------
; void tp_attn_batch_slice(uint64 item0, uint64 item1, void *scratch)
; Each item is one (token, pair) attention job.
; ----------------------------------------------------------------------------
tp_attn_batch_slice:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx                    ; this worker's scratch
    mov     rbx, r12
.item_lp:
    cmp     rbx, r13
    jae     .item_done
    mov     rax, rbx
    mov     rcx, rax
    and     ecx, 7                      ; pair = item % 8
    shr     rax, 3                      ; token = item / 8
    mov     r15, rax

    mov     rdx, [rel tp_W]
    mov     rax, [rdx + r15*8]
    mov     [rsp + 0], rax              ; q_base
    mov     rdx, [rel tp_x]
    mov     rax, [rdx + r15*8]
    mov     [rsp + 8], rax              ; out_base
    mov     rdx, [rel tp_K]
    mov     [rsp + 16], rdx             ; layer_kv_base
    mov     rdx, [rel tp_out]
    mov     rax, [rdx + r15*8]
    mov     [rsp + 24], rax             ; pos
    mov     rax, [rel tp_B]
    mov     [rsp + 32], rax             ; packed
    mov     [rsp + 40], rcx             ; pair0
    inc     rcx
    mov     [rsp + 48], rcx             ; pair1
    mov     [rsp + 56], r14             ; scratch

    mov     rdi, rsp
    call    gqa_attn_pair_desc
    inc     rbx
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
; void tp_batch_slice(uint64 r0, uint64 r1)
; Runs all tokens for one row slice using caller-provided Q8 buffers.
; ----------------------------------------------------------------------------
tp_batch_slice:
%if FAST_Q8 && !AVX1
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 64
    mov     r12, rdi                    ; r0
    mov     r13, rsi                    ; r1

    ; 4x2 tile path: v2 scales only, K multiple of 32, at least one token pair.
    cmp     dword [rel g_fp16_scales], 0
    je      .single
    mov     rax, [rel tp_K]
    test    al, 31
    jnz     .single
    cmp     rax, 4096                   ; 4x2 scratch is sized for K <= 4096
    ja      .single
    cmp     qword [rel tp_B], 2
    jb      .single

    mov     r14, r13
    sub     r14, r12
    and     r14, -4                     ; full four-row tiles
    lea     r15, [r12 + r14]            ; first row not handled by 4x2
    test    r14, r14
    jz      .fallback

    jmp     .signed4x2
    mov     rax, [rel g_corr4_ptr]
    test    rax, rax
    jz      .signed4x2
    mov     rax, [rel g_u8_arr]
    test    rax, rax
    jz      .signed4x2

    mov     rdi, [rel tp_W]
    mov     rsi, rax
    mov     rdx, [rel tp_xs_arr]
    mov     rcx, [rel tp_out_arr]
    mov     r8,  [rel tp_K]
    mov     r9,  [rel tp_B]
    mov     r10, r12
    mov     r11, r15
    call    matmul_q8_0_range_4x2_u7
    jmp     .fallback

.signed4x2:
    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_xq_arr]
    mov     rdx, [rel tp_xs_arr]
    mov     rcx, [rel tp_out_arr]
    mov     r8,  [rel tp_K]
    mov     r9,  [rel tp_B]             ; kernel uses floor(B/2) pairs
    mov     r10, r12
    mov     r11, r15
    call    matmul_q8_0_range_4x2

.fallback:
    ; Rows not covered by full 4-row tiles, for every token.
    cmp     r15, r13
    jae     .odd_token
    xor     ebx, ebx
.rem_lp:
    cmp     rbx, [rel tp_B]
    jae     .odd_token
    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_xq_arr]
    mov     rax, rbx
    shl     rax, 3
    mov     rsi, [rsi + rax]
    mov     rdx, [rel tp_xs_arr]
    mov     rdx, [rdx + rax]
    mov     rcx, [rel tp_out_arr]
    mov     rcx, [rcx + rax]
    mov     r8,  [rel tp_K]
    mov     r9,  r15
    mov     r10, r13
    call    matmul_q8_0_range_xq
    inc     rbx
    jmp     .rem_lp

.odd_token:
    test    qword [rel tp_B], 1
    jz      .done
    mov     rbx, [rel tp_B]
    dec     rbx
    mov     rax, rbx
    shl     rax, 3
    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_xq_arr]
    mov     rsi, [rsi + rax]
    mov     rdx, [rel tp_xs_arr]
    mov     rdx, [rdx + rax]
    mov     rcx, [rel tp_out_arr]
    mov     rcx, [rcx + rax]
    mov     r8,  [rel tp_K]
    mov     r9,  r12
    mov     r10, r13
    call    matmul_q8_0_range_xq
    jmp     .done

.single:
    xor     ebx, ebx
.lp:
    cmp     rbx, [rel tp_B]
    jae     .done
    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_xq_arr]
    mov     rax, rbx
    shl     rax, 3
    mov     rsi, [rsi + rax]
    mov     rdx, [rel tp_xs_arr]
    mov     rdx, [rdx + rax]
    mov     rcx, [rel tp_out_arr]
    mov     rcx, [rcx + rax]
    mov     r8,  [rel tp_K]
    mov     r9,  r12
    mov     r10, r13
    call    matmul_q8_0_range_xq
    inc     rbx
    jmp     .lp
.done:
    add     rsp, 64
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%else
    ret
%endif

; ----------------------------------------------------------------------------
; void tp_matmul_q8_0_batch(const void *W, const int8_t **xq,
;                           const float **xs, float **out,
;                           uint64 M, uint64 K, uint64 B)
; rdi=W, rsi=xq, rdx=xs, rcx=out, r8=M, r9=K, r10=B
; ----------------------------------------------------------------------------
tp_matmul_q8_0_batch:
    mov     [rel tp_W], rdi
    mov     [rel tp_xq_arr], rsi
    mov     [rel tp_xs_arr], rdx
    mov     [rel tp_out_arr], rcx
    mov     [rel tp_M], r8
    mov     [rel tp_K], r9
    mov     [rel tp_B], r10
    mov     dword [rel tp_task], 2

    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .single

    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rax

    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d

    cmp     dword [rel tp_waiters], 0
    je      .run_main
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall

.run_main:
    ; Same 4-row-aligned partition as the workers for the 4x2 batch kernel.
    mov     rax, [rel tp_M]
    mov     rcx, rax
    shr     rcx, 2                      ; complete 4-row tiles
    lea     rax, [rcx + rbx - 1]
    xor     edx, edx
    div     rbx
    shl     rax, 2
    cmp     rax, [rel tp_M]
    jbe     .main_batch_bound_ok
    jmp     .wait
.main_batch_bound_ok:
    test    rax, rax
    jz      .wait
    xor     edi, edi
    mov     rsi, rax
    call    tp_batch_slice
.wait:
    lea     rdi, [rel tp_done_arr]
    mov     r8, 1
    mov     r9d, [rel tp_wait_spin]
.wait_tid:
    cmp     r8, rbx
    jae     .all_done
    mov     rdx, r8
    shl     rdx, 6
.spin_tid:
    cmp     dword [rdi + rdx], r12d
    je      .next_tid
    test    r9d, r9d
    jz      .yield_tid
    pause
    dec     r9d
    jmp     .spin_tid
.yield_tid:
    mov     eax, SYS_sched_yield
    syscall
    mov     r9d, WAIT_SPIN_RETRY
    jmp     .spin_tid
.next_tid:
    inc     r8
    jmp     .wait_tid
.all_done:
    lfence
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.single:
    xor     edi, edi
    mov     rsi, [rel tp_M]
    jmp     tp_batch_slice


; ----------------------------------------------------------------------------
; void tp_quantize_batch(const float *X, uint64 B, uint64 K, uint64 stride)
; rdi=X, rsi=B, rdx=K, rcx=stride
; Parallel token-wise Q8_0 quantizer writing directly into pb_xq/pb_xs.
; ----------------------------------------------------------------------------
%if FAST_Q8 && !AVX1
tp_quantize_batch:
    mov     [rel tp_W], rdi
    mov     [rel tp_M], rsi
    mov     [rel tp_K], rdx
    mov     [rel tp_B], rcx
    lea     rax, [rel tp_quant_job]
    mov     [rel tp_job_fn], rax
    jmp     tp_dispatch_tokens

; ----------------------------------------------------------------------------
; void tp_run_tokens(void (*fn)(uint64 b0, uint64 b1), uint64 B)
; Generic balanced token-range job.  The callback reads its own argument
; block; only b0/b1 are passed in rdi/rsi.
; ----------------------------------------------------------------------------
tp_run_tokens:
    mov     [rel tp_job_fn], rdi
    mov     [rel tp_M], rsi

tp_dispatch_tokens:
    mov     dword [rel tp_task], 5

    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .single

    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rax

    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d

    cmp     dword [rel tp_waiters], 0
    je      .run_main
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall

.run_main:
    mov     rax, [rel tp_M]
    lea     rax, [rax + rbx - 1]
    xor     edx, edx
    div     rbx
    test    rax, rax
    jz      .wait
    xor     edi, edi
    mov     rsi, rax
    call    tp_quant_slice
.wait:
    lea     rdi, [rel tp_done_arr]
    mov     r8, 1
    mov     r9d, [rel tp_wait_spin]
.wait_tid:
    cmp     r8, rbx
    jae     .all_done
    mov     rdx, r8
    shl     rdx, 6
.spin_tid:
    cmp     dword [rdi + rdx], r12d
    je      .next_tid
    test    r9d, r9d
    jz      .yield_tid
    pause
    dec     r9d
    jmp     .spin_tid
.yield_tid:
    mov     eax, SYS_sched_yield
    syscall
    mov     r9d, WAIT_SPIN_RETRY
    jmp     .spin_tid
.next_tid:
    inc     r8
    jmp     .wait_tid
.all_done:
    lfence
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.single:
    xor     edi, edi
    mov     rsi, [rel tp_M]
    jmp     tp_quant_slice

; rdi = b0, rsi = b1.  Loads the quantization args and tail-calls its range job.
tp_quant_job:
    mov     r8, rdi
    mov     r9, rsi
    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_M]
    mov     rdx, [rel tp_K]
    mov     rcx, [rel tp_B]
    jmp     pb_quantize_batch_range

; rdi = b0, rsi = b1.  Tail-calls the currently registered token-range job.
tp_quant_slice:
    jmp     [rel tp_job_fn]
%endif

; ----------------------------------------------------------------------------
; uint64 tp_cgroup_cpus(void)
; CPU limit from the cgroup quota, 0 = no limit. Reads cpu.max (cgroup v2:
; "max ..." = no limit, "<quota> <period>" -> ceil(quota / period)) and
; cpu.cfs_quota_us / cpu.cfs_period_us (cgroup v1 under cpu/ and cpu,cpuacct/,
; -1 = no limit) at the mount root, then in the process's own cgroup and each
; parent from /proc/self/cgroup. The smallest limit wins; an unreadable or
; malformed file is no limit. r12 holds the limit across the cg_* helpers.
; ----------------------------------------------------------------------------
tp_cgroup_cpus:
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbx
    xor     r12d, r12d

    ; Mount root (what a container with its own cgroup namespace sees)
    xor     esi, esi
    xor     edx, edx
    call    cg_v2
    xor     esi, esi
    xor     edx, edx
    call    cg_v1_both

    ; Own cgroup path from /proc/self/cgroup (at most CG_PROC_BYTES - 1 bytes)
    lea     rdi, [rel s_proc_cg]
    call    sys_openat_ro
    test    rax, rax
    js      .done
    mov     rbx, rax                    ; fd
    xor     r13d, r13d                  ; bytes read
.rd_lp:
    mov     edx, CG_PROC_BYTES - 1
    sub     rdx, r13
    jz      .rd_done
    mov     rdi, rbx
    lea     rsi, [rel tp_cg_proc]
    add     rsi, r13
    mov     eax, SYS_read
    syscall
    test    rax, rax
    jle     .rd_done
    add     r13, rax
    jmp     .rd_lp
.rd_done:
    mov     rdi, rbx
    call    sys_close
    lea     rdi, [rel tp_cg_proc]
    mov     byte [rdi + r13], 0
    call    cg_parse                    ; rax, rdx = v2 path; r8, r9 = v1 path
    mov     r14, r8
    mov     r15, r9
    test    rax, rax
    jz      .v1
    mov     rsi, rax
    xor     edi, edi
    call    cg_walk
.v1:
    test    r14, r14
    jz      .done
    mov     edi, 1
    mov     rsi, r14
    mov     rdx, r15
    call    cg_walk
.done:
    mov     rax, r12
    pop     rbx
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; ----------------------------------------------------------------------------
; cg_parse(rdi = NUL-terminated /proc/self/cgroup text)
; -> rax = v2 path (0 = none), rdx = its length,
;    r8 = v1 "cpu" path (0 = none), r9 = its length
; Lines are "<id>:<controllers>:<path>": an empty controller list is the v2
; line, a comma-separated list holding "cpu" is the v1 cpu line. Paths must
; start with '/'; the first match of each kind wins.
; ----------------------------------------------------------------------------
cg_parse:
    xor     eax, eax
    xor     edx, edx
    xor     r8d, r8d
    xor     r9d, r9d
.line:
    cmp     byte [rdi], 0
    je      .ret
    mov     rsi, rdi
.id_lp:                                 ; hierarchy id, up to ':'
    movzx   ecx, byte [rsi]
    test    ecx, ecx
    jz      .ret
    cmp     ecx, 10
    je      .next
    inc     rsi
    cmp     ecx, ':'
    jne     .id_lp
    mov     r10, rsi                    ; controllers start
.ctl_lp:
    movzx   ecx, byte [rsi]
    test    ecx, ecx
    jz      .ret
    cmp     ecx, 10
    je      .next
    cmp     ecx, ':'
    je      .ctl_end
    inc     rsi
    jmp     .ctl_lp
.ctl_end:
    mov     r11, rsi                    ; controllers end
    inc     rsi
    mov     rdi, rsi                    ; path start
.path_lp:
    movzx   ecx, byte [rsi]
    test    ecx, ecx
    jz      .path_end
    cmp     ecx, 10
    je      .path_end
    inc     rsi
    jmp     .path_lp
.path_end:
    cmp     rsi, rdi
    je      .next
    cmp     byte [rdi], '/'
    jne     .next
    cmp     r10, r11
    jne     .v1_line
    test    rax, rax                    ; v2 line
    jnz     .next
    mov     rax, rdi
    mov     rdx, rsi
    sub     rdx, rdi
    jmp     .next
.v1_line:
    test    r8, r8
    jnz     .next
.tok:                                   ; controller token [r10, rcx)
    mov     rcx, r10
.tok_end:
    cmp     rcx, r11
    jae     .tok_chk
    cmp     byte [rcx], ','
    je      .tok_chk
    inc     rcx
    jmp     .tok_end
.tok_chk:
    push    rcx
    sub     rcx, r10
    cmp     rcx, 3
    pop     rcx
    jne     .tok_next
    cmp     word [r10], 'cp'
    jne     .tok_next
    cmp     byte [r10 + 2], 'u'
    jne     .tok_next
    mov     r8, rdi
    mov     r9, rsi
    sub     r9, rdi
    jmp     .next
.tok_next:
    cmp     rcx, r11
    jae     .next
    lea     r10, [rcx + 1]
    jmp     .tok
.next:                                  ; rsi at '\n' or NUL
    cmp     byte [rsi], 0
    je      .ret
    lea     rdi, [rsi + 1]
    jmp     .line
.ret:
    ret

; ----------------------------------------------------------------------------
; cg_walk(edi = 0: v2 / 1: v1, rsi = path, rdx = length)
; Quota files of <path> and each parent, stopping before "/" (the mount root
; is read by tp_cgroup_cpus).
; ----------------------------------------------------------------------------
cg_walk:
    push    rbx
    push    r13
    push    r14
    mov     ebx, edi
    mov     r13, rsi
    mov     r14, rdx
.lp:
    cmp     r14, 1
    jbe     .done
    mov     rsi, r13
    mov     rdx, r14
    test    ebx, ebx
    jnz     .v1
    call    cg_v2
    jmp     .parent
.v1:
    call    cg_v1_both
.parent:                                ; strip the last path component
    dec     r14
    cmp     byte [r13 + r14], '/'
    je      .lp
    test    r14, r14
    jnz     .parent
.done:
    pop     r14
    pop     r13
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; cg_v2(rsi = dir, rdx = length): <root><dir>/cpu.max into r12
; ----------------------------------------------------------------------------
cg_v2:
    push    rbx
    lea     rdi, [rel s_cg_none]
    lea     rcx, [rel s_cg_v2]
    call    cg_read
    test    rax, rax
    jle     .done
    lea     rdi, [rel tp_cg_buf]
    call    parse_u64                   ; "max" -> 0; rdi = first non-digit
    mov     rbx, rax                    ; quota
    cmp     byte [rdi], ' '
    jne     .done
    inc     rdi
    call    parse_u64
    mov     rsi, rax                    ; period
    mov     rax, rbx
    call    cg_min_ceil
.done:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; cg_v1_both(rsi = dir, rdx = length): cg_v1 under <root>/cpu and
; <root>/cpu,cpuacct
; ----------------------------------------------------------------------------
cg_v1_both:
    push    r13
    push    r14
    push    rbx
    mov     r13, rsi
    mov     r14, rdx
    lea     rdi, [rel s_cg_v1a]
    call    cg_v1
    lea     rdi, [rel s_cg_v1b]
    mov     rsi, r13
    mov     rdx, r14
    call    cg_v1
    pop     rbx
    pop     r14
    pop     r13
    ret

; ----------------------------------------------------------------------------
; cg_v1(rdi = controller dir, rsi = dir, rdx = length)
; cpu.cfs_quota_us (-1 = no limit) / cpu.cfs_period_us under
; <root><controller><dir> into r12
; ----------------------------------------------------------------------------
cg_v1:
    push    rbx
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r13, rdi
    mov     r14, rsi
    mov     r15, rdx
    lea     rcx, [rel s_cg_v1q]
    call    cg_read
    test    rax, rax
    jle     .done
    lea     rdi, [rel tp_cg_buf]
    call    parse_u64                   ; "-1" -> 0
    test    rax, rax
    jz      .done
    mov     rbx, rax                    ; quota
    mov     rdi, r13
    mov     rsi, r14
    mov     rdx, r15
    lea     rcx, [rel s_cg_v1p]
    call    cg_read
    test    rax, rax
    jle     .done
    lea     rdi, [rel tp_cg_buf]
    call    parse_u64
    mov     rsi, rax                    ; period
    mov     rax, rbx
    call    cg_min_ceil
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; cg_min_ceil(rax = quota, rsi = period)
; r12 = smaller non-zero of r12 and ceil(quota / period); zero = no limit
; ----------------------------------------------------------------------------
cg_min_ceil:
    test    rax, rax
    jz      .ret
    test    rsi, rsi
    jz      .ret
    lea     rax, [rax + rsi - 1]
    xor     edx, edx
    div     rsi
    test    r12, r12
    jz      .take
    cmp     rax, r12
    jae     .ret
.take:
    mov     r12, rax
.ret:
    ret

; ----------------------------------------------------------------------------
; cg_cat: append C string r8 to tp_cg_path (r10) at index r9;
; r9 = CG_PATH_BYTES if it does not fit (r11 scratch)
; ----------------------------------------------------------------------------
cg_cat:
    movzx   r11d, byte [r8]
    test    r11d, r11d
    jz      .ret
    inc     r8
    cmp     r9, CG_PATH_BYTES - 1       ; keep room for the NUL
    jae     .full
    mov     [r10 + r9], r11b
    inc     r9
    jmp     cg_cat
.full:
    mov     r9d, CG_PATH_BYTES
.ret:
    ret

; ----------------------------------------------------------------------------
; int64 cg_read(rdi = C string, rsi = dir, rdx = dir length, rcx = C string)
; Reads <root><rdi><dir><rcx> into tp_cg_buf (at most 63 bytes, NUL-terminated)
; -> bytes read, <= 0 if unreadable, empty or the path is too long
; ----------------------------------------------------------------------------
cg_read:
    push    rbx
    lea     r10, [rel tp_cg_path]
    xor     r9d, r9d
    lea     r8, [rel s_cg_root]
    call    cg_cat
    mov     r8, rdi
    call    cg_cat
    xor     eax, eax
.dir_lp:
    cmp     rax, rdx
    jae     .dir_done
    cmp     r9, CG_PATH_BYTES - 1
    jae     .dir_full
    movzx   r11d, byte [rsi + rax]
    mov     [r10 + r9], r11b
    inc     r9
    inc     rax
    jmp     .dir_lp
.dir_full:
    mov     r9d, CG_PATH_BYTES
.dir_done:
    mov     r8, rcx
    call    cg_cat
    cmp     r9, CG_PATH_BYTES
    jae     .fail
    mov     byte [r10 + r9], 0
    mov     rdi, r10
    call    sys_openat_ro
    test    rax, rax
    js      .fail
    mov     rbx, rax                    ; fd
    mov     rdi, rax
    lea     rsi, [rel tp_cg_buf]
    mov     edx, 63
    mov     eax, SYS_read
    syscall
    push    rax
    mov     rdi, rbx
    call    sys_close
    pop     rax
    test    rax, rax
    jle     .ret
    lea     rdi, [rel tp_cg_buf]
    mov     byte [rdi + rax], 0
    jmp     .ret
.fail:
    mov     rax, -1
.ret:
    pop     rbx
    ret

section .rodata
s_cg_root:  db CGROUP_ROOT, 0
s_proc_cg:  db PROC_CGROUP, 0
s_cg_none:  db 0
s_cg_v2:    db "/cpu.max", 0
s_cg_v1a:   db "/cpu", 0
s_cg_v1b:   db "/cpu,cpuacct", 0
s_cg_v1q:   db "/cpu.cfs_quota_us", 0
s_cg_v1p:   db "/cpu.cfs_period_us", 0

section .bss
alignb 64
tp_gen:         resd 1
tp_stop:        resd 1
tp_worker_spin: resd 1
tp_wait_spin:   resd 1
tp_yields:      resd 1
tp_n_threads:   resq 1
tp_W:         resq 1
tp_x:         resq 1
tp_out:       resq 1
tp_job_fn:    resq 1
tp_M:         resq 1
tp_K:         resq 1
tp_B:         resq 1
tp_task:      resd 1
tp_xq_arr:    resq 1
tp_xs_arr:    resq 1
tp_out_arr:   resq 1
tp_pairs:     resq 1
tp_ntok:      resq 1

alignb 64
tp_waiters:   resd 1
resb 60

alignb 64
; 64-byte isolated completion slot per worker (MAX_THREADS * 64 = 4096 bytes in .bss)
tp_done_arr:  resb MAX_THREADS * 64

alignb 64
tp_attn_scratch: resb MAX_THREADS * 32768

tp_cg_path:   resb CG_PATH_BYTES
tp_cg_proc:   resb CG_PROC_BYTES
tp_cg_buf:    resb 64
