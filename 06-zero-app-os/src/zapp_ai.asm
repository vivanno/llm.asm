; ============================================================================
; src/zapp_ai.asm — Zero-App OS Stage 3: Bare-Metal MiniCPM5-2B + Live #PF Repair
; Pure Handwritten x86-64 NASM Assembly (System V x86-64 ABI, Ring 0)
; Replaces src/zapp_ai.c (0% C dependency for Module 3)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "zapp_demos_broken.inc"

; ----------------------------------------------------------------------------
; Constants & Structure Layout Definitions
; ----------------------------------------------------------------------------
%define FB160_PIXELS            (160 * 120)
%define ZAPP_MAX_CPUS           32
%define ZAPP_MODEL_PATCH        1

; ZappMHeader packed offsets (matches src/zapp_llm.h)
%define ZMH_MAGIC               0
%define ZMH_TOTAL_USED          136
%define ZMH_FLAGS               144

; ZappLlmState offsets & size (matches src/zapp_llm.h, verified 304 bytes)
%define ZLLM_HDR                8
%define ZLLM_READY              288
%define ZLLM_SIZE               304

; Split-screen viewport geometry
%define VIEW_X                  374
%define VIEW_Y                  72
%define VIEW_W                  640
%define VIEW_H                  480

; Physical memory / arena placement constants
%define ARENA_NEED_BYTES        (512 * 1024 * 1024)
%define MAX_MAPPED_PA           (12 * 1024 * 1024 * 1024)
%define PHYS_DIRECT_BASE        0x0000008000000000
%define AP_STACKS_OFF           (510 * 1024 * 1024)

; Patch engine limits & ZappPatchBlock (32 bytes)
%define ZAPP_PATCH_MAX_LINES    1024
%define ZAPP_PATCH_MAX_BLOCKS   64
%define PB_START                0       ; dd
%define PB_END                  4       ; dd
%define PB_BODY_START           8       ; dq
%define PB_BODY_END             16      ; dq
%define PB_ORDER                24      ; dd
%define PB_SIZE                 32

; StreamCtx layout (48 bytes, internal callback context)
%define SC_MODE_LABEL           0       ; dq
%define SC_HUD_BG               8       ; dd
%define SC_HUD_FG               12      ; dd
%define SC_T_START_NS           16      ; dq
%define SC_T_FIRST_TOK_NS       24      ; dq
%define SC_PROMPT_TOKS          32      ; dd
%define SC_GEN_TOKS             36      ; dd
%define SC_SIZE                 48

; RunStatus enum
%define RUN_OK                  0
%define RUN_ABORT               1
%define RUN_ASM_ERR             2
%define RUN_FAULT               3
%define RUN_TIMEOUT             4
%define RUN_VISUAL_ERR          5

; RunOutcome layout (496 bytes, internal)
%define RO_STATUS               0       ; dd
%define RO_FRAMES               4       ; dd
%define RO_LINE                 8       ; dd
%define RO_NONBG                12      ; dd
%define RO_COLORS               16      ; dd
%define RO_VEC                  24      ; dq
%define RO_RIP                  32      ; dq
%define RO_CR2                  40      ; dq
%define RO_ERR                  48      ; dq
%define RO_OBS                  56      ; 256 bytes (56..311)
%define RO_SHORT_HUD            312     ; 180 bytes (312..491)
%define RO_SIZE                 496

; Buffer sizes
%define PROMPT_BUF_SIZE         49152
%define GEN_RAW_BUF_SIZE        32768
%define UASM_BUF_SIZE           32768
%define PATCHED_BUF_SIZE        32768
%define HUD_LINE_SIZE           256

; ----------------------------------------------------------------------------
; External Symbols (Kernel / Drivers / Sandbox / UASM / SMP / LLM / Demos)
; ----------------------------------------------------------------------------
extern pml4_table
extern pdpt_win
extern pd_win
extern pt_win
extern g_mb_magic
extern g_mb_info
extern g_user_code_buf
extern g_fb160_buf
extern g_abi_page
extern g_esc_pressed
extern g_split_mode
extern g_uasm_err_line
extern g_uasm_err_msg
extern g_uasm_n_insns

extern enable_avx2_cpu
extern uasm_assemble
extern uasm_lookup_line
extern sandbox_reset_160
extern sandbox_run_frame160
extern fb_clear_app
extern fb_blit_160x120_6x
extern fb_draw_char_8x16
extern fb_fill_rect
extern fb_draw_hud_bar
extern fb_console_clear
extern fb_console_set_fg
extern console_putc
extern console_write_cstr
extern ps2_sample_input5
extern ps2_poll_all
extern ps2_flush_keys
extern timer_ns
extern pit_delay_us
extern run160_program

extern demo160_arkanoid_src
extern demo160_arkanoid_len

extern zapp_smp_init
extern zapp_smp_active_cpus
extern zapp_smp_set_active_cpus
extern zapp_smp_wake
extern zapp_smp_sleep
extern zapp_smp_dispatch

extern zapp_llm_init
extern zapp_llm_quant_name
extern zapp_llm_generate_raw

; ----------------------------------------------------------------------------
; Public Exported Symbols (100% ABI parity with src/zapp_ai.c)
; ----------------------------------------------------------------------------
global zapp_memset
global zapp_memcpy
global zapp_memmove
global memset
global memcpy
global memmove
global zapp_strlen
global zapp_strcmp
global zapp_strncmp
global zapp_vsnprintf
global zapp_snprintf

global zapp_ai_init
global zapp_ai_print_menu
global zapp_ai_handle_line
global zapp_ai_cmd_repairtest
global zapp_ai_cmd_gentest
global apply_uasm_patches

; ----------------------------------------------------------------------------
; Initialized & Uninitialized Global State
; ----------------------------------------------------------------------------
section .data
align 4
g_smp_cpus:     dd 1

section .bss
alignb 16
g_model_size:   resq 1
g_model_phys:   resq 1
g_model_virt:   resq 1                  ; model window VA when the model came as several modules
g_win_lo:       resq 1                  ; lowest / highest physical address those modules cover
g_win_hi:       resq 1
g_arena_phys:   resq 1
g_ai_ready:     resb 1
g_patch_mode:   resb 1
alignb 16
g_llm:          resb ZLLM_SIZE
alignb 16
g_prompt_buf:   resb PROMPT_BUF_SIZE
g_gen_raw_buf:  resb GEN_RAW_BUF_SIZE
g_uasm_buf:     resb UASM_BUF_SIZE
g_patched_buf:  resb PATCHED_BUF_SIZE
g_hud_line:     resb HUD_LINE_SIZE

; ============================================================================
; SECTION 1: Freestanding Memory, String & Formatting Primitives
; ============================================================================
section .rodata
str_hex_lower:  db "0123456789abcdef", 0
str_hex_upper:  db "0123456789ABCDEF", 0
str_null:       db "(null)", 0
str_empty:      db 0

section .text

; ----------------------------------------------------------------------------
; void *zapp_memset(void *dst, int c, size_t n)  [alias: memset]
; rdi=dst, esi=c, rdx=n -> rax=dst
; ----------------------------------------------------------------------------
memset:
zapp_memset:
    mov     r8, rdi
    mov     eax, esi
    mov     rcx, rdx
    cld
    rep     stosb
    mov     rax, r8
    ret

; ----------------------------------------------------------------------------
; void *zapp_memcpy(void *dst, const void *src, size_t n)  [alias: memcpy]
; rdi=dst, rsi=src, rdx=n -> rax=dst
; ----------------------------------------------------------------------------
memcpy:
zapp_memcpy:
    mov     r8, rdi
    mov     rcx, rdx
    cld
    rep     movsb
    mov     rax, r8
    ret

; ----------------------------------------------------------------------------
; void *zapp_memmove(void *dst, const void *src, size_t n)  [alias: memmove]
; rdi=dst, rsi=src, rdx=n -> rax=dst
; ----------------------------------------------------------------------------
memmove:
zapp_memmove:
    mov     rax, rdi
    test    rdx, rdx
    jz      .done
    cmp     rdi, rsi
    je      .done
    jb      .forward
    ; Backward copy for overlapping dst > src
    lea     rdi, [rdi + rdx - 1]
    lea     rsi, [rsi + rdx - 1]
    mov     rcx, rdx
    std
    rep     movsb
    cld
    ret
.forward:
    mov     rcx, rdx
    cld
    rep     movsb
.done:
    ret

; ----------------------------------------------------------------------------
; size_t zapp_strlen(const char *s)
; rdi=s -> rax=length (NULL-safe, returns 0 if s == NULL)
; ----------------------------------------------------------------------------
zapp_strlen:
    xor     eax, eax
    test    rdi, rdi
    jz      .done
.loop:
    cmp     byte [rdi + rax], 0
    je      .done
    inc     rax
    jmp     .loop
.done:
    ret

; ----------------------------------------------------------------------------
; int zapp_strcmp(const char *a, const char *b)
; rdi=a, rsi=b -> eax = (uint8)*a - (uint8)*b
; ----------------------------------------------------------------------------
zapp_strcmp:
.loop:
    movzx   eax, byte [rdi]
    movzx   ecx, byte [rsi]
    cmp     eax, ecx
    jne     .diff
    test    eax, eax
    jz      .equal
    inc     rdi
    inc     rsi
    jmp     .loop
.diff:
    sub     eax, ecx
    ret
.equal:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; int zapp_strncmp(const char *a, const char *b, size_t n)
; rdi=a, rsi=b, rdx=n -> eax
; ----------------------------------------------------------------------------
zapp_strncmp:
    xor     r8d, r8d
.loop:
    cmp     r8, rdx
    jae     .equal
    movzx   eax, byte [rdi + r8]
    movzx   ecx, byte [rsi + r8]
    cmp     eax, ecx
    jne     .diff
    test    eax, eax
    jz      .diff
    inc     r8
    jmp     .loop
.diff:
    sub     eax, ecx
    ret
.equal:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; static int fmt_u64(buf, cap, v, base, upper, pad_width, pad_ch)
; Internal register convention:
;   rdi=buf, rsi=cap, rdx=v, ecx=base, r8d=upper, r9d=pad_width, r10b=pad_ch
; Preserves rbx, rbp, r12-r15. Returns eax = chars formatted (untruncated count).
; ----------------------------------------------------------------------------
fmt_u64:
    sub     rsp, 40                 ; tmp[32] at [rsp+0..31], 8B align
    mov     r11, rdi                ; r11 = buf
    mov     rax, rdx                ; rax = v
    mov     edi, ecx                ; rdi (32-bit zero-ext) = base
    ; Select digit table in rcx
    lea     rcx, [rel str_hex_lower]
    test    r8d, r8d
    jz      .dig_ok
    lea     rcx, [rel str_hex_upper]
.dig_ok:
    xor     r8d, r8d                ; n = 0
    test    rax, rax
    jnz     .div_loop
    mov     byte [rsp], '0'
    mov     r8d, 1
    jmp     .emit_pad
.div_loop:
    cmp     r8d, 30
    jge     .emit_pad
    xor     edx, edx
    div     rdi                     ; rax = v / base, rdx = v % base
    movzx   edx, byte [rcx + rdx]
    mov     [rsp + r8], dl
    inc     r8d
    test    rax, rax
    jnz     .div_loop

.emit_pad:
    xor     eax, eax                ; out = 0
    mov     ecx, r8d                ; i = n
.pad_loop:
    cmp     ecx, r9d                ; i < pad_width
    jge     .emit_digits
    lea     rdx, [rax + 1]
    cmp     rdx, rsi
    jae     .pad_skip
    mov     [r11 + rax], r10b
.pad_skip:
    inc     rax
    inc     ecx
    jmp     .pad_loop

.emit_digits:
    mov     ecx, r8d
    dec     ecx                     ; i = n - 1
.dig_loop:
    cmp     ecx, 0
    jl      .done
    lea     rdx, [rax + 1]
    cmp     rdx, rsi
    jae     .dig_skip
    movzx   edx, byte [rsp + rcx]
    mov     [r11 + rax], dl
.dig_skip:
    inc     rax
    dec     ecx
    jmp     .dig_loop

.done:
    add     rsp, 40
    ret

; ----------------------------------------------------------------------------
; Helper macros for zapp_vsnprintf
;   r12=buf, r13=cap, r14=fmt, r15=ap, rbx=pos
; ----------------------------------------------------------------------------
%macro VSN_PUTC 1
    lea     rax, [rbx + 1]
    cmp     rax, r13
    jae     %%skip
    mov     byte [r12 + rbx], %1
%%skip:
    inc     rbx
%endmacro

%macro VA_ARG_GP 1
    mov     eax, [r15]              ; gp_offset
    cmp     eax, 48
    jae     %%ovf
    mov     rcx, [r15 + 16]         ; reg_save_area
    mov     %1, [rcx + rax]
    add     dword [r15], 8
    jmp     %%done
%%ovf:
    mov     rcx, [r15 + 8]          ; overflow_arg_area
    mov     %1, [rcx]
    add     rcx, 8
    mov     [r15 + 8], rcx
%%done:
%endmacro

; ----------------------------------------------------------------------------
; int zapp_vsnprintf(char *buf, size_t cap, const char *fmt, va_list ap)
; rdi=buf, rsi=cap, rdx=fmt, rcx=ap -> eax=pos
; ----------------------------------------------------------------------------
zapp_vsnprintf:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                 ; [rsp+0..31] = tmp[32], 16-byte aligned

    mov     r12, rdi                ; buf
    mov     r13, rsi                ; cap
    mov     r14, rdx                ; p = fmt
    mov     r15, rcx                ; ap
    xor     ebx, ebx                ; pos = 0

.fmt_loop:
    movzx   edx, byte [r14]
    test    dl, dl
    jz      .fmt_done
    cmp     dl, '%'
    je      .handle_pct
    VSN_PUTC dl
    inc     r14
    jmp     .fmt_loop

.handle_pct:
    inc     r14
    mov     r10b, ' '               ; pad_ch = ' '
    cmp     byte [r14], '0'
    jne     .parse_width
    mov     r10b, '0'
    inc     r14

.parse_width:
    xor     r9d, r9d                ; width = 0
.width_loop:
    movzx   eax, byte [r14]
    sub     eax, '0'
    cmp     eax, 9
    ja      .parse_long
    imul    r9d, r9d, 10
    add     r9d, eax
    inc     r14
    jmp     .width_loop

.parse_long:
    xor     ebp, ebp                ; is_long = 0
.long_loop:
    cmp     byte [r14], 'l'
    jne     .dispatch
    mov     ebp, 1
    inc     r14
    jmp     .long_loop

.dispatch:
    movzx   edx, byte [r14]
    test    dl, dl
    jz      .fmt_done
    inc     r14

    cmp     dl, '%'
    je      .spec_pct
    cmp     dl, 'c'
    je      .spec_char
    cmp     dl, 's'
    je      .spec_str
    cmp     dl, 'd'
    je      .spec_signed
    cmp     dl, 'i'
    je      .spec_signed
    cmp     dl, 'u'
    je      .spec_unsigned
    cmp     dl, 'x'
    je      .spec_hex_lo
    cmp     dl, 'X'
    je      .spec_hex_hi

    ; Unknown specifier: emit '%' then char
    VSN_PUTC '%'
    VSN_PUTC dl
    jmp     .fmt_loop

.spec_pct:
    VSN_PUTC '%'
    jmp     .fmt_loop

.spec_char:
    VA_ARG_GP rdx
    VSN_PUTC dl
    jmp     .fmt_loop

.spec_str:
    VA_ARG_GP rdx
    test    rdx, rdx
    jnz     .str_loop
    lea     rdx, [rel str_null]
.str_loop:
    movzx   ecx, byte [rdx]
    test    cl, cl
    jz      .fmt_loop
    VSN_PUTC cl
    inc     rdx
    jmp     .str_loop

.spec_signed:
    VA_ARG_GP rdx
    test    ebp, ebp
    jnz     .signed_64
    movsxd  rdx, edx                ; sign-extend 32-bit int
.signed_64:
    test    rdx, rdx
    jns     .signed_pos
    VSN_PUTC '-'
    neg     rdx
    test    r9d, r9d
    jle     .signed_pos
    dec     r9d
.signed_pos:
    mov     ecx, 10                 ; base = 10
    xor     r8d, r8d                ; upper = 0
    jmp     .emit_num

.spec_unsigned:
    VA_ARG_GP rdx
    test    ebp, ebp
    jnz     .u_64
    mov     edx, edx                ; zero-extend 32-bit uint
.u_64:
    mov     ecx, 10
    xor     r8d, r8d
    jmp     .emit_num

.spec_hex_lo:
    VA_ARG_GP rdx
    test    ebp, ebp
    jnz     .x_64
    mov     edx, edx
.x_64:
    mov     ecx, 16
    xor     r8d, r8d
    jmp     .emit_num

.spec_hex_hi:
    VA_ARG_GP rdx
    test    ebp, ebp
    jnz     .X_64
    mov     edx, edx
.X_64:
    mov     ecx, 16
    mov     r8d, 1

.emit_num:
    ; rdx=val, ecx=base, r8d=upper, r9d=width, r10b=pad_ch
    mov     rdi, rsp                ; tmp[32]
    mov     rsi, 32
    call    fmt_u64
    cmp     eax, 31
    jle     .num_copy_init
    mov     eax, 31
.num_copy_init:
    xor     ecx, ecx
    mov     edx, eax                ; count = min(k, 31)
.num_copy_loop:
    cmp     ecx, edx
    jge     .fmt_loop
    movzx   r8d, byte [rsp + rcx]
    VSN_PUTC r8b
    inc     ecx
    jmp     .num_copy_loop

.fmt_done:
    test    r13, r13                ; if (cap > 0)
    jz      .ret_pos
    mov     rax, rbx
    cmp     rax, r13
    jb      .term_ok
    lea     rax, [r13 - 1]
.term_ok:
    mov     byte [r12 + rax], 0
.ret_pos:
    mov     eax, ebx
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; ----------------------------------------------------------------------------
; int zapp_snprintf(char *buf, size_t cap, const char *fmt, ...)
; rdi=buf, rsi=cap, rdx=fmt, rcx/r8/r9/stack=varargs -> eax
; ----------------------------------------------------------------------------
zapp_snprintf:
    push    rbp
    mov     rbp, rsp
    sub     rsp, 80                 ; [rbp-48..rbp-1]=reg_save, [rbp-72..rbp-49]=va_list
    mov     [rbp - 24], rcx
    mov     [rbp - 16], r8
    mov     [rbp - 8],  r9
    mov     dword [rbp - 72], 24    ; gp_offset = 3 * 8
    mov     dword [rbp - 68], 48    ; fp_offset = 48
    lea     rax, [rbp + 16]
    mov     [rbp - 64], rax         ; overflow_arg_area
    lea     rax, [rbp - 48]
    mov     [rbp - 56], rax         ; reg_save_area
    lea     rcx, [rbp - 72]
    call    zapp_vsnprintf
    leave
    ret

; ----------------------------------------------------------------------------
; static void ai_printf(const char *fmt, ...)
; rdi=fmt, rsi/rdx/rcx/r8/r9/stack=varargs
; ----------------------------------------------------------------------------
ai_printf:
    push    rbp
    mov     rbp, rsp
    sub     rsp, 1104               ; 1024B tmp at [rbp-1104], 80B va_list/save area
    mov     [rbp - 40], rsi
    mov     [rbp - 32], rdx
    mov     [rbp - 24], rcx
    mov     [rbp - 16], r8
    mov     [rbp - 8],  r9
    mov     dword [rbp - 72], 8     ; gp_offset = 1 * 8
    mov     dword [rbp - 68], 48    ; fp_offset = 48
    lea     rax, [rbp + 16]
    mov     [rbp - 64], rax         ; overflow_arg_area
    lea     rax, [rbp - 48]
    mov     [rbp - 56], rax         ; reg_save_area
    mov     rdx, rdi                ; fmt
    lea     rdi, [rbp - 1104]       ; tmp[1024]
    mov     rsi, 1024
    lea     rcx, [rbp - 72]         ; &ap
    call    zapp_vsnprintf
    lea     rdi, [rbp - 1104]
    call    console_write_cstr
    leave
    ret

; ============================================================================
; SECTION 2: Clean UASM Extraction & Ring-0 Line-Patch Applier
; ============================================================================
section .rodata
str_think_open:     db "<think>", 0
str_think_close:    db "</think>", 0
str_patch_kw:       db "PATCH", 0
str_end_kw:         db "END", 0

section .text

; ----------------------------------------------------------------------------
; static const char *skip_think_and_fence(const char *raw, bool *unclosed_think)
; rdi=raw, rsi=unclosed_ptr -> rax=pointer
; ----------------------------------------------------------------------------
skip_think_and_fence:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi                ; p = raw
    mov     r13, rsi                ; unclosed_think
    test    r13, r13
    jz      .chk_null
    mov     byte [r13], 0
.chk_null:
    test    r12, r12
    jnz     .skip_ws1
    lea     rax, [rel str_empty]
    jmp     .ret

.skip_ws1:
    movzx   eax, byte [r12]
    cmp     al, ' '
    je      .ws1_inc
    cmp     al, 9                   ; '\t'
    je      .ws1_inc
    cmp     al, 13                  ; '\r'
    je      .ws1_inc
    cmp     al, 10                  ; '\n'
    jne     .chk_think
.ws1_inc:
    inc     r12
    jmp     .skip_ws1

.chk_think:
    mov     rdi, r12
    lea     rsi, [rel str_think_open]
    mov     edx, 7
    call    zapp_strncmp
    test    eax, eax
    jnz     .skip_ws2

    lea     rbx, [r12 + 7]          ; end = p + 7
.find_close:
    cmp     byte [rbx], 0
    je      .unclosed
    mov     rdi, rbx
    lea     rsi, [rel str_think_close]
    mov     edx, 8
    call    zapp_strncmp
    test    eax, eax
    jz      .found_close
    inc     rbx
    jmp     .find_close

.found_close:
    lea     r12, [rbx + 8]          ; p = end + 8
    jmp     .skip_ws2

.unclosed:
    test    r13, r13
    jz      .ret_p
    mov     byte [r13], 1
    jmp     .ret_p

.skip_ws2:
    movzx   eax, byte [r12]
    cmp     al, ' '
    je      .ws2_inc
    cmp     al, 9
    je      .ws2_inc
    cmp     al, 13
    je      .ws2_inc
    cmp     al, 10
    jne     .chk_fence
.ws2_inc:
    inc     r12
    jmp     .skip_ws2

.chk_fence:
    cmp     byte [r12], '`'
    jne     .ret_p
    cmp     byte [r12 + 1], '`'
    jne     .ret_p
    cmp     byte [r12 + 2], '`'
    jne     .ret_p
.fence_eol:
    movzx   eax, byte [r12]
    test    al, al
    jz      .ret_p
    cmp     al, 10
    je      .fence_nl
    inc     r12
    jmp     .fence_eol
.fence_nl:
    inc     r12

.ret_p:
    mov     rax, r12
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; static bool clean_uasm_line(ls, le, out_ls, out_le)
; rdi=ls, rsi=le, rdx=out_ls, rcx=out_le -> eax (0 or 1)
; ----------------------------------------------------------------------------
clean_uasm_line:
    mov     rax, rdi                ; q = ls
.strip_semi:
    cmp     rax, rsi
    jae     .trim_left
    cmp     byte [rax], ';'
    je      .found_semi
    inc     rax
    jmp     .strip_semi
.found_semi:
    mov     rsi, rax                ; le = q

.trim_left:
    cmp     rdi, rsi
    jae     .ret_false
    movzx   eax, byte [rdi]
    cmp     al, ' '
    je      .tl_inc
    cmp     al, 9
    je      .tl_inc
    cmp     al, 13
    jne     .trim_right
.tl_inc:
    inc     rdi
    jmp     .trim_left

.trim_right:
    cmp     rsi, rdi
    jbe     .ret_false
    movzx   eax, byte [rsi - 1]
    cmp     al, ' '
    je      .tr_dec
    cmp     al, 9
    je      .tr_dec
    cmp     al, 13
    jne     .chk_comments
.tr_dec:
    dec     rsi
    jmp     .trim_right

.chk_comments:
    cmp     rdi, rsi
    jae     .ret_false
    movzx   eax, byte [rdi]
    cmp     al, '#'
    je      .ret_false
    cmp     al, '/'
    jne     .ok
    lea     r8, [rdi + 1]
    cmp     r8, rsi
    jae     .ok
    cmp     byte [rdi + 1], '/'
    je      .ret_false

.ok:
    mov     [rdx], rdi
    mov     [rcx], rsi
    mov     eax, 1
    ret

.ret_false:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; static int extract_uasm_clean(const char *raw, char *dst, int cap)
; rdi=raw, rsi=dst, edx=cap -> eax=out_len
; ----------------------------------------------------------------------------
extract_uasm_clean:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                 ; [rsp+0]=cls, [rsp+8]=cle, 16-byte aligned

    mov     r12, rsi                ; dst
    mov     r13d, edx               ; cap
    xor     esi, esi
    call    skip_think_and_fence
    mov     r14, rax                ; p
    xor     r15d, r15d              ; out = 0

.line_loop:
    cmp     byte [r14], 0
    je      .done
    lea     eax, [r15d + 2]
    cmp     eax, r13d
    jge     .done

    cmp     byte [r14], '`'
    jne     .scan_eol
    cmp     byte [r14 + 1], '`'
    jne     .scan_eol
    cmp     byte [r14 + 2], '`'
    je      .done

.scan_eol:
    mov     rdi, r14                ; ls = p
.eol_loop:
    movzx   eax, byte [r14]
    test    al, al
    jz      .got_eol
    cmp     al, 10
    je      .got_eol
    inc     r14
    jmp     .eol_loop
.got_eol:
    mov     rsi, r14                ; le = p
    cmp     byte [r14], 10
    jne     .do_clean
    inc     r14

.do_clean:
    lea     rdx, [rsp]              ; &cls
    lea     rcx, [rsp + 8]          ; &cle
    call    clean_uasm_line
    test    eax, eax
    jz      .line_loop

    mov     rax, [rsp]              ; cls
    mov     rcx, [rsp + 8]          ; cle
    ; Check closing ``` fence
    lea     rdx, [rax + 2]
    cmp     rdx, rcx
    jae     .copy_line
    cmp     byte [rax], '`'
    jne     .copy_line
    cmp     byte [rax + 1], '`'
    jne     .copy_line
    cmp     byte [rax + 2], '`'
    je      .done

.copy_line:
    sub     rcx, rax                ; llen = cle - cls
    mov     ebx, ecx
    lea     edx, [r15d + ebx + 2]
    cmp     edx, r13d
    jge     .done

    lea     rdi, [r12 + r15]
    mov     rsi, rax
    mov     rdx, rcx
    call    zapp_memcpy
    add     r15d, ebx
    mov     byte [r12 + r15], 10
    inc     r15d
    jmp     .line_loop

.done:
    mov     byte [r12 + r15], 0
    mov     eax, r15d
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; static bool text_starts_with_patch(const char *raw)
; rdi=raw -> eax (0 or 1)
; ----------------------------------------------------------------------------
text_starts_with_patch:
    push    rbx
    sub     rsp, 16                 ; [rsp+0]=unclosed (byte), 16-byte aligned
    mov     byte [rsp], 0
    mov     rsi, rsp
    call    skip_think_and_fence
    cmp     byte [rsp], 0
    jne     .ret_false
    mov     rbx, rax
.skip_ws:
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .ws_inc
    cmp     al, 9
    je      .ws_inc
    cmp     al, 13
    je      .ws_inc
    cmp     al, 10
    jne     .chk_kw
.ws_inc:
    inc     rbx
    jmp     .skip_ws
.chk_kw:
    mov     rdi, rbx
    lea     rsi, [rel str_patch_kw]
    mov     edx, 5
    call    zapp_strncmp
    test    eax, eax
    jnz     .ret_false
    movzx   eax, byte [rbx + 5]
    cmp     al, ' '
    je      .ret_true
    cmp     al, 9
    je      .ret_true
.ret_false:
    xor     eax, eax
    add     rsp, 16
    pop     rbx
    ret
.ret_true:
    mov     eax, 1
    add     rsp, 16
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; static bool parse_patch_header(ls, le, out_start, out_end)
; rdi=ls, rsi=le, rdx=out_start, rcx=out_end -> eax (0 or 1)
; ----------------------------------------------------------------------------
parse_patch_header:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                ; ls
    mov     r13, rsi                ; le
    mov     r14, rdx                ; out_start
    mov     r15, rcx                ; out_end

    mov     rax, r13
    sub     rax, r12
    cmp     rax, 6
    jl      .fail

    mov     rdi, r12
    lea     rsi, [rel str_patch_kw]
    mov     edx, 5
    call    zapp_strncmp
    test    eax, eax
    jnz     .fail

    movzx   eax, byte [r12 + 5]
    cmp     al, ' '
    je      .ws1_init
    cmp     al, 9
    jne     .fail

.ws1_init:
    lea     rbx, [r12 + 5]          ; q = ls + 5
.ws1_loop:
    cmp     rbx, r13
    jae     .fail
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .ws1_inc
    cmp     al, 9
    jne     .parse_s
.ws1_inc:
    inc     rbx
    jmp     .ws1_loop

.parse_s:
    movzx   eax, byte [rbx]
    sub     eax, '0'
    cmp     eax, 9
    ja      .fail
    xor     r8d, r8d                ; s = 0
.s_loop:
    cmp     rbx, r13
    jae     .after_s
    movzx   eax, byte [rbx]
    sub     eax, '0'
    cmp     eax, 9
    ja      .after_s
    cmp     r8d, 100000
    jg      .fail
    imul    r8d, r8d, 10
    add     r8d, eax
    inc     rbx
    jmp     .s_loop

.after_s:
    cmp     rbx, r13
    jae     .fail
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .ws2_loop
    cmp     al, 9
    jne     .fail

.ws2_loop:
    cmp     rbx, r13
    jae     .fail
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .ws2_inc
    cmp     al, 9
    jne     .parse_e
.ws2_inc:
    inc     rbx
    jmp     .ws2_loop

.parse_e:
    movzx   eax, byte [rbx]
    sub     eax, '0'
    cmp     eax, 9
    ja      .fail
    xor     r9d, r9d                ; e = 0
.e_loop:
    cmp     rbx, r13
    jae     .after_e
    movzx   eax, byte [rbx]
    sub     eax, '0'
    cmp     eax, 9
    ja      .after_e
    cmp     r9d, 100000
    jg      .fail
    imul    r9d, r9d, 10
    add     r9d, eax
    inc     rbx
    jmp     .e_loop

.after_e:
.ws3_loop:
    cmp     rbx, r13
    jae     .chk_end
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .ws3_inc
    cmp     al, 9
    je      .ws3_inc
    cmp     al, 13
    jne     .fail
.ws3_inc:
    inc     rbx
    jmp     .ws3_loop

.chk_end:
    cmp     rbx, r13
    jne     .fail
    mov     [r14], r8d
    mov     [r15], r9d
    mov     eax, 1
    jmp     .ret

.fail:
    xor     eax, eax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; static bool emit_bytes(dst, dst_cap, out_ptr, s, len, add_nl)
; rdi=dst, rsi=dst_cap, rdx=out_ptr, rcx=s, r8=len, r9d=add_nl -> eax (0/1)
; ----------------------------------------------------------------------------
emit_bytes:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8                  ; 16-byte stack align before call
    mov     rbx, rdx                ; out_ptr
    mov     r12, rdi                ; dst
    mov     r13d, r9d               ; add_nl
    mov     r14, r8                 ; len (callee-saved across memcpy)

    mov     rax, r14                ; need = len
    test    r13d, r13d
    jz      .no_nl_need
    inc     rax
.no_nl_need:
    inc     rax                     ; + 1 for NUL
    mov     r10, [rbx]              ; cur_out = *out_ptr
    add     rax, r10                ; cur_out + need
    cmp     rax, rsi                ; > dst_cap?
    ja      .fail

    test    r14, r14
    jz      .maybe_nl
    lea     rdi, [r12 + r10]
    mov     rsi, rcx
    mov     rdx, r14
    call    zapp_memcpy
    mov     r10, [rbx]
    add     r10, r14
    mov     [rbx], r10

.maybe_nl:
    test    r13d, r13d
    jz      .ok
    mov     r10, [rbx]
    mov     byte [r12 + r10], 10
    inc     r10
    mov     [rbx], r10
.ok:
    mov     eax, 1
    jmp     .ret
.fail:
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int apply_uasm_patches(const char *src, const char *patch_text,
;                        char *dst, size_t dst_cap)
; rdi=src, rsi=patch_text, rdx=dst, rcx=dst_cap -> eax (length >=0 or -1)
; ----------------------------------------------------------------------------
apply_uasm_patches:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8296               ; total below rbp = 8336 (16-byte aligned)

    ; Stack frame map (relative to rbp):
    ;   [rbp - 4144 .. rbp - 49]   = uint32_t src_offs[1024]
    ;   [rbp - 6192 .. rbp - 4145] = uint16_t src_lens[1024]
    ;   [rbp - 8240 .. rbp - 6193] = ZappPatchBlock blocks[64] (32B each)
    ;   [rbp - 8248] = src
    ;   [rbp - 8256] = dst
    ;   [rbp - 8264] = dst_cap
    ;   [rbp - 8272] = out (size_t)
    ;   [rbp - 8280] = cls
    ;   [rbp - 8288] = cle
    ;   [rbp - 8292] = n_lines
    ;   [rbp - 8296] = n_blocks
    ;   [rbp - 8300] = s
    ;   [rbp - 8304] = e
    ;   [rbp - 8308] = ds
    ;   [rbp - 8312] = de
    ;   [rbp - 8313] = unclosed_think

    test    rdi, rdi
    jz      .fail
    test    rsi, rsi
    jz      .fail
    test    rdx, rdx
    jz      .fail
    test    rcx, rcx
    jz      .fail

    mov     byte [rdx], 0
    mov     [rbp - 8248], rdi       ; src
    mov     [rbp - 8256], rdx       ; dst
    mov     [rbp - 8264], rcx       ; dst_cap
    mov     r12, rsi                ; patch_text (saved across src scan)

    ; 1. Index 1-based lines of src into src_offs[] / src_lens[]
    xor     r13d, r13d              ; n_lines = 0
    mov     rbx, rdi                ; sp = src
.src_loop:
    cmp     byte [rbx], 0
    je      .src_done
    cmp     r13d, ZAPP_PATCH_MAX_LINES
    jge     .fail
    mov     r14, rbx                ; ls = sp
.src_eol:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .src_got_eol
    cmp     al, 10
    je      .src_got_eol
    inc     rbx
    jmp     .src_eol
.src_got_eol:
    mov     rax, rbx
    sub     rax, r14                ; llen = sp - ls
    test    rax, rax
    jz      .src_llen_ok
    cmp     byte [r14 + rax - 1], 13
    jne     .src_llen_ok
    dec     rax
.src_llen_ok:
    cmp     rax, 65535
    ja      .fail
    mov     rdx, r14
    sub     rdx, [rbp - 8248]       ; ls - src
    mov     [rbp - 4144 + r13*4], edx
    mov     [rbp - 6192 + r13*2], ax
    inc     r13d
    cmp     byte [rbx], 10
    jne     .src_loop
    inc     rbx
    jmp     .src_loop

.src_done:
    mov     [rbp - 8292], r13d      ; save n_lines

    ; 2. Skip optional <think>...</think> and opening ``` fence
    mov     byte [rbp - 8313], 0
    mov     rdi, r12                ; patch_text
    lea     rsi, [rbp - 8313]
    call    skip_think_and_fence
    cmp     byte [rbp - 8313], 0
    jne     .fail
    mov     rbx, rax                ; p

    ; 3. Parse PATCH <start> <end> ... END blocks
    xor     r14d, r14d              ; n_blocks = 0
.blk_loop:
    cmp     byte [rbx], 0
    je      .blk_done
    mov     r12, rbx                ; ls = p
.blk_eol:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .blk_got_eol
    cmp     al, 10
    je      .blk_got_eol
    inc     rbx
    jmp     .blk_eol
.blk_got_eol:
    mov     r15, rbx                ; le = p
    cmp     byte [rbx], 10
    jne     .blk_trim_l
    inc     rbx

.blk_trim_l:
    cmp     r12, r15
    jae     .blk_loop
    movzx   eax, byte [r12]
    cmp     al, ' '
    je      .btl_inc
    cmp     al, 9
    je      .btl_inc
    cmp     al, 13
    jne     .blk_trim_r
.btl_inc:
    inc     r12
    jmp     .blk_trim_l

.blk_trim_r:
    cmp     r15, r12
    jbe     .blk_loop
    movzx   eax, byte [r15 - 1]
    cmp     al, ' '
    je      .btr_dec
    cmp     al, 9
    je      .btr_dec
    cmp     al, 13
    jne     .blk_chk_fence
.btr_dec:
    dec     r15
    jmp     .blk_trim_r

.blk_chk_fence:
    mov     rax, r15
    sub     rax, r12
    cmp     rax, 3
    jl      .blk_parse_hdr
    cmp     byte [r12], '`'
    jne     .blk_parse_hdr
    cmp     byte [r12 + 1], '`'
    jne     .blk_parse_hdr
    cmp     byte [r12 + 2], '`'
    je      .blk_done

.blk_parse_hdr:
    mov     rdi, r12
    mov     rsi, r15
    lea     rdx, [rbp - 8300]       ; &s
    lea     rcx, [rbp - 8304]       ; &e
    call    parse_patch_header
    test    eax, eax
    jz      .fail

    mov     eax, [rbp - 8300]       ; s
    mov     ecx, [rbp - 8304]       ; e
    mov     edx, [rbp - 8292]       ; n_lines
    test    ecx, ecx
    jnz     .chk_replace_range
    ; Insert: 1 <= s <= n_lines + 1
    cmp     eax, 1
    jl      .fail
    inc     edx
    cmp     eax, edx
    jg      .fail
    jmp     .scan_body
.chk_replace_range:
    ; Replace/delete: 1 <= s <= e <= n_lines
    cmp     eax, 1
    jl      .fail
    cmp     ecx, eax
    jl      .fail
    cmp     ecx, edx
    jg      .fail

.scan_body:
    mov     [rbp - 8280], rbx       ; body_start (reusing temp slot)
    xor     r13d, r13d              ; body_end = NULL
.body_loop:
    cmp     byte [rbx], 0
    je      .body_done
    mov     [rbp - 8288], rbx       ; line_start (temp slot)
    mov     r12, rbx                ; bls = p
.body_eol:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .body_got_eol
    cmp     al, 10
    je      .body_got_eol
    inc     rbx
    jmp     .body_eol
.body_got_eol:
    mov     r15, rbx                ; ble = p
    cmp     byte [rbx], 10
    jne     .body_trim_l
    inc     rbx

.body_trim_l:
    cmp     r12, r15
    jae     .body_chk_end
    movzx   eax, byte [r12]
    cmp     al, ' '
    je      .body_tl_inc
    cmp     al, 9
    je      .body_tl_inc
    cmp     al, 13
    jne     .body_trim_r
.body_tl_inc:
    inc     r12
    jmp     .body_trim_l

.body_trim_r:
    cmp     r15, r12
    jbe     .body_chk_end
    movzx   eax, byte [r15 - 1]
    cmp     al, ' '
    je      .body_tr_dec
    cmp     al, 9
    je      .body_tr_dec
    cmp     al, 13
    jne     .body_chk_end
.body_tr_dec:
    dec     r15
    jmp     .body_trim_r

.body_chk_end:
    mov     rax, r15
    sub     rax, r12
    cmp     rax, 3
    jne     .body_chk_fence
    mov     rdi, r12
    lea     rsi, [rel str_end_kw]
    mov     edx, 3
    call    zapp_strncmp
    test    eax, eax
    jnz     .body_chk_fence
    mov     r13, [rbp - 8288]       ; body_end = line_start
    jmp     .body_done

.body_chk_fence:
    mov     rax, r15
    sub     rax, r12
    cmp     rax, 3
    jl      .body_chk_nested
    cmp     byte [r12], '`'
    jne     .body_chk_nested
    cmp     byte [r12 + 1], '`'
    jne     .body_chk_nested
    cmp     byte [r12 + 2], '`'
    je      .fail

.body_chk_nested:
    mov     rdi, r12
    mov     rsi, r15
    lea     rdx, [rbp - 8308]       ; &ds
    lea     rcx, [rbp - 8312]       ; &de
    call    parse_patch_header
    test    eax, eax
    jnz     .fail
    jmp     .body_loop

.body_done:
    test    r13, r13
    jz      .fail
    cmp     r14d, ZAPP_PATCH_MAX_BLOCKS
    jge     .fail
    mov     rax, r14
    shl     rax, 5                  ; * 32
    lea     rdi, [rbp - 8240 + rax]
    mov     eax, [rbp - 8300]
    mov     [rdi + PB_START], eax
    mov     eax, [rbp - 8304]
    mov     [rdi + PB_END], eax
    mov     rax, [rbp - 8280]
    mov     [rdi + PB_BODY_START], rax
    mov     [rdi + PB_BODY_END], r13
    mov     [rdi + PB_ORDER], r14d
    inc     r14d
    jmp     .blk_loop

.blk_done:
    test    r14d, r14d
    jz      .fail
    mov     [rbp - 8296], r14d      ; save n_blocks

    ; 4. Insertion sort blocks by (start, end, order) ascending
    mov     ecx, 1                  ; i = 1
.sort_outer:
    cmp     ecx, [rbp - 8296]
    jge     .sort_done
    mov     rax, rcx
    shl     rax, 5
    lea     rsi, [rbp - 8240 + rax]
    mov     r12d, [rsi + PB_START]
    mov     r13d, [rsi + PB_END]
    mov     r14,  [rsi + PB_BODY_START]
    mov     r15,  [rsi + PB_BODY_END]
    mov     ebx,  [rsi + PB_ORDER]

    mov     edx, ecx
    dec     edx                     ; j = i - 1
    sub     rsi, 32                 ; &blocks[j]
.sort_inner:
    cmp     edx, 0
    jl      .sort_insert
    cmp     [rsi + PB_START], r12d
    jg      .sort_shift
    jl      .sort_insert
    cmp     [rsi + PB_END], r13d
    jg      .sort_shift
    jl      .sort_insert
    cmp     [rsi + PB_ORDER], ebx
    jle     .sort_insert
.sort_shift:
    mov     rax, [rsi]
    mov     [rsi + 32], rax
    mov     rax, [rsi + 8]
    mov     [rsi + 40], rax
    mov     rax, [rsi + 16]
    mov     [rsi + 48], rax
    mov     rax, [rsi + 24]
    mov     [rsi + 56], rax
    sub     rsi, 32
    dec     edx
    jmp     .sort_inner
.sort_insert:
    mov     [rsi + 32 + PB_START], r12d
    mov     [rsi + 32 + PB_END], r13d
    mov     [rsi + 32 + PB_BODY_START], r14
    mov     [rsi + 32 + PB_BODY_END], r15
    mov     [rsi + 32 + PB_ORDER], ebx
    inc     ecx
    jmp     .sort_outer

.sort_done:
    ; 5. Reject overlapping ranges
    xor     ecx, ecx
    mov     edx, [rbp - 8296]
    dec     edx
.ovl_loop:
    cmp     ecx, edx
    jge     .ovl_done
    mov     rax, rcx
    shl     rax, 5
    lea     rsi, [rbp - 8240 + rax]
    mov     eax, [rsi + PB_END]
    test    eax, eax
    jle     .ovl_next
    cmp     [rsi + 32 + PB_START], eax
    jle     .fail
.ovl_next:
    inc     ecx
    jmp     .ovl_loop

.ovl_done:
    ; 6. Emit patched output
    mov     r12d, 1                 ; cur = 1
    mov     qword [rbp - 8272], 0   ; out = 0
    xor     r13d, r13d              ; i = 0

.emit_blk_loop:
    cmp     r13d, [rbp - 8296]
    jge     .emit_tail

    mov     rax, r13
    shl     rax, 5
    lea     r14, [rbp - 8240 + rax] ; b = &blocks[i]

.emit_pre_loop:
    cmp     r12d, [r14 + PB_START]
    jge     .emit_body_init
    lea     eax, [r12d - 1]
    mov     ecx, [rbp - 4144 + rax*4]
    add     rcx, [rbp - 8248]       ; src + src_offs[cur-1]
    movzx   r8d, word [rbp - 6192 + rax*2]
    mov     rdi, [rbp - 8256]
    mov     rsi, [rbp - 8264]
    lea     rdx, [rbp - 8272]
    mov     r9d, 1
    call    emit_bytes
    test    eax, eax
    jz      .fail_clear
    inc     r12d
    jmp     .emit_pre_loop

.emit_body_init:
    mov     rbx, [r14 + PB_BODY_START]
    mov     r15, [r14 + PB_BODY_END]
.emit_body_loop:
    cmp     rbx, r15
    jae     .emit_body_done
    mov     rdi, rbx                ; bls = bp
.eb_eol:
    cmp     rbx, r15
    jae     .eb_got_eol
    cmp     byte [rbx], 10
    je      .eb_got_eol
    inc     rbx
    jmp     .eb_eol
.eb_got_eol:
    mov     rsi, rbx                ; ble = bp
    cmp     rbx, r15
    jae     .eb_clean
    cmp     byte [rbx], 10
    jne     .eb_clean
    inc     rbx
.eb_clean:
    lea     rdx, [rbp - 8280]       ; &cls
    lea     rcx, [rbp - 8288]       ; &cle
    call    clean_uasm_line
    test    eax, eax
    jz      .emit_body_loop

    mov     rcx, [rbp - 8280]       ; cls
    mov     r8,  [rbp - 8288]       ; cle
    sub     r8, rcx                 ; cle - cls
    mov     rdi, [rbp - 8256]
    mov     rsi, [rbp - 8264]
    lea     rdx, [rbp - 8272]
    mov     r9d, 1
    call    emit_bytes
    test    eax, eax
    jz      .fail_clear
    jmp     .emit_body_loop

.emit_body_done:
    mov     eax, [r14 + PB_END]
    test    eax, eax
    jle     .emit_blk_next
    lea     r12d, [eax + 1]         ; cur = b->end + 1
.emit_blk_next:
    inc     r13d
    jmp     .emit_blk_loop

.emit_tail:
    cmp     r12d, [rbp - 8292]
    jg      .emit_finish
    lea     eax, [r12d - 1]
    mov     ecx, [rbp - 4144 + rax*4]
    add     rcx, [rbp - 8248]
    movzx   r8d, word [rbp - 6192 + rax*2]
    mov     rdi, [rbp - 8256]
    mov     rsi, [rbp - 8264]
    lea     rdx, [rbp - 8272]
    mov     r9d, 1
    call    emit_bytes
    test    eax, eax
    jz      .fail_clear
    inc     r12d
    jmp     .emit_tail

.emit_finish:
    mov     rax, [rbp - 8272]       ; out
    mov     rdi, [rbp - 8256]       ; dst
    mov     byte [rdi + rax], 0
    jmp     .ret

.fail_clear:
    mov     rdi, [rbp - 8256]
    mov     byte [rdi], 0
.fail:
    mov     eax, -1
.ret:
    lea     rsp, [rbp - 40]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; ============================================================================
; SECTION 3: Split-Screen UI Chrome, Boot Discovery, Callbacks & Prompt Builders
; ============================================================================
section .rodata
align 16
SYSTEM_PROMPT_SHORT:
    db "You are Zero-App OS codegen. Emit ONLY pure compact x86-64 uasm (no comments, no prose, no <think>) "
    db "for the 160x120 1-frame ABI: r15=fb_ptr(0x20400000), r14=640, r13d=input5(1L,2R,4U,8D,16A), "
    db "r12d=ticks_ms, Arena=0x10100000(64KiB persistent), end with xor eax,eax; jmp exit.", 0

align 8
nvdimm_probes:
    dq 0x100000000, 0x140000000, 0x180000000, 0x1C0000000, 0x200000000

str_zapp_magic:     db "ZAPP5M01", 0
str_src_none:       db "none", 0
str_src_mb:         db "Multiboot module", 0
str_src_nvdimm:     db "NVDIMM", 0

str_ui_sandbox_hdr: db "RING-3 SANDBOX  |  640x480 (4x)", 0
str_ui_ctrl_0:      db "CONTROLS: Arrows/WASD=Move | Space/LMB=Action | ESC/Q=Stop App", 0
str_ui_ctrl_1:      db "[1] #PF Crash -> Red HUD -> AI Auto-Repair -> Ocean Waves", 0
str_ui_ctrl_2:      db "[2] #PF FB-Guard -> AI Auto-Repair -> Emerald Mandelbrot", 0
str_ui_ctrl_3:      db "[3] #UD Crash -> AI Auto-Repair -> Cyan Matrix Digital Rain", 0
str_ui_ctrl_4:      db "[4] AI Gen: Blue Mandelbrot   |   [5] #PF -> PATCH -> Canary Crossing", 0
str_ui_ctrl_5:      db "[6] AI Gen: Snow Blizzard     |   [7] Instant Golden Arkanoid", 0
str_ui_ctrl_info:   db "MiniCPM5-2B %s (%lu MiB) | %d/%d AVX2 cores | Zero OS/Disk", 0
str_ui_ctrl_tip:    db "Tip: 'threads <N>' tunes cores | 'clear' clears left stream", 0
str_ui_left_hdr:    db "AI STREAM (MiniCPM5-2B uasm)", 0
str_ui_ready_badge: db "READY (press 1-6)", 0
str_ui_splash_1:    db "ZERO-APP EPHEMERAL OS (640x480)", 0
str_ui_splash_2:    db "Type 1 + Enter on left for live #PF demo", 0

str_ai_no_model:    db "[ai] No MiniCPM5-2B .zappm attached (running in lightweight sandbox mode).", 10, 0
str_ai_found:       db "[ai] Found MiniCPM5-2B (%s) @ 0x%016lX (%lu MiB)", 10, 0
str_ai_arena:       db "[ai] Arena @ 0x%016lX (512 MiB) | SMP AVX2 pool: %d/%d active cores (idle HLT)", 10, 0
str_ai_init_fail:   db "[ai] ERROR: zapp_llm_init failed!", 10, 0
str_ai_hud_ready:   db "ZERO-APP OS | MiniCPM5-2B %s (%d/%d AVX2, %lu MiB) | SPLIT-SCREEN READY", 0
str_ai_ready_msg:   db "[ai] MiniCPM5-2B %s ready (%lu MiB)", 10, 0
str_ai_patch_msg:   db "[ai] Repair mode: PATCH (up to 6 surgical steps)", 10, 0
str_ai_cores_msg:   db "[ai] %d/%d AVX2 cores (idle HLT)", 10, 0

str_menu_hdr:       db "--- Quick Start ---", 10, 0
str_menu_1:         db "1: #PF -> AI Repair -> Ocean", 10, 0
str_menu_2:         db "2: #PF -> AI Repair -> Mandel", 10, 0
str_menu_3:         db "3: #UD -> AI Repair -> Matrix", 10, 0
str_menu_4:         db "4: AI Gen Blue Mandelbrot", 10, 0
str_menu_5:         db "5: #PF -> AI PATCH -> Canary Crossing", 10, 0
str_menu_6:         db "6: AI Gen Snow Blizzard", 10, 0
str_menu_7:         db "7: Golden Arkanoid | or prompt!", 10, 0

str_prefill_hud:    db "AI PREFILL | %d/%d tok (%lu%%, %lu.%lu tok/s, %d cores) | ESC=cancel", 0
str_prefill_badge:  db "PREFILL %d/%d (%lu%%)", 0
str_stream_badge:   db "STREAMING uasm...", 0
str_stream_hud:     db "%s | %d tok | %lu.%lu tok/s (%d cores) | ESC=cancel", 0

str_gen_prompt_fmt: db "%s", 10, 10, "Task: %s", 10, 10, "```uasm", 10, 0
str_rep_hdr_fmt:    db "%s", 10, 10, "Task: %s", 10, 10, "Broken uasm:", 10, "```uasm", 10, 0
str_rep_ln_fmt:     db "%d: ", 0
str_rep_tail_patch: db "```", 10, 10, "Observation: %s", 10, 10, "Patch:", 10, "```patch", 10, 0
str_rep_tail_full:  db "```", 10, 10, "Observation: %s", 10, 10, "Fixed uasm:", 10, "```uasm", 10, 0

section .text

; ----------------------------------------------------------------------------
; static void ui_draw_text(x, y, s, fg, bg, max_chars)
; edi=x, esi=y, rdx=s, ecx=fg, r8d=bg, r9d=max_chars
; ----------------------------------------------------------------------------
ui_draw_text:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                  ; 16-byte align

    mov     r12d, edi               ; x
    mov     r13d, esi               ; y
    mov     r14, rdx                ; s
    mov     r15d, ecx               ; fg
    mov     ebp, r8d                ; bg
    mov     ebx, r9d                ; max_chars

.loop:
    test    ebx, ebx
    jz      .done
    movzx   edx, byte [r14]
    test    dl, dl
    jz      .done
    mov     edi, r12d
    mov     esi, r13d
    mov     ecx, r15d
    mov     r8d, ebp
    call    fb_draw_char_8x16
    add     r12d, 8
    inc     r14
    dec     ebx
    jmp     .loop

.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; ----------------------------------------------------------------------------
; static void ui_set_viewport_state(badge, border_color, badge_bg, badge_fg)
; rdi=badge, esi=border_color, edx=badge_bg, ecx=badge_fg
; ----------------------------------------------------------------------------
ui_set_viewport_state:
    cmp     dword [rel g_split_mode], 0
    je      .early_ret
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8                  ; 16-byte align

    mov     r12, rdi                ; badge
    mov     r13d, esi               ; border_color
    mov     r14d, edx               ; badge_bg
    mov     ebx, ecx                ; badge_fg

    ; Right viewport header bar (x=372..1015, y=36..58)
    mov     edi, 372
    mov     esi, 36
    mov     edx, 644
    mov     ecx, 22
    mov     r8d, 0x00132033
    call    fb_fill_rect

    mov     edi, 380
    mov     esi, 39
    lea     rdx, [rel str_ui_sandbox_hdr]
    mov     ecx, 0x008BB8E8
    mov     r8d, 0x00132033
    mov     r9d, 38
    call    ui_draw_text

    ; Right-aligned status badge
    mov     edi, 760
    mov     esi, 38
    mov     edx, 252
    mov     ecx, 18
    mov     r8d, r14d
    call    fb_fill_rect

    mov     edi, 768
    mov     esi, 39
    mov     rdx, r12
    mov     ecx, ebx
    mov     r8d, r14d
    mov     r9d, 30
    call    ui_draw_text

    ; 2px glowing border around 640x480 viewport
    mov     edi, VIEW_X - 2
    mov     esi, VIEW_Y - 2
    mov     edx, VIEW_W + 4
    mov     ecx, 2
    mov     r8d, r13d
    call    fb_fill_rect

    mov     edi, VIEW_X - 2
    mov     esi, VIEW_Y + VIEW_H
    mov     edx, VIEW_W + 4
    mov     ecx, 2
    mov     r8d, r13d
    call    fb_fill_rect

    mov     edi, VIEW_X - 2
    mov     esi, VIEW_Y
    mov     edx, 2
    mov     ecx, VIEW_H
    mov     r8d, r13d
    call    fb_fill_rect

    mov     edi, VIEW_X + VIEW_W
    mov     esi, VIEW_Y
    mov     edx, 2
    mov     ecx, VIEW_H
    mov     r8d, r13d
    call    fb_fill_rect

    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.early_ret:
    ret

; ----------------------------------------------------------------------------
; static void ui_draw_controls_card(const char *telemetry_line)
; rdi=telemetry_line
; ----------------------------------------------------------------------------
ui_draw_controls_card:
    cmp     dword [rel g_split_mode], 0
    je      .early_ret
    push    rbx
    push    r12
    push    r13
    sub     rsp, 112                ; [rsp+0]=stack arg, [rsp+16..111]=info[96] (16B aligned)

    mov     r12, rdi                ; telemetry_line

    ; Background & 1px border (cx=372, cy=566, cw=644, ch=188)
    mov     edi, 372
    mov     esi, 566
    mov     edx, 644
    mov     ecx, 188
    mov     r8d, 0x000F1826
    call    fb_fill_rect

    mov     edi, 372
    mov     esi, 566
    mov     edx, 644
    mov     ecx, 1
    mov     r8d, 0x00243A56
    call    fb_fill_rect

    mov     edi, 372
    mov     esi, 566 + 187
    mov     edx, 644
    mov     ecx, 1
    mov     r8d, 0x00243A56
    call    fb_fill_rect

    mov     edi, 372
    mov     esi, 566
    mov     edx, 1
    mov     ecx, 188
    mov     r8d, 0x00243A56
    call    fb_fill_rect

    mov     edi, 372 + 643
    mov     esi, 566
    mov     edx, 1
    mov     ecx, 188
    mov     r8d, 0x00243A56
    call    fb_fill_rect

    ; Card text lines
    mov     edi, 384
    mov     esi, 574
    lea     rdx, [rel str_ui_ctrl_0]
    mov     ecx, 0x0055FFAA
    mov     r8d, 0x000F1826
    mov     r9d, 77
    call    ui_draw_text

    mov     edi, 384
    mov     esi, 596
    lea     rdx, [rel str_ui_ctrl_1]
    mov     ecx, 0x00FFD166
    mov     r8d, 0x000F1826
    mov     r9d, 77
    call    ui_draw_text

    mov     edi, 384
    mov     esi, 614
    lea     rdx, [rel str_ui_ctrl_2]
    mov     ecx, 0x00E8EEF8
    mov     r8d, 0x000F1826
    mov     r9d, 77
    call    ui_draw_text

    mov     edi, 384
    mov     esi, 632
    lea     rdx, [rel str_ui_ctrl_3]
    mov     ecx, 0x00E8EEF8
    mov     r8d, 0x000F1826
    mov     r9d, 77
    call    ui_draw_text

    mov     edi, 384
    mov     esi, 650
    lea     rdx, [rel str_ui_ctrl_4]
    mov     ecx, 0x00A8DADC
    mov     r8d, 0x000F1826
    mov     r9d, 77
    call    ui_draw_text

    mov     edi, 384
    mov     esi, 668
    lea     rdx, [rel str_ui_ctrl_5]
    mov     ecx, 0x00A8DADC
    mov     r8d, 0x000F1826
    mov     r9d, 77
    call    ui_draw_text

    ; Divider
    mov     edi, 382
    mov     esi, 692
    mov     edx, 624
    mov     ecx, 1
    mov     r8d, 0x00243A56
    call    fb_fill_rect

    ; Telemetry or default model info line
    test    r12, r12
    jz      .default_info
    cmp     byte [r12], 0
    je      .default_info
    mov     rdx, r12
    jmp     .draw_info

.default_info:
    lea     rdi, [rel g_llm]
    call    zapp_llm_quant_name
    mov     rbx, rax                ; quant_name
    call    zapp_smp_active_cpus
    mov     r13d, eax               ; active_cpus

    mov     eax, [rel g_smp_cpus]
    mov     [rsp], rax              ; 7th arg: g_smp_cpus
    lea     rdi, [rsp + 16]         ; info[96]
    mov     esi, 96
    lea     rdx, [rel str_ui_ctrl_info]
    mov     rcx, rbx                ; quant_name
    mov     r8, [rel g_model_size]
    shr     r8, 20                  ; / (1024*1024)
    mov     r9d, r13d               ; active_cpus
    call    zapp_snprintf
    lea     rdx, [rsp + 16]

.draw_info:
    mov     edi, 384
    mov     esi, 702
    mov     ecx, 0x0066CCFF
    mov     r8d, 0x000F1826
    mov     r9d, 77
    call    ui_draw_text

    mov     edi, 384
    mov     esi, 724
    lea     rdx, [rel str_ui_ctrl_tip]
    mov     ecx, 0x008899AA
    mov     r8d, 0x000F1826
    mov     r9d, 77
    call    ui_draw_text

    add     rsp, 112
    pop     r13
    pop     r12
    pop     rbx
.early_ret:
    ret

; ----------------------------------------------------------------------------
; static void ui_init_split_screen(void)
; ----------------------------------------------------------------------------
ui_init_split_screen:
    sub     rsp, 8                  ; 16-byte align
    mov     dword [rel g_split_mode], 1

    mov     edi, 0x000A0F18
    call    fb_clear_app

    ; Vertical divider
    mov     edi, 362
    mov     esi, 32
    mov     edx, 2
    mov     ecx, 736
    mov     r8d, 0x00243A56
    call    fb_fill_rect

    ; Left panel header
    mov     edi, 6
    mov     esi, 36
    mov     edx, 352
    mov     ecx, 22
    mov     r8d, 0x00132033
    call    fb_fill_rect

    mov     edi, 14
    mov     esi, 39
    lea     rdx, [rel str_ui_left_hdr]
    mov     ecx, 0x0066CCFF
    mov     r8d, 0x00132033
    mov     r9d, 42
    call    ui_draw_text

    call    fb_console_clear

    ; Right viewport placeholder
    mov     edi, VIEW_X
    mov     esi, VIEW_Y
    mov     edx, VIEW_W
    mov     ecx, VIEW_H
    mov     r8d, 0x00070B12
    call    fb_fill_rect

    lea     rdi, [rel str_ui_ready_badge]
    mov     esi, 0x002A486B
    mov     edx, 0x001B2B44
    mov     ecx, 0x00AADDFF
    call    ui_set_viewport_state

    mov     edi, VIEW_X + 136
    mov     esi, VIEW_Y + 210
    lea     rdx, [rel str_ui_splash_1]
    mov     ecx, 0x0055FFAA
    mov     r8d, 0x00070B12
    mov     r9d, 46
    call    ui_draw_text

    mov     edi, VIEW_X + 116
    mov     esi, VIEW_Y + 238
    lea     rdx, [rel str_ui_splash_2]
    mov     ecx, 0x0088AACC
    mov     r8d, 0x00070B12
    mov     r9d, 50
    call    ui_draw_text

    xor     edi, edi
    call    ui_draw_controls_card
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; static uint64_t find_safe_arena_512mb(uint64_t mod_start, uint64_t mod_end)
; rdi=mod_start, rsi=mod_end -> rax=arena_phys
; ----------------------------------------------------------------------------
find_safe_arena_512mb:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    cmp     dword [rel g_mb_magic], MB_BOOTLOADER_MAGIC
    jne     .fallback
    mov     eax, [rel g_mb_info]
    test    eax, eax
    jz      .fallback

    mov     edx, [rax]              ; mbi[0] flags
    test    edx, (1 << 6)
    jz      .fallback

    mov     r12d, [rax + 44]        ; mmap_len = mbi[11]
    mov     r13d, [rax + 48]        ; mmap_addr = mbi[12] (zero-ext)
    xor     r14d, r14d              ; best_high = 0
    xor     r15d, r15d              ; best_low = 0
    xor     ebx, ebx                ; off = 0

.mmap_loop:
    lea     eax, [ebx + 4]
    cmp     eax, r12d
    jae     .mmap_done

    lea     rcx, [r13 + rbx]        ; e = mmap_addr + off
    mov     edx, [rcx]              ; e->size
    cmp     edx, 20
    jb      .mmap_done

    cmp     dword [rcx + 20], 1     ; e->type == 1?
    jne     .mmap_next
    mov     r8, [rcx + 12]          ; e->len
    mov     rax, ARENA_NEED_BYTES
    cmp     r8, rax
    jb      .mmap_next

    mov     r9, [rcx + 4]           ; r0 = e->addr
    lea     r10, [r9 + r8]          ; r1 = e->addr + e->len
    mov     rax, MAX_MAPPED_PA
    cmp     r10, rax
    jbe     .r1_ok
    mov     r10, rax
.r1_ok:
    mov     rax, 0x22000000
    cmp     r9, rax
    jae     .r0_clamped
    mov     r9, rax
.r0_clamped:
    ; Align up to 2 MiB
    add     r9, 0x1FFFFF
    and     r9, ~0x1FFFFF

.win_loop:
    lea     r11, [r9 + ARENA_NEED_BYTES]
    cmp     r11, r10
    ja      .mmap_next

    ; Overlap check: (r0 < mod_end) && (mod_start < r0 + ARENA_NEED_BYTES)
    cmp     r9, rsi
    jae     .no_overlap
    cmp     rdi, r11
    jae     .no_overlap

    ; Overlaps module: jump past mod_end aligned up to 2 MiB
    mov     r9, rsi
    add     r9, 0x1FFFFF
    and     r9, ~0x1FFFFF
    jmp     .win_loop

.no_overlap:
    mov     rax, 0x100000000
    cmp     r9, rax
    jb      .cand_low
    test    r14, r14
    jnz     .mmap_next
    mov     r14, r9
    jmp     .mmap_next
.cand_low:
    test    r15, r15
    jnz     .mmap_next
    mov     r15, r9

.mmap_next:
    add     ebx, edx
    add     ebx, 4
    jmp     .mmap_loop

.mmap_done:
    test    r14, r14
    jz      .chk_low
    mov     rax, r14
    jmp     .ret
.chk_low:
    test    r15, r15
    jz      .fallback
    mov     rax, r15
    jmp     .ret

.fallback:
    mov     rax, 0x100000000
    cmp     rdi, rax
    jb      .ret                    ; return 0x100000000 if mod_start < 4 GiB
    mov     rax, 0x40000000         ; else return 1 GiB
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 zapp_map_model_chunks(mods in rdi, first in esi, count in edx, total in rcx)
; The model is split over the Multiboot modules first .. count-1 (each chunk but the last a
; multiple of 4096 bytes, each 4 KiB aligned). Maps them back to back at WIN_BASE (PML4[2])
; with 4 KiB pages. Returns WIN_BASE, or 0 if the layout is unusable. Sets g_win_lo/hi.
; ----------------------------------------------------------------------------
%define WIN_BASE        0x0000010000000000
%define WIN_MAX_BYTES   (3 << 30)

zapp_map_model_chunks:
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r8, rcx                     ; bytes still to map
    mov     rax, WIN_MAX_BYTES
    cmp     rcx, rax
    ja      .fail
    xor     r9d, r9d                    ; page table entries written
    lea     r10, [rel pt_win]
    mov     r11d, esi                   ; module index
    mov     r14d, edx
    mov     r12, -1                     ; lowest start
    xor     r13d, r13d                  ; highest end
.chunk:
    test    r8, r8
    jz      .built
    cmp     r11d, r14d
    jae     .fail                       ; ran out of modules
    mov     eax, r11d
    shl     rax, 4
    mov     ecx, [rdi + rax]            ; start
    mov     edx, [rdi + rax + 4]        ; end
    test    ecx, 0xFFF
    jnz     .fail
    sub     rdx, rcx                    ; size
    jbe     .fail
    cmp     rcx, r12
    cmovb   r12, rcx
    lea     rax, [rcx + rdx]
    cmp     rax, r13
    cmova   r13, rax
    mov     rsi, rdx
    cmp     rsi, r8
    cmova   rsi, r8                     ; bytes used from this module
    cmp     rsi, r8
    jae     .pages                      ; last chunk: any size
    test    esi, 0xFFF
    jnz     .fail                       ; a middle chunk must end on a page boundary
.pages:
    mov     rax, rsi
    add     rax, 0xFFF
    shr     rax, 12
    sub     r8, rsi
.pte:
    mov     rdx, rcx
    or      rdx, 3                      ; P | RW, supervisor only
    mov     [r10 + r9*8], rdx
    inc     r9
    add     rcx, 4096
    dec     rax
    jnz     .pte
    inc     r11d
    jmp     .chunk
.built:
    lea     rax, [r9 + 511]
    shr     rax, 9                      ; page tables used
    lea     rsi, [rel pd_win]
    lea     rdx, [rel pt_win]
    xor     ecx, ecx
.pd:
    cmp     rcx, rax
    jae     .pdpt
    mov     r15, rcx
    shl     r15, 12
    add     r15, rdx
    or      r15, 3
    mov     [rsi + rcx*8], r15
    inc     rcx
    jmp     .pd
.pdpt:
    lea     rax, [rax + 511]
    shr     rax, 9                      ; GiB covered
    lea     rsi, [rel pdpt_win]
    lea     rdx, [rel pd_win]
    xor     ecx, ecx
.pdl:
    cmp     rcx, rax
    jae     .pml4
    mov     r15, rcx
    shl     r15, 12
    add     r15, rdx
    or      r15, 3
    mov     [rsi + rcx*8], r15
    inc     rcx
    jmp     .pdl
.pml4:
    lea     rax, [rel pdpt_win]
    or      rax, 3
    lea     rsi, [rel pml4_table]
    mov     [rsi + 16], rax             ; PML4[2]
    mov     rax, cr3
    mov     cr3, rax                    ; flush
    mov     [rel g_win_lo], r12
    mov     [rel g_win_hi], r13
    mov     rax, WIN_BASE
    jmp     .ret
.fail:
    xor     eax, eax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; ----------------------------------------------------------------------------
; void zapp_ai_init(void)
; ----------------------------------------------------------------------------
zapp_ai_init:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16                 ; [rsp+0]=7th arg slot, 16-byte aligned

    call    enable_avx2_cpu

    xor     r12d, r12d              ; found_pa = 0
    xor     r13d, r13d              ; found_sz = 0
    lea     r14, [rel str_src_none] ; src_tag

    ; 1. Check Multiboot1 modules
    cmp     dword [rel g_mb_magic], MB_BOOTLOADER_MAGIC
    jne     .probe_nvdimm
    mov     eax, [rel g_mb_info]
    test    eax, eax
    jz      .probe_nvdimm
    mov     edx, [rax]
    test    edx, (1 << 3)
    jz      .probe_nvdimm

    mov     r15d, [rax + 20]        ; mods_cnt = mbi[5]
    mov     ebx, [rax + 24]         ; mods = mbi[6] (zero-ext)
    mov     dword [rsp + 8], 0      ; i = 0

.mb_mod_loop:
    mov     eax, [rsp + 8]
    cmp     eax, r15d
    jae     .probe_nvdimm
    shl     rax, 4                  ; i * 16
    mov     ecx, [rbx + rax]        ; s (zero-ext to rcx)
    mov     edx, [rbx + rax + 4]    ; e (zero-ext to rdx)
    lea     r8, [rcx + 4096]
    cmp     rdx, r8
    jbe     .mb_mod_next
    mov     r8, MAX_MAPPED_PA
    cmp     rdx, r8
    ja      .mb_mod_next

    mov     r8, PHYS_DIRECT_BASE
    lea     rdi, [r8 + rcx]
    lea     rsi, [rel str_zapp_magic]
    mov     [rsp + 0], rcx          ; save s
    mov     [rsp + 12], edx         ; save e (32-bit, fits since Mb1Module is u32)
    mov     edx, 8
    call    zapp_strncmp
    test    eax, eax
    jnz     .mb_mod_next

    mov     r12, [rsp + 0]          ; found_pa = s
    mov     r13d, [rsp + 12]        ; e
    sub     r13, r12                ; found_sz = e - s
    lea     r14, [rel str_src_mb]

    ; Split model: the header says how big the whole model is. If this module is smaller,
    ; the rest follows as further modules (GRUB cannot find one 2.5 GiB block below 4 GiB
    ; on many machines). Map them back into one contiguous window.
    mov     r8, PHYS_DIRECT_BASE
    mov     rax, [r8 + r12 + ZMH_TOTAL_USED]
    cmp     rax, r13
    jbe     .model_checked          ; one module holds it all
    mov     r13, rax                ; found_sz = whole model
    mov     rdi, rbx                ; mods
    mov     esi, [rsp + 8]          ; first module index
    mov     edx, r15d               ; module count
    mov     rcx, rax                ; total bytes
    call    zapp_map_model_chunks
    test    rax, rax
    jnz     .split_ok
    xor     r12d, r12d              ; stitching failed: behave as if no model was found
    xor     r13d, r13d
    lea     r14, [rel str_src_none]
    jmp     .probe_nvdimm
.split_ok:
    mov     [rel g_model_virt], rax
    jmp     .model_checked

.mb_mod_next:
    inc     dword [rsp + 8]
    jmp     .mb_mod_loop

.probe_nvdimm:
    test    r12, r12
    jnz     .model_checked
    xor     ebx, ebx                ; i = 0
    lea     r15, [rel nvdimm_probes]
.nv_loop:
    cmp     ebx, 5
    jge     .model_checked
    mov     rax, [r15 + rbx*8]
    mov     rcx, PHYS_DIRECT_BASE
    lea     rdi, [rcx + rax]
    lea     rsi, [rel str_zapp_magic]
    mov     edx, 8
    call    zapp_strncmp
    test    eax, eax
    jnz     .nv_next
    mov     rax, [r15 + rbx*8]
    mov     rcx, PHYS_DIRECT_BASE
    mov     rdx, [rcx + rax + ZMH_TOTAL_USED]
    cmp     rdx, 1000000
    jbe     .nv_next
    mov     r12, rax
    mov     r13, rdx
    lea     r14, [rel str_src_nvdimm]
    jmp     .model_checked
.nv_next:
    inc     ebx
    jmp     .nv_loop

.model_checked:
    test    r12, r12
    jnz     .have_model
    mov     edi, 0x00AABBCC
    call    fb_console_set_fg
    lea     rdi, [rel str_ai_no_model]
    call    ai_printf
    jmp     .ret

.have_model:
    mov     [rel g_model_phys], r12
    mov     [rel g_model_size], r13

    mov     rdi, r12
    lea     rsi, [r12 + r13]
    cmp     qword [rel g_model_virt], 0
    je      .arena_span
    mov     rdi, [rel g_win_lo]     ; split model: avoid every module
    mov     rsi, [rel g_win_hi]
.arena_span:
    call    find_safe_arena_512mb
    mov     [rel g_arena_phys], rax

    ; Boot SMP AVX2 worker pool
    mov     rdi, PHYS_DIRECT_BASE
    add     rdi, rax
    add     rdi, AP_STACKS_OFF
    mov     esi, ZAPP_MAX_CPUS
    call    zapp_smp_init
    mov     [rel g_smp_cpus], eax

    mov     edi, 0x0055FFAA
    call    fb_console_set_fg

    lea     rdi, [rel str_ai_found]
    mov     rsi, r14                ; src_tag
    mov     rdx, [rel g_model_phys]
    mov     rcx, [rel g_model_size]
    shr     rcx, 20
    call    ai_printf

    call    zapp_smp_active_cpus
    lea     rdi, [rel str_ai_arena]
    mov     rsi, [rel g_arena_phys]
    mov     edx, eax
    mov     ecx, [rel g_smp_cpus]
    call    ai_printf

    ; zapp_llm_init(&g_llm, PA_TO_DIRECT(g_model_phys), PA_TO_DIRECT(g_arena_phys), zapp_smp_dispatch)
    lea     rdi, [rel g_llm]
    mov     rsi, [rel g_model_virt]
    test    rsi, rsi
    jnz     .have_base
    mov     rsi, PHYS_DIRECT_BASE
    add     rsi, [rel g_model_phys]
.have_base:
    mov     rdx, PHYS_DIRECT_BASE
    add     rdx, [rel g_arena_phys]
    lea     rcx, [rel zapp_smp_dispatch]
    call    zapp_llm_init
    test    al, al
    jnz     .llm_ok

    mov     edi, 0x00FF5566
    call    fb_console_set_fg
    lea     rdi, [rel str_ai_init_fail]
    call    ai_printf
    jmp     .ret

.llm_ok:
    mov     rax, [rel g_llm + ZLLM_HDR]
    mov     edx, [rax + ZMH_FLAGS]
    and     edx, ZAPP_MODEL_PATCH
    setnz   al
    mov     [rel g_patch_mode], al
    mov     byte [rel g_ai_ready], 1

    call    ui_init_split_screen

    ; HUD bar
    lea     rdi, [rel g_llm]
    call    zapp_llm_quant_name
    mov     rbx, rax                ; quant_name
    call    zapp_smp_active_cpus
    mov     r15d, eax               ; active_cpus

    mov     rax, [rel g_model_size]
    shr     rax, 20
    mov     [rsp], rax              ; 7th arg: model MiB
    lea     rdi, [rel g_hud_line]
    mov     esi, HUD_LINE_SIZE
    lea     rdx, [rel str_ai_hud_ready]
    mov     rcx, rbx
    mov     r8d, r15d
    mov     r9d, [rel g_smp_cpus]
    call    zapp_snprintf

    mov     edi, 0x00123828
    mov     esi, 0x0055FFAA
    lea     rdx, [rel g_hud_line]
    call    fb_draw_hud_bar

    mov     edi, 0x0055FFAA
    call    fb_console_set_fg

    lea     rdi, [rel str_ai_ready_msg]
    mov     rsi, rbx
    mov     rdx, [rel g_model_size]
    shr     rdx, 20
    call    ai_printf

    cmp     byte [rel g_patch_mode], 0
    je      .no_patch_banner
    lea     rdi, [rel str_ai_patch_msg]
    call    ai_printf
.no_patch_banner:
    call    zapp_smp_active_cpus
    lea     rdi, [rel str_ai_cores_msg]
    mov     esi, eax
    mov     edx, [rel g_smp_cpus]
    call    ai_printf

    call    zapp_ai_print_menu

.ret:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void zapp_ai_print_menu(void)
; ----------------------------------------------------------------------------
zapp_ai_print_menu:
    cmp     byte [rel g_ai_ready], 0
    je      .ret
    sub     rsp, 8
    xor     edi, edi
    call    ui_draw_controls_card

    mov     edi, 0x00FFD166
    call    fb_console_set_fg
    lea     rdi, [rel str_menu_hdr]
    call    ai_printf

    mov     edi, 0x00D8E2F0
    call    fb_console_set_fg
    lea     rdi, [rel str_menu_1]
    call    ai_printf
    lea     rdi, [rel str_menu_2]
    call    ai_printf
    lea     rdi, [rel str_menu_3]
    call    ai_printf
    lea     rdi, [rel str_menu_4]
    call    ai_printf
    lea     rdi, [rel str_menu_5]
    call    ai_printf
    lea     rdi, [rel str_menu_6]
    call    ai_printf
    lea     rdi, [rel str_menu_7]
    call    ai_printf
    add     rsp, 8
.ret:
    ret

; ----------------------------------------------------------------------------
; static int ai_prefill_cb(int done_toks, int total_toks, void *user_ctx)
; edi=done_toks, esi=total_toks, rdx=user_ctx -> eax (1=abort, 0=continue)
; ----------------------------------------------------------------------------
ai_prefill_cb:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 80                 ; [rsp+0..23]=stack args, [rsp+32..67]=badge[36], 16B aligned

    mov     r12d, edi               ; done_toks
    mov     r13d, esi               ; total_toks
    mov     r14, rdx                ; sc
    mov     [r14 + SC_PROMPT_TOKS], r13d

    call    ps2_poll_all
    cmp     byte [rel g_esc_pressed], 0
    jne     .abort

    call    timer_ns
    mov     rcx, [r14 + SC_T_START_NS]
    mov     ebx, 1                  ; el_ms = 1
    cmp     rax, rcx
    jbe     .el_ok
    sub     rax, rcx
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    test    rax, rax
    jz      .el_ok
    mov     rbx, rax                ; el_ms
.el_ok:
    ; pct = (total_toks > 0) ? (done_toks * 100) / total_toks : 0
    xor     r15d, r15d
    test    r13d, r13d
    jle     .pct_ok
    movsxd  rax, r12d
    imul    rax, rax, 100
    xor     edx, edx
    movsxd  rcx, r13d
    div     rcx
    mov     r15, rax
.pct_ok:
    ; tps_x10 = (done_toks > 0) ? (done_toks * 10000) / el_ms : 0
    xor     eax, eax
    test    r12d, r12d
    jle     .tps_ok
    movsxd  rax, r12d
    imul    rax, rax, 10000
    xor     edx, edx
    div     rbx
.tps_ok:
    xor     edx, edx
    mov     rcx, 10
    div     rcx                     ; rax = tps_x10/10, rdx = tps_x10%10
    mov     [rsp], rax              ; 7th arg
    mov     [rsp + 8], rdx          ; 8th arg
    call    zapp_smp_active_cpus
    mov     [rsp + 16], rax         ; 9th arg

    lea     rdi, [rel g_hud_line]
    mov     esi, HUD_LINE_SIZE
    lea     rdx, [rel str_prefill_hud]
    mov     ecx, r12d
    mov     r8d, r13d
    mov     r9, r15
    call    zapp_snprintf

    mov     edi, [r14 + SC_HUD_BG]
    mov     esi, [r14 + SC_HUD_FG]
    lea     rdx, [rel g_hud_line]
    call    fb_draw_hud_bar

    lea     rdi, [rsp + 32]         ; badge[36]
    mov     esi, 36
    lea     rdx, [rel str_prefill_badge]
    mov     ecx, r12d
    mov     r8d, r13d
    mov     r9, r15
    call    zapp_snprintf

    lea     rdi, [rsp + 32]
    mov     edx, [r14 + SC_HUD_BG]
    mov     ecx, [r14 + SC_HUD_FG]
    mov     esi, 0x004CC9F0
    cmp     edx, 0x009B111E
    jne     .border_ok
    mov     esi, 0x00FF3355
.border_ok:
    call    ui_set_viewport_state

    xor     eax, eax
    jmp     .ret
.abort:
    mov     eax, 1
.ret:
    add     rsp, 80
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; static int ai_stream_cb(const char *piece, int plen, int step, void *user_ctx)
; rdi=piece, esi=plen, edx=step, rcx=user_ctx -> eax (1=abort, 0=continue)
; ----------------------------------------------------------------------------
ai_stream_cb:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 32                 ; [rsp+0..15]=stack args, [rsp+16]=now, 16B aligned

    mov     r12, rdi                ; piece
    mov     r13d, esi               ; plen
    mov     r14d, edx               ; step
    mov     r15, rcx                ; sc

    call    timer_ns
    mov     [rsp + 16], rax         ; now
    test    r14d, r14d
    jnz     .not_first
    mov     [r15 + SC_T_FIRST_TOK_NS], rax
    lea     rdi, [rel str_stream_badge]
    mov     edx, [r15 + SC_HUD_BG]
    mov     ecx, [r15 + SC_HUD_FG]
    mov     esi, 0x004CC9F0
    cmp     edx, 0x009B111E
    jne     .sb_ok
    mov     esi, 0x00FF3355
.sb_ok:
    call    ui_set_viewport_state

.not_first:
    lea     eax, [r14d + 1]
    mov     [r15 + SC_GEN_TOKS], eax

    ; Stream token chars
    xor     ebx, ebx
.putc_loop:
    cmp     ebx, r13d
    jge     .putc_done
    movsx   edi, byte [r12 + rbx]
    call    console_putc
    inc     ebx
    jmp     .putc_loop

.putc_done:
    ; Poll PS/2 every 4 tokens
    test    r14d, 3
    jnz     .chk_hud
    call    ps2_poll_all
    cmp     byte [rel g_esc_pressed], 0
    jne     .abort

.chk_hud:
    test    r14d, 7
    jz      .do_hud
    cmp     r14d, 1
    jne     .cont

.do_hud:
    mov     rax, [rsp + 16]         ; now
    mov     rcx, [r15 + SC_T_FIRST_TOK_NS]
    mov     ebx, 1                  ; dec_ms = 1
    cmp     rax, rcx
    jbe     .dec_ok
    sub     rax, rcx
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    test    rax, rax
    jz      .dec_ok
    mov     rbx, rax
.dec_ok:
    lea     eax, [r14d + 1]
    movsxd  rax, eax
    imul    rax, rax, 10000
    xor     edx, edx
    div     rbx                     ; rax = tps_x10
    xor     edx, edx
    mov     rcx, 10
    div     rcx                     ; rax = tps/10, rdx = tps%10
    mov     r12, rax                ; save tps/10
    mov     [rsp], rdx              ; 7th arg: tps%10
    call    zapp_smp_active_cpus
    mov     [rsp + 8], rax          ; 8th arg: active_cpus

    lea     rdi, [rel g_hud_line]
    mov     esi, HUD_LINE_SIZE
    lea     rdx, [rel str_stream_hud]
    mov     rcx, [r15 + SC_MODE_LABEL]
    lea     r8d, [r14d + 1]
    mov     r9, r12
    call    zapp_snprintf

    mov     edi, [r15 + SC_HUD_BG]
    mov     esi, [r15 + SC_HUD_FG]
    lea     rdx, [rel g_hud_line]
    call    fb_draw_hud_bar

.cont:
    xor     eax, eax
    jmp     .ret
.abort:
    mov     eax, 1
.ret:
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; static void build_generate_prompt(const char *task, char *dst, size_t cap)
; rdi=task, rsi=dst, rdx=cap
; ----------------------------------------------------------------------------
build_generate_prompt:
    mov     r8, rdi                 ; task
    mov     rdi, rsi                ; dst
    mov     rsi, rdx                ; cap
    lea     rdx, [rel str_gen_prompt_fmt]
    lea     rcx, [rel SYSTEM_PROMPT_SHORT]
    jmp     zapp_snprintf           ; tail call!

; ----------------------------------------------------------------------------
; static void build_repair_prompt(task, broken_uasm, observation, dst, cap, patch_mode)
; rdi=task, rsi=broken_uasm, rdx=observation, rcx=dst, r8=cap, r9d=patch_mode
; ----------------------------------------------------------------------------
build_repair_prompt:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                 ; [rsp+0]=observation, [rsp+8]=patch_mode, [rsp+16]=ln, 16B align

    mov     [rsp], rdx              ; observation
    mov     [rsp + 8], r9d          ; patch_mode
    mov     r12, rsi                ; p = broken_uasm
    mov     r13, rcx                ; dst
    mov     r14, r8                 ; cap
    mov     r8, rdi                 ; task (5th arg to snprintf)

    ; Header
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel str_rep_hdr_fmt]
    lea     rcx, [rel SYSTEM_PROMPT_SHORT]
    call    zapp_snprintf
    movsxd  r15, eax                ; pos

    mov     dword [rsp + 16], 1     ; ln = 1
.ln_loop:
    cmp     byte [r12], 0
    je      .ln_done
    lea     rax, [r15 + 128]
    cmp     rax, r14
    jae     .ln_done

    mov     rbx, r12                ; ls = p
.ln_eol:
    movzx   eax, byte [r12]
    test    al, al
    jz      .ln_got_eol
    cmp     al, 10
    je      .ln_got_eol
    inc     r12
    jmp     .ln_eol
.ln_got_eol:
    mov     rbp, r12
    sub     rbp, rbx                ; llen = p - ls
    cmp     byte [r12], 10
    jne     .ln_chk_empty
    inc     r12
.ln_chk_empty:
    test    rbp, rbp
    jnz     .ln_emit
    cmp     byte [r12], 0
    je      .ln_done

.ln_emit:
    lea     rdi, [r13 + r15]
    mov     rsi, r14
    sub     rsi, r15
    lea     rdx, [rel str_rep_ln_fmt]
    mov     ecx, [rsp + 16]
    inc     dword [rsp + 16]
    call    zapp_snprintf
    movsxd  rax, eax
    add     r15, rax

    lea     rax, [r15 + rbp + 2]
    cmp     rax, r14
    jae     .ln_loop

    lea     rdi, [r13 + r15]
    mov     rsi, rbx
    mov     rdx, rbp
    call    zapp_memcpy
    add     r15, rbp
    mov     byte [r13 + r15], 10
    inc     r15
    mov     byte [r13 + r15], 0
    jmp     .ln_loop

.ln_done:
    lea     rdi, [r13 + r15]
    mov     rsi, r14
    sub     rsi, r15
    lea     rdx, [rel str_rep_tail_full]
    cmp     dword [rsp + 8], 0
    je      .tail_fmt_ok
    lea     rdx, [rel str_rep_tail_patch]
.tail_fmt_ok:
    mov     rcx, [rsp]              ; observation
    call    zapp_snprintf

    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; ============================================================================
; SECTION 4A: Ring-3 Monitored Execution & Forensics Capture
; ============================================================================
section .rodata
str_exc_de:         db "#DE", 0
str_exc_ud:         db "#UD", 0
str_exc_gp:         db "#GP", 0
str_exc_pf:         db "#PF", 0
str_exc_other:      db "#EXC", 0

str_syntax_err:     db "syntax error", 0
str_uasm_err_obs:   db "UASM ASSEMBLY ERROR at line %u: %s", 0
str_uasm_err_hud:   db "UASM ERR line %u: %s", 0
str_uasm_ok:        db "[uasm] OK: %ld B, %u insns -> Ring 3", 10, 0
str_live_ring3:     db "LIVE 60Hz (RING 3)", 0

str_pf_obs:         db "HARDWARE #PF at RIP=0x%016lX (line %u) on frame %u CR2=0x%016lX ERR=0x%016lX.", 0
str_pf_hud:         db "HARDWARE #PF at line %u CR2=0x%lX", 0
str_gp_obs:         db "HARDWARE #GP at RIP=0x%016lX (line %u) on frame %u ERR=0x%016lX.", 0
str_gp_hud:         db "HARDWARE #GP at line %u ERR=0x%lX", 0
str_exc_obs:        db "HARDWARE %s at RIP=0x%016lX (line %u) on frame %u.", 0
str_exc_hud:        db "HARDWARE %s at line %u (frame %u)", 0
str_to_obs:         db "TIMEOUT on frame %u at RIP=0x%016lX (line %u).", 0
str_to_hud:         db "APIC TIMEOUT at line %u (frame %u)", 0
str_vis_obs:        db "VISUAL CHECK FAILED: nonbg=%u, colors=%u. Draw multi-color graphics (>=2 colors, >32 px).", 0
str_vis_hud:        db "BLANK/STATIC SCREEN (nonbg=%u colors=%u)", 0

section .text

; ----------------------------------------------------------------------------
; static const char *exc_name(uint64_t vec)
; rdi=vec -> rax=cstr
; ----------------------------------------------------------------------------
exc_name:
    cmp     rdi, 0
    je      .de
    cmp     rdi, 6
    je      .ud
    cmp     rdi, 13
    je      .gp
    cmp     rdi, 14
    je      .pf
    lea     rax, [rel str_exc_other]
    ret
.de:
    lea     rax, [rel str_exc_de]
    ret
.ud:
    lea     rax, [rel str_exc_ud]
    ret
.gp:
    lea     rax, [rel str_exc_gp]
    ret
.pf:
    lea     rax, [rel str_exc_pf]
    ret

; ----------------------------------------------------------------------------
; static void compute_fb160_stats(uint32_t *out_nonbg, uint32_t *out_colors)
; rdi=out_nonbg, rsi=out_colors
; ----------------------------------------------------------------------------
compute_fb160_stats:
    push    rbx
    sub     rsp, 256                ; uint32_t uniq[64] at [rsp+0..255]

    lea     r8, [rel g_fb160_buf]
    xor     r9d, r9d                ; i = 0
    xor     r10d, r10d              ; nb = 0
    xor     r11d, r11d              ; nc = 0

.pix_loop:
    cmp     r9d, FB160_PIXELS
    jge     .done
    mov     eax, [r8 + r9*4]
    and     eax, 0x00FFFFFF
    test    eax, eax
    jz      .next_pix
    inc     r10d
    cmp     r11d, 64
    jae     .next_pix

    xor     ecx, ecx                ; j = 0
.uniq_loop:
    cmp     ecx, r11d
    jae     .add_uniq
    cmp     [rsp + rcx*4], eax
    je      .next_pix
    inc     ecx
    jmp     .uniq_loop
.add_uniq:
    mov     [rsp + r11*4], eax
    inc     r11d
.next_pix:
    inc     r9d
    jmp     .pix_loop

.done:
    mov     [rdi], r10d
    mov     [rsi], r11d
    add     rsp, 256
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; static void run160_monitored(src, len, max_frames, hud_ok_title, check_visual, out)
; rdi=src, rsi=len, edx=max_frames, rcx=hud_ok_title, r8d=check_visual, r9=out
; ----------------------------------------------------------------------------
run160_monitored:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 184                ; total below rbp = 224 (16B aligned)
    ; Frame layout:
    ;   [rsp + 0..15]   = outgoing stack args (7th, 8th)
    ;   [rsp + 16..135] = SandboxResult res (120B = SBR_SIZE)
    ;   [rsp + 144]     = hud_ok_title (dq)
    ;   [rsp + 152]     = max_frames (dd)
    ;   [rsp + 156]     = check_visual (dd)
    ;   [rsp + 160]     = nb (dd)
    ;   [rsp + 164]     = nc (dd)

    mov     r12, rdi                ; src
    mov     r13, rsi                ; len
    mov     [rsp + 152], edx        ; max_frames
    mov     [rsp + 144], rcx        ; hud_ok_title
    mov     [rsp + 156], r8d        ; check_visual
    mov     r14, r9                 ; out (RunOutcome *)

    mov     rdi, r14
    xor     esi, esi
    mov     edx, RO_SIZE
    call    zapp_memset

    ; Assemble uasm -> g_user_code_buf
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel g_user_code_buf]
    mov     ecx, USER_CODE_MAX
    call    uasm_assemble
    test    rax, rax
    jns     .asm_ok

    ; Assembly error
    mov     dword [r14 + RO_STATUS], RUN_ASM_ERR
    mov     eax, [rel g_uasm_err_line]
    mov     [r14 + RO_LINE], eax
    mov     r12, [rel g_uasm_err_msg]
    test    r12, r12
    jnz     .emsg_ok
    lea     r12, [rel str_syntax_err]
.emsg_ok:
    lea     rdi, [r14 + RO_OBS]
    mov     esi, 256
    lea     rdx, [rel str_uasm_err_obs]
    mov     ecx, [r14 + RO_LINE]
    mov     r8, r12
    call    zapp_snprintf

    lea     rdi, [r14 + RO_SHORT_HUD]
    mov     esi, 180
    lea     rdx, [rel str_uasm_err_hud]
    mov     ecx, [r14 + RO_LINE]
    mov     r8, r12
    call    zapp_snprintf
    jmp     .ret

.asm_ok:
    lea     rdi, [rel str_uasm_ok]
    mov     rsi, rax
    mov     edx, [rel g_uasm_n_insns]
    call    ai_printf

    cmp     dword [rel g_split_mode], 0
    je      .full_clear
    mov     edi, VIEW_X
    mov     esi, VIEW_Y
    mov     edx, VIEW_W
    mov     ecx, VIEW_H
    mov     r8d, 0x00070B12
    call    fb_fill_rect
    lea     rdi, [rel str_live_ring3]
    mov     esi, 0x0038EF7D
    mov     edx, 0x00123828
    mov     ecx, 0x0055FFAA
    call    ui_set_viewport_state
    jmp     .start_sandbox
.full_clear:
    mov     edi, 0x000A0E14
    call    fb_clear_app

.start_sandbox:
    call    sandbox_reset_160
    call    ps2_flush_keys
    mov     edi, 0x00123828
    mov     esi, 0x0055FFAA
    mov     rdx, [rsp + 144]        ; hud_ok_title
    call    fb_draw_hud_bar

    xor     r15d, r15d              ; frame = 0
.frame_loop:
    mov     eax, [rsp + 152]        ; max_frames
    test    eax, eax
    jz      .run_frame
    cmp     r15d, eax
    jae     .loop_done

.run_frame:
    call    ps2_sample_input5
    mov     ebx, eax                ; input5

    cmp     byte [rel g_esc_pressed], 0
    jne     .user_abort
    cmp     byte [rel g_abi_page + 0x70], 0
    jne     .user_abort

    ; ticks_ms = (frame * 1000) / 60
    mov     eax, r15d
    imul    rax, rax, 1000
    xor     edx, edx
    mov     ecx, 60
    div     rcx

    mov     edi, eax                ; ticks_ms
    mov     esi, ebx                ; input5
    mov     edx, 150                ; timeout_ms
    lea     rcx, [rsp + 16]         ; &res
    call    sandbox_run_frame160

    mov     rax, [rsp + 16 + SBR_REASON]
    cmp     rax, SB_REASON_FAULT
    je      .handle_fault
    cmp     rax, SB_REASON_TIMEOUT
    je      .handle_timeout
    cmp     rax, SB_REASON_ABORT
    je      .user_abort

    lea     rdi, [rel g_fb160_buf]
    call    fb_blit_160x120_6x

    cmp     qword [rsp + 16 + SBR_RAX], 1
    jne     .chk_mid_vis
    inc     r15d
    jmp     .loop_done

.chk_mid_vis:
    cmp     dword [rsp + 156], 0    ; check_visual
    je      .delay_frame
    cmp     dword [rsp + 152], 0    ; max_frames == 0
    jne     .delay_frame
    cmp     r15d, 59
    jne     .delay_frame

    lea     rdi, [rsp + 160]        ; &nb
    lea     rsi, [rsp + 164]        ; &nc
    call    compute_fb160_stats
    mov     eax, [rsp + 160]
    mov     ecx, [rsp + 164]
    cmp     eax, 32
    jb      .mid_vis_fail
    cmp     ecx, 2
    jae     .delay_frame
.mid_vis_fail:
    call    ps2_flush_keys
    mov     dword [r14 + RO_STATUS], RUN_VISUAL_ERR
    lea     eax, [r15d + 1]
    mov     [r14 + RO_FRAMES], eax
    mov     eax, [rsp + 160]
    mov     [r14 + RO_NONBG], eax
    mov     ecx, [rsp + 164]
    mov     [r14 + RO_COLORS], ecx
    jmp     .fmt_vis_err

.delay_frame:
    mov     edi, 4000
    cmp     dword [rsp + 152], 0
    jne     .do_delay
    mov     edi, 16000
.do_delay:
    call    pit_delay_us
    inc     r15d
    jmp     .frame_loop

.user_abort:
    call    ps2_flush_keys
    mov     dword [r14 + RO_STATUS], RUN_ABORT
    mov     [r14 + RO_FRAMES], r15d
    lea     rdi, [r14 + RO_NONBG]
    lea     rsi, [r14 + RO_COLORS]
    call    compute_fb160_stats
    jmp     .ret

.handle_fault:
    call    ps2_flush_keys
    mov     dword [r14 + RO_STATUS], RUN_FAULT
    mov     [r14 + RO_FRAMES], r15d
    mov     rax, [rsp + 16 + SBR_VEC]
    mov     [r14 + RO_VEC], rax
    mov     rax, [rsp + 16 + SBR_RIP]
    mov     [r14 + RO_RIP], rax
    mov     rax, [rsp + 16 + SBR_CR2]
    mov     [r14 + RO_CR2], rax
    mov     rax, [rsp + 16 + SBR_ERR]
    mov     [r14 + RO_ERR], rax

    xor     eax, eax
    mov     rdi, [r14 + RO_RIP]
    mov     rcx, USER_CODE_VA
    cmp     rdi, rcx
    jb      .flt_line_ok
    sub     rdi, rcx
    call    uasm_lookup_line
.flt_line_ok:
    mov     [r14 + RO_LINE], eax

    mov     rdi, [r14 + RO_VEC]
    call    exc_name
    mov     r12, rax                ; en

    mov     rax, [r14 + RO_VEC]
    cmp     rax, 14
    je      .fmt_pf
    cmp     rax, 13
    je      .fmt_gp

    ; Generic hardware exception
    mov     [rsp], r15              ; 7th arg: frame
    lea     rdi, [r14 + RO_OBS]
    mov     esi, 256
    lea     rdx, [rel str_exc_obs]
    mov     rcx, r12
    mov     r8, [r14 + RO_RIP]
    mov     r9d, [r14 + RO_LINE]
    call    zapp_snprintf

    lea     rdi, [r14 + RO_SHORT_HUD]
    mov     esi, 180
    lea     rdx, [rel str_exc_hud]
    mov     rcx, r12
    mov     r8d, [r14 + RO_LINE]
    mov     r9d, r15d
    call    zapp_snprintf
    jmp     .ret

.fmt_pf:
    mov     rax, [r14 + RO_CR2]
    mov     [rsp], rax              ; 7th arg: cr2
    mov     rax, [r14 + RO_ERR]
    mov     [rsp + 8], rax          ; 8th arg: err
    lea     rdi, [r14 + RO_OBS]
    mov     esi, 256
    lea     rdx, [rel str_pf_obs]
    mov     rcx, [r14 + RO_RIP]
    mov     r8d, [r14 + RO_LINE]
    mov     r9d, r15d
    call    zapp_snprintf

    lea     rdi, [r14 + RO_SHORT_HUD]
    mov     esi, 180
    lea     rdx, [rel str_pf_hud]
    mov     ecx, [r14 + RO_LINE]
    mov     r8, [r14 + RO_CR2]
    call    zapp_snprintf
    jmp     .ret

.fmt_gp:
    mov     rax, [r14 + RO_ERR]
    mov     [rsp], rax              ; 7th arg: err
    lea     rdi, [r14 + RO_OBS]
    mov     esi, 256
    lea     rdx, [rel str_gp_obs]
    mov     rcx, [r14 + RO_RIP]
    mov     r8d, [r14 + RO_LINE]
    mov     r9d, r15d
    call    zapp_snprintf

    lea     rdi, [r14 + RO_SHORT_HUD]
    mov     esi, 180
    lea     rdx, [rel str_gp_hud]
    mov     ecx, [r14 + RO_LINE]
    mov     r8, [r14 + RO_ERR]
    call    zapp_snprintf
    jmp     .ret

.handle_timeout:
    call    ps2_flush_keys
    mov     dword [r14 + RO_STATUS], RUN_TIMEOUT
    mov     [r14 + RO_FRAMES], r15d
    mov     rax, [rsp + 16 + SBR_RIP]
    mov     [r14 + RO_RIP], rax

    xor     eax, eax
    mov     rdi, [r14 + RO_RIP]
    mov     rcx, USER_CODE_VA
    cmp     rdi, rcx
    jb      .to_line_ok
    sub     rdi, rcx
    call    uasm_lookup_line
.to_line_ok:
    mov     [r14 + RO_LINE], eax

    lea     rdi, [r14 + RO_OBS]
    mov     esi, 256
    lea     rdx, [rel str_to_obs]
    mov     ecx, r15d
    mov     r8, [r14 + RO_RIP]
    mov     r9d, eax
    call    zapp_snprintf

    lea     rdi, [r14 + RO_SHORT_HUD]
    mov     esi, 180
    lea     rdx, [rel str_to_hud]
    mov     ecx, [r14 + RO_LINE]
    mov     r8d, r15d
    call    zapp_snprintf
    jmp     .ret

.loop_done:
    call    ps2_flush_keys
    mov     dword [r14 + RO_STATUS], RUN_OK
    mov     [r14 + RO_FRAMES], r15d
    lea     rdi, [r14 + RO_NONBG]
    lea     rsi, [r14 + RO_COLORS]
    call    compute_fb160_stats

    cmp     dword [rsp + 156], 0    ; check_visual
    je      .ret
    cmp     dword [r14 + RO_NONBG], 32
    jb      .post_vis_fail
    cmp     dword [r14 + RO_COLORS], 2
    jae     .ret

.post_vis_fail:
    mov     dword [r14 + RO_STATUS], RUN_VISUAL_ERR
.fmt_vis_err:
    lea     rdi, [r14 + RO_OBS]
    mov     esi, 256
    lea     rdx, [rel str_vis_obs]
    mov     ecx, [r14 + RO_NONBG]
    mov     r8d, [r14 + RO_COLORS]
    call    zapp_snprintf

    lea     rdi, [r14 + RO_SHORT_HUD]
    mov     esi, 180
    lea     rdx, [rel str_vis_hud]
    mov     ecx, [r14 + RO_NONBG]
    mov     r8d, [r14 + RO_COLORS]
    call    zapp_snprintf

.ret:
    lea     rsp, [rbp - 40]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; ============================================================================
; SECTION 4B: Full AI Generate + Live Repair Loop & Shell Command Dispatch
; ============================================================================
section .rodata
str_ai_not_loaded:      db "[ai] Model not loaded! Attach minicpm5-2b-zeroapp.zappm.", 10, 0
str_task_hdr:           db 10, "=== TASK ===", 10, "%s", 10, 0
str_launching_r3:       db "[ai] Launching app in Ring 3...", 10, 0
str_hud_gen_init:       db "MiniCPM5-2B GENERATING (%d AVX2 cores)... | ESC=cancel", 0
str_badge_gen:          db "AI GENERATING uasm...", 0
str_streaming_uasm:     db "[ai] Streaming x86-64 uasm...", 10, 0
str_mode_ai_gen:        db "AI GEN", 0
str_gen_done:           db 10, "[ai] Generated %d tok in %lu ms (prefill %d tok in %lu ms, decode %lu.%lu tok/s)", 10, 0
str_gen_cancelled:      db "AI GENERATION CANCELLED (ESC) -> shell ready", 0
str_gen_failed:         db "AI GENERATION FAILED -> shell ready", 0

str_ok_hud_rep:         db "AI REPAIRED (try %d/%d, %lu.%lu tok/s) | Arrows+Space | ESC/q=shell", 0
str_ok_hud_r3:          db "RING 3 SANDBOX (160x120 6x) | Arrows+Space | ESC/q=shell", 0
str_ok_hud_gen:         db "AI APP RUNNING (%lu.%lu tok/s) | Arrows+Space | ESC/q=shell", 0
str_fmt_s:              db "%s", 0
str_patch_fmt_hud:      db "PATCH FORMAT ERROR", 0
str_telem_fmt:          db "Last: %d tok @ %lu.%lu tok/s | repairs=%d | %u frames | %u colors", 0
str_stage3_pass:        db "[%s] PASS attempts=%d frames=%u nonbg=%u colors=%u ptok=%d gtok=%d prefill_ms=%lu decode_ms=%lu decode_tps=%lu.%lu", 10, 0
str_hud_exited:         db "ZERO-APP OS | App exited -> left code preserved, shell ready", 0
str_badge_exited:       db "EXITED (READY)", 0
str_app_exited:         db "[app] exited cleanly (%u frames).", 10, 0

str_fault_hud_fmt:      db "%s -> MiniCPM5-2B %s (%d/%d)...", 0
str_word_patching:      db "PATCHING", 0
str_word_repairing:     db "REPAIRING", 0
str_badge_fault:        db "FAULT CAUGHT -> REPAIRING!", 0
str_vp_fault_1:         db "HARDWARE FAULT INTERCEPTED", 0
str_vp_fault_2:         db "MiniCPM5-2B live-patching on left panel...", 0
str_fault_caught:       db 10, "[FAULT CAUGHT] %s", 10, 0
str_rep_exhausted:      db "%s | Repair exhausted (%d/%d) -> kernel alive!", 0
str_stage3_fail:        db "[%s] FAIL attempts=%d last_obs=%s", 10, 0

str_hw_intercept:       db "=== HARDWARE FAULT INTERCEPTED BY RING 0 ===", 10, 0
str_ai_rep_hdr:         db "--- AI %s %d/%d (%d AVX2 cores) ---", 10, 0
str_word_PATCH:         db "PATCH", 0
str_word_REPAIR:        db "REPAIR", 0
str_rlabel_patch:       db "AI PATCH %d/%d", 0
str_rlabel_repair:      db "AI REPAIR %d/%d", 0
str_rep_done:           db 10, "[ai] %s %d/%d done: %d tok in %lu ms (prefill %d tok in %lu ms, decode %lu.%lu tok/s)", 10, 0
str_word_Patch:         db "Patch", 0
str_word_Repair:        db "Repair", 0
str_rep_cancelled:      db "AI REPAIR CANCELLED (ESC) -> shell ready", 0
str_rep_failed:         db "AI REPAIR FAILED -> shell ready", 0
str_patch_applied:      db "[ai] Applied surgical PATCH (%d B).", 10, 0
str_patch_err_obs:      db "PATCH FORMAT ERROR: invalid PATCH syntax or out-of-range lines. Emit 1-based PATCH <start> <end> ... END.", 0
str_patch_rejected:     db "[ai] Malformed PATCH rejected; original uasm preserved.", 10, 0

str_tag_repair:         db "STAGE3_REPAIR", 0
str_tag_gen:            db "STAGE3_GEN", 0
str_tag_patch:          db "STAGE3_PATCH", 0

align 16
str_mandel_v1:
    db "160x120 Q10 Mandelbrot set in deep-blue to white gradient (28 iters). Arrows pan real/imag viewport smoothly.", 0

align 16
str_mandel_v2:
    db "Render a blue Mandelbrot fractal at 160x120, one frame per call. Store pan X and pan Y at [rbp+4] and [rbp+8] in Arena, initially -512 and 0. Arrows change those offsets. Use r8d for row, r9d for column. Use this mapping and 28-iteration Q10 escape loop inside the pixel loop, then color the pixel from ecx:", 10
    db "mov r10d,r9d", 10
    db "sub r10d,80", 10
    db "imul r10d,r10d,20", 10
    db "add r10d,[rbp+4]", 10
    db "mov r11d,r8d", 10
    db "sub r11d,60", 10
    db "imul r11d,r11d,20", 10
    db "add r11d,[rbp+8]", 10
    db "xor esi,esi", 10
    db "xor edx,edx", 10
    db "xor ecx,ecx", 10
    db "iter:", 10
    db "mov eax,esi", 10
    db "imul eax,esi", 10
    db "sar eax,10", 10
    db "mov ebx,edx", 10
    db "imul ebx,edx", 10
    db "sar ebx,10", 10
    db "mov r12d,eax", 10
    db "add r12d,ebx", 10
    db "cmp r12d,4096", 10
    db "ja color", 10
    db "sub eax,ebx", 10
    db "add eax,r10d", 10
    db "imul edx,esi", 10
    db "sar edx,9", 10
    db "add edx,r11d", 10
    db "mov esi,eax", 10
    db "inc ecx", 10
    db "cmp ecx,28", 10
    db "jb iter", 10
    db "color:", 0

str_snow_prompt:
    db "Falling white/cyan snow on 160x120 accumulating at bottom. Left/Right blows wind, Action triggers blizzard.", 0

str_cmd_menu:           db "menu", 0
str_cmd_threads:        db "threads ", 0
str_smp_workers:        db "[smp] Active AVX2 workers: %d / %d", 10, 0
str_cmd_patchmode:      db "patchmode", 0
str_cmd_patchmode_on:   db "patchmode on", 0
str_cmd_patchmode_off:  db "patchmode off", 0
str_pm_status:          db "[ai] Repair mode: %s", 10, 0
str_pm_patch_desc:      db "PATCH (up to 6 surgical steps)", 0
str_pm_full_desc:       db "FULL-REWRITE (up to 3 steps)", 0
str_pm_set_on:          db "[ai] Repair mode set to PATCH (up to 6 surgical steps).", 10, 0
str_pm_set_off:         db "[ai] Repair mode set to FULL-REWRITE (up to 3 steps).", 10, 0
str_cmd_patchtest:      db "patchtest", 0
str_cmd_repairtest:     db "repairtest", 0
str_cmd_repairtest2:    db "repairtest 2", 0
str_cmd_repairtest3:    db "repairtest 3", 0
str_cmd_repairtest5:    db "repairtest 5", 0
str_cmd_gentest:        db "gentest", 0
str_cmd_gentest_sp:     db "gentest ", 0
str_cmd_1:              db "1", 0
str_cmd_demo_pf:        db "demo pf", 0
str_cmd_2:              db "2", 0
str_cmd_demo_mandel:    db "demo mandel", 0
str_cmd_3:              db "3", 0
str_cmd_demo_ud:        db "demo ud", 0
str_cmd_4:              db "4", 0
str_cmd_5:              db "5", 0
str_cmd_6:              db "6", 0
str_cmd_7:              db "7", 0
str_cmd_ai_sp:          db "ai ", 0
str_badge_arkanoid:     db "LIVE 60Hz (ARKANOID)", 0
str_name_arkanoid160:   db "arkanoid160", 0

section .text

; ----------------------------------------------------------------------------
; static bool run_ai_pipeline(task_prompt, initial_broken_uasm, max_frames, max_repairs, test_tag)
; rdi=task_prompt, rsi=initial_broken_uasm, edx=max_frames, ecx=max_repairs, r8=test_tag -> al (0/1)
; ----------------------------------------------------------------------------
run_ai_pipeline:
    cmp     byte [rel g_ai_ready], 0
    jne     .ready
    sub     rsp, 8
    mov     edi, 0x00FF5566
    call    fb_console_set_fg
    lea     rdi, [rel str_ai_not_loaded]
    call    ai_printf
    xor     eax, eax
    add     rsp, 8
    ret

.ready:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 1320               ; 40 + 1320 = 1360 = 85 * 16 (16-byte aligned)

    ; Save args & zero counters
    mov     [rsp + 1184], rdi       ; task_prompt
    mov     [rsp + 1192], rsi       ; initial_broken_uasm
    mov     [rsp + 1232], edx       ; max_frames
    mov     [rsp + 1236], ecx       ; max_repairs
    mov     [rsp + 1200], r8        ; test_tag
    mov     qword [rsp + 1208], 0   ; last_prefill_ms
    mov     qword [rsp + 1216], 0   ; last_decode_ms
    mov     qword [rsp + 1224], 0   ; last_tps_x10
    mov     dword [rsp + 1244], 0   ; total_prompt_toks
    mov     dword [rsp + 1248], 0   ; total_gen_toks
    mov     dword [rsp + 1252], 0   ; repair_attempt
    mov     byte  [rsp + 1268], 0   ; had_repair
    mov     byte  [rsp + 1269], 0   ; has_patch_err
    mov     byte  [rsp + 544],  0   ; patch_err_obs[0] = '\0'

    mov     edi, 0x0066CCFF
    call    fb_console_set_fg
    lea     rdi, [rel str_task_hdr]
    mov     rsi, [rsp + 1184]
    call    ai_printf

    mov     rsi, [rsp + 1192]       ; initial_broken_uasm
    test    rsi, rsi
    jz      .gen_from_scratch

    ; Copy initial_broken_uasm into g_uasm_buf
    mov     rdi, rsi
    call    zapp_strlen
    mov     rbx, rax
    cmp     rbx, UASM_BUF_SIZE
    jb      .blen_ok
    mov     rbx, UASM_BUF_SIZE - 1
.blen_ok:
    lea     rdi, [rel g_uasm_buf]
    mov     rsi, [rsp + 1192]
    mov     rdx, rbx
    call    zapp_memcpy
    lea     rdi, [rel g_uasm_buf]
    mov     byte [rdi + rbx], 0

    mov     edi, 0x00FFD166
    call    fb_console_set_fg
    lea     rdi, [rel str_launching_r3]
    call    ai_printf
    jmp     .repair_loop_init

.gen_from_scratch:
    mov     rdi, [rsp + 1184]
    lea     rsi, [rel g_prompt_buf]
    mov     edx, PROMPT_BUF_SIZE
    call    build_generate_prompt

    call    zapp_smp_active_cpus
    lea     rdi, [rel g_hud_line]
    mov     esi, HUD_LINE_SIZE
    lea     rdx, [rel str_hud_gen_init]
    mov     ecx, eax
    call    zapp_snprintf

    mov     edi, 0x00142848
    mov     esi, 0x0066CCFF
    lea     rdx, [rel g_hud_line]
    call    fb_draw_hud_bar

    lea     rdi, [rel str_badge_gen]
    mov     esi, 0x004CC9F0
    mov     edx, 0x00142848
    mov     ecx, 0x0066CCFF
    call    ui_set_viewport_state

    mov     edi, 0x00A8DADC
    call    fb_console_set_fg
    lea     rdi, [rel str_streaming_uasm]
    call    ai_printf
    mov     edi, 0x00E8EEF8
    call    fb_console_set_fg

    ; Initialize StreamCtx at [rsp + 1136]
    lea     rdi, [rsp + 1136]
    xor     esi, esi
    mov     edx, SC_SIZE
    call    zapp_memset
    lea     rax, [rel str_mode_ai_gen]
    mov     [rsp + 1136 + SC_MODE_LABEL], rax
    mov     dword [rsp + 1136 + SC_HUD_BG], 0x00142848
    mov     dword [rsp + 1136 + SC_HUD_FG], 0x0066CCFF
    call    timer_ns
    mov     [rsp + 1136 + SC_T_START_NS], rax

    mov     dword [rsp + 1260], 0   ; ptok
    mov     dword [rsp + 1264], 0   ; gtok
    call    ps2_flush_keys
    call    zapp_smp_wake

    lea     rax, [rsp + 1260]
    mov     [rsp + 0], rax          ; 7th: &ptok
    lea     rax, [rsp + 1264]
    mov     [rsp + 8], rax          ; 8th: &gtok
    lea     rax, [rel ai_stream_cb]
    mov     [rsp + 16], rax         ; 9th: ai_stream_cb
    lea     rax, [rel ai_prefill_cb]
    mov     [rsp + 24], rax         ; 10th: ai_prefill_cb
    lea     rax, [rsp + 1136]
    mov     [rsp + 32], rax         ; 11th: &sc

    lea     rdi, [rel g_llm]
    lea     rsi, [rel g_prompt_buf]
    lea     rdx, [rel g_gen_raw_buf]
    mov     ecx, GEN_RAW_BUF_SIZE
    mov     r8d, 2600
    mov     r9d, 1
    call    zapp_llm_generate_raw
    mov     r12d, eax               ; olen

    call    zapp_smp_sleep
    call    timer_ns
    mov     r13, rax                ; t_end

    mov     eax, [rsp + 1260]       ; ptok
    add     [rsp + 1244], eax
    mov     eax, [rsp + 1264]       ; gtok
    add     [rsp + 1248], eax

    ; Timing stats
    mov     rax, [rsp + 1136 + SC_T_FIRST_TOK_NS]
    mov     rcx, [rsp + 1136 + SC_T_START_NS]
    cmp     rax, rcx
    jbe     .gen_pf_done
    sub     rax, rcx
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    mov     [rsp + 1208], rax       ; last_prefill_ms
.gen_pf_done:
    mov     rcx, [rsp + 1136 + SC_T_FIRST_TOK_NS]
    test    rcx, rcx
    jz      .gen_dec_chk
    cmp     r13, rcx
    jbe     .gen_dec_chk
    mov     rax, r13
    sub     rax, rcx
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    mov     [rsp + 1216], rax       ; last_decode_ms
.gen_dec_chk:
    cmp     qword [rsp + 1216], 0
    jne     .gen_tps
    mov     qword [rsp + 1216], 1
.gen_tps:
    movsxd  rax, dword [rsp + 1264] ; gtok
    imul    rax, rax, 10000
    xor     edx, edx
    div     qword [rsp + 1216]
    mov     [rsp + 1224], rax       ; last_tps_x10

    xor     edx, edx
    mov     rcx, 10
    div     rcx                     ; rax=tps/10, rdx=tps%10
    mov     [rsp + 0], rdx          ; 7th arg
    lea     rdi, [rel str_gen_done]
    mov     esi, [rsp + 1264]       ; gtok
    mov     rdx, [rsp + 1216]       ; last_decode_ms
    mov     ecx, [rsp + 1260]       ; ptok
    mov     r8, [rsp + 1208]        ; last_prefill_ms
    mov     r9, rax                 ; tps/10
    call    ai_printf

    cmp     r12d, -2
    jne     .gen_chk_err
    mov     edi, 0x00222A3A
    mov     esi, 0x00AADDFF
    lea     rdx, [rel str_gen_cancelled]
    call    fb_draw_hud_bar
    xor     eax, eax
    jmp     .ret
.gen_chk_err:
    test    r12d, r12d
    jg      .gen_extract
    mov     edi, 0x008A1118
    mov     esi, 0x00FFFFFF
    lea     rdx, [rel str_gen_failed]
    call    fb_draw_hud_bar
    xor     eax, eax
    jmp     .ret

.gen_extract:
    lea     rdi, [rel g_gen_raw_buf]
    lea     rsi, [rel g_uasm_buf]
    mov     edx, UASM_BUF_SIZE
    call    extract_uasm_clean

.repair_loop_init:
    mov     eax, [rsp + 1236]       ; max_repairs
    cmp     byte [rel g_patch_mode], 0
    je      .eff_ok
    mov     eax, 6
.eff_ok:
    mov     [rsp + 1240], eax       ; eff_max_repairs
    mov     dword [rsp + 1256], 0   ; attempt = 0

.repair_loop:
    mov     eax, [rsp + 1256]
    cmp     eax, [rsp + 1240]
    jg      .ret_false

    ; Build ok_hud at [rsp + 800]
    cmp     byte [rsp + 1268], 0    ; had_repair
    jne     .hud_repaired
    cmp     qword [rsp + 1192], 0   ; initial_broken_uasm
    jne     .hud_r3
    ; AI APP RUNNING
    mov     rax, [rsp + 1224]
    xor     edx, edx
    mov     rcx, 10
    div     rcx
    mov     r8, rdx
    lea     rdi, [rsp + 800]
    mov     esi, 180
    lea     rdx, [rel str_ok_hud_gen]
    mov     rcx, rax
    call    zapp_snprintf
    jmp     .hud_ready
.hud_r3:
    lea     rdi, [rsp + 800]
    mov     esi, 180
    lea     rdx, [rel str_ok_hud_r3]
    call    zapp_snprintf
    jmp     .hud_ready
.hud_repaired:
    mov     rax, [rsp + 1224]
    xor     edx, edx
    mov     rcx, 10
    div     rcx
    mov     [rsp + 0], rdx          ; 7th arg: tps%10
    lea     rdi, [rsp + 800]
    mov     esi, 180
    lea     rdx, [rel str_ok_hud_rep]
    mov     ecx, [rsp + 1252]       ; repair_attempt
    mov     r8d, [rsp + 1240]       ; eff_max_repairs
    mov     r9, rax                 ; tps/10
    call    zapp_snprintf

.hud_ready:
    cmp     byte [rsp + 1269], 0    ; has_patch_err
    je      .do_run160

    lea     rdi, [rsp + 48]         ; &out
    xor     esi, esi
    mov     edx, RO_SIZE
    call    zapp_memset
    mov     dword [rsp + 48 + RO_STATUS], RUN_ASM_ERR
    lea     rdi, [rsp + 48 + RO_OBS]
    mov     esi, 256
    lea     rdx, [rel str_fmt_s]
    lea     rcx, [rsp + 544]        ; patch_err_obs
    call    zapp_snprintf
    lea     rdi, [rsp + 48 + RO_SHORT_HUD]
    mov     esi, 180
    lea     rdx, [rel str_patch_fmt_hud]
    call    zapp_snprintf
    mov     byte [rsp + 1269], 0
    jmp     .chk_outcome

.do_run160:
    lea     rdi, [rel g_uasm_buf]
    call    zapp_strlen
    lea     rdi, [rel g_uasm_buf]
    mov     rsi, rax
    mov     edx, [rsp + 1232]       ; max_frames
    lea     rcx, [rsp + 800]        ; ok_hud
    movzx   r8d, byte [rel g_patch_mode]
    lea     r9, [rsp + 48]          ; &out
    call    run160_monitored

.chk_outcome:
    mov     eax, [rsp + 48 + RO_STATUS]
    cmp     eax, RUN_OK
    je      .run_success
    cmp     eax, RUN_ABORT
    je      .run_success
    jmp     .run_faulted

.run_success:
    mov     rax, [rsp + 1224]
    xor     edx, edx
    mov     rcx, 10
    div     rcx                     ; rax=tps/10, rdx=tps%10
    mov     r8, rdx
    mov     r9d, [rsp + 1252]       ; repair_attempt -> 7th arg!
    mov     [rsp + 0], r9
    mov     r10d, [rsp + 48 + RO_FRAMES]
    mov     [rsp + 8], r10          ; 8th arg: frames
    mov     r10d, [rsp + 48 + RO_COLORS]
    mov     [rsp + 16], r10         ; 9th arg: colors

    lea     rdi, [rsp + 992]        ; telem[96]
    mov     esi, 96
    lea     rdx, [rel str_telem_fmt]
    mov     ecx, [rsp + 1248]       ; total_gen_toks
    mov     r9, r8                  ; 6th arg: tps%10
    mov     r8, rax                 ; 5th arg: tps/10
    call    zapp_snprintf

    lea     rdi, [rsp + 992]
    call    ui_draw_controls_card

    mov     rsi, [rsp + 1200]       ; test_tag
    test    rsi, rsi
    jz      .chk_interactive_exit

    mov     rax, [rsp + 1224]
    xor     edx, edx
    mov     rcx, 10
    div     rcx                     ; rax=tps/10, rdx=tps%10
    mov     r10d, [rsp + 1244]      ; total_prompt_toks
    mov     [rsp + 0], r10          ; 7th
    mov     r10d, [rsp + 1248]      ; total_gen_toks
    mov     [rsp + 8], r10          ; 8th
    mov     r10, [rsp + 1208]       ; last_prefill_ms
    mov     [rsp + 16], r10         ; 9th
    mov     r10, [rsp + 1216]       ; last_decode_ms
    mov     [rsp + 24], r10         ; 10th
    mov     [rsp + 32], rax         ; 11th: tps/10
    mov     [rsp + 40], rdx         ; 12th: tps%10

    lea     rdi, [rel str_stage3_pass]
    mov     edx, [rsp + 1252]       ; repair_attempt
    mov     ecx, [rsp + 48 + RO_FRAMES]
    mov     r8d, [rsp + 48 + RO_NONBG]
    mov     r9d, [rsp + 48 + RO_COLORS]
    call    ai_printf

.chk_interactive_exit:
    cmp     dword [rsp + 1232], 0   ; max_frames == 0
    jne     .ret_true
    mov     edi, 0x00123828
    mov     esi, 0x0055FFAA
    lea     rdx, [rel str_hud_exited]
    call    fb_draw_hud_bar

    lea     rdi, [rel str_badge_exited]
    mov     esi, 0x002A486B
    mov     edx, 0x001B2B44
    mov     ecx, 0x00AADDFF
    call    ui_set_viewport_state

    mov     edi, 0x0055FFAA
    call    fb_console_set_fg
    lea     rdi, [rel str_app_exited]
    mov     esi, [rsp + 48 + RO_FRAMES]
    call    ai_printf

.ret_true:
    mov     eax, 1
    jmp     .ret

.run_faulted:
    ; Flash RED HUD + RED viewport border
    mov     eax, [rsp + 1240]
    mov     [rsp + 0], rax          ; 7th arg: eff_max_repairs
    lea     r8, [rel str_word_repairing]
    cmp     byte [rel g_patch_mode], 0
    je      .flt_word_ok
    lea     r8, [rel str_word_patching]
.flt_word_ok:
    lea     rdi, [rel g_hud_line]
    mov     esi, HUD_LINE_SIZE
    lea     rdx, [rel str_fault_hud_fmt]
    lea     rcx, [rsp + 48 + RO_SHORT_HUD]
    mov     r9d, [rsp + 1256]
    inc     r9d                     ; attempt + 1
    call    zapp_snprintf

    mov     edi, 0x009B111E
    mov     esi, 0x00FFFFFF
    lea     rdx, [rel g_hud_line]
    call    fb_draw_hud_bar

    lea     rdi, [rel str_badge_fault]
    mov     esi, 0x00FF3355
    mov     edx, 0x009B111E
    mov     ecx, 0x00FFFFFF
    call    ui_set_viewport_state

    cmp     dword [rel g_split_mode], 0
    je      .flt_log
    cmp     dword [rsp + 48 + RO_FRAMES], 0
    jne     .flt_log
    mov     edi, VIEW_X
    mov     esi, VIEW_Y
    mov     edx, VIEW_W
    mov     ecx, VIEW_H
    mov     r8d, 0x0018070B
    call    fb_fill_rect

    mov     edi, VIEW_X + 140
    mov     esi, VIEW_Y + 190
    lea     rdx, [rel str_vp_fault_1]
    mov     ecx, 0x00FF5566
    mov     r8d, 0x0018070B
    mov     r9d, 42
    call    ui_draw_text

    mov     edi, VIEW_X + 48
    mov     esi, VIEW_Y + 222
    lea     rdx, [rsp + 48 + RO_SHORT_HUD]
    mov     ecx, 0x00FFFFFF
    mov     r8d, 0x0018070B
    mov     r9d, 68
    call    ui_draw_text

    mov     edi, VIEW_X + 100
    mov     esi, VIEW_Y + 258
    lea     rdx, [rel str_vp_fault_2]
    mov     ecx, 0x00FFD166
    mov     r8d, 0x0018070B
    mov     r9d, 52
    call    ui_draw_text

.flt_log:
    mov     edi, 0x00FF5566
    call    fb_console_set_fg
    lea     rdi, [rel str_fault_caught]
    lea     rsi, [rsp + 48 + RO_OBS]
    call    ai_printf

    mov     eax, [rsp + 1256]       ; attempt
    cmp     eax, [rsp + 1240]       ; >= eff_max_repairs?
    jl      .do_repair

    lea     rdi, [rel g_hud_line]
    mov     esi, HUD_LINE_SIZE
    lea     rdx, [rel str_rep_exhausted]
    lea     rcx, [rsp + 48 + RO_SHORT_HUD]
    mov     r8d, [rsp + 1240]
    mov     r9d, [rsp + 1240]
    call    zapp_snprintf

    mov     edi, 0x008A1118
    mov     esi, 0x00FFFFFF
    lea     rdx, [rel g_hud_line]
    call    fb_draw_hud_bar

    mov     rsi, [rsp + 1200]       ; test_tag
    test    rsi, rsi
    jz      .ret_false
    lea     rdi, [rel str_stage3_fail]
    mov     edx, [rsp + 1252]
    lea     rcx, [rsp + 48 + RO_OBS]
    call    ai_printf
    jmp     .ret_false

.do_repair:
    cmp     dword [rsp + 1232], 0   ; max_frames == 0
    jne     .skip_pause
    mov     edi, 900000
    call    pit_delay_us
.skip_pause:
    mov     eax, [rsp + 1256]
    inc     eax
    mov     [rsp + 1252], eax       ; repair_attempt = attempt + 1
    mov     byte [rsp + 1268], 1    ; had_repair = true

    mov     rdi, [rsp + 1184]       ; task_prompt
    lea     rsi, [rel g_uasm_buf]
    lea     rdx, [rsp + 48 + RO_OBS]
    lea     rcx, [rel g_prompt_buf]
    mov     r8d, PROMPT_BUF_SIZE
    movzx   r9d, byte [rel g_patch_mode]
    call    build_repair_prompt

    mov     edi, 0x009B111E
    mov     esi, 0x00FFFFFF
    lea     rdx, [rel g_hud_line]
    call    fb_draw_hud_bar

    mov     edi, 0x00FFD166
    call    fb_console_set_fg
    lea     rdi, [rel str_hw_intercept]
    call    ai_printf

    call    zapp_smp_active_cpus
    lea     rsi, [rel str_word_REPAIR]
    cmp     byte [rel g_patch_mode], 0
    je      .hdr_w_ok
    lea     rsi, [rel str_word_PATCH]
.hdr_w_ok:
    lea     rdi, [rel str_ai_rep_hdr]
    mov     edx, [rsp + 1252]
    mov     ecx, [rsp + 1240]
    mov     r8d, eax
    call    ai_printf

    mov     edi, 0x00A8FFCC
    call    fb_console_set_fg

    lea     rdx, [rel str_rlabel_repair]
    cmp     byte [rel g_patch_mode], 0
    je      .rl_ok
    lea     rdx, [rel str_rlabel_patch]
.rl_ok:
    lea     rdi, [rsp + 1088]       ; rlabel[48]
    mov     esi, 48
    mov     ecx, [rsp + 1252]
    mov     r8d, [rsp + 1240]
    call    zapp_snprintf

    ; StreamCtx sc at [rsp + 1136]
    lea     rdi, [rsp + 1136]
    xor     esi, esi
    mov     edx, SC_SIZE
    call    zapp_memset
    lea     rax, [rsp + 1088]
    mov     [rsp + 1136 + SC_MODE_LABEL], rax
    mov     dword [rsp + 1136 + SC_HUD_BG], 0x009B111E
    mov     dword [rsp + 1136 + SC_HUD_FG], 0x00FFFFFF
    call    timer_ns
    mov     [rsp + 1136 + SC_T_START_NS], rax

    mov     dword [rsp + 1260], 0   ; ptok
    mov     dword [rsp + 1264], 0   ; gtok
    call    ps2_flush_keys
    call    zapp_smp_wake

    lea     rax, [rsp + 1260]
    mov     [rsp + 0], rax          ; &ptok
    lea     rax, [rsp + 1264]
    mov     [rsp + 8], rax          ; &gtok
    lea     rax, [rel ai_stream_cb]
    mov     [rsp + 16], rax
    lea     rax, [rel ai_prefill_cb]
    mov     [rsp + 24], rax
    lea     rax, [rsp + 1136]
    mov     [rsp + 32], rax

    mov     r8d, 2600
    cmp     byte [rel g_patch_mode], 0
    je      .rmax_ok
    mov     r8d, 384
.rmax_ok:
    lea     rdi, [rel g_llm]
    lea     rsi, [rel g_prompt_buf]
    lea     rdx, [rel g_gen_raw_buf]
    mov     ecx, GEN_RAW_BUF_SIZE
    mov     r9d, 1
    call    zapp_llm_generate_raw
    mov     r12d, eax               ; olen

    call    zapp_smp_sleep
    call    timer_ns
    mov     r13, rax                ; t_end

    mov     eax, [rsp + 1260]
    add     [rsp + 1244], eax
    mov     eax, [rsp + 1264]
    add     [rsp + 1248], eax

    mov     rax, [rsp + 1136 + SC_T_FIRST_TOK_NS]
    mov     rcx, [rsp + 1136 + SC_T_START_NS]
    cmp     rax, rcx
    jbe     .rep_pf_done
    sub     rax, rcx
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    mov     [rsp + 1208], rax
.rep_pf_done:
    mov     rcx, [rsp + 1136 + SC_T_FIRST_TOK_NS]
    test    rcx, rcx
    jz      .rep_dec_chk
    cmp     r13, rcx
    jbe     .rep_dec_chk
    mov     rax, r13
    sub     rax, rcx
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    mov     [rsp + 1216], rax
.rep_dec_chk:
    cmp     qword [rsp + 1216], 0
    jne     .rep_tps
    mov     qword [rsp + 1216], 1
.rep_tps:
    movsxd  rax, dword [rsp + 1264]
    imul    rax, rax, 10000
    xor     edx, edx
    div     qword [rsp + 1216]
    mov     [rsp + 1224], rax

    xor     edx, edx
    mov     rcx, 10
    div     rcx                     ; rax=tps/10, rdx=tps%10
    mov     r10d, [rsp + 1260]      ; ptok
    mov     [rsp + 0], r10          ; 7th
    mov     r10, [rsp + 1208]       ; last_prefill_ms
    mov     [rsp + 8], r10          ; 8th
    mov     [rsp + 16], rax         ; 9th: tps/10
    mov     [rsp + 24], rdx         ; 10th: tps%10

    lea     rsi, [rel str_word_Repair]
    cmp     byte [rel g_patch_mode], 0
    je      .rdone_w_ok
    lea     rsi, [rel str_word_Patch]
.rdone_w_ok:
    lea     rdi, [rel str_rep_done]
    mov     edx, [rsp + 1252]
    mov     ecx, [rsp + 1240]
    mov     r8d, [rsp + 1264]       ; gtok
    mov     r9, [rsp + 1216]        ; last_decode_ms
    call    ai_printf

    cmp     r12d, -2
    jne     .rep_chk_err
    mov     edi, 0x00222A3A
    mov     esi, 0x00AADDFF
    lea     rdx, [rel str_rep_cancelled]
    call    fb_draw_hud_bar
    jmp     .ret_false
.rep_chk_err:
    test    r12d, r12d
    jg      .apply_fix
    mov     edi, 0x008A1118
    mov     esi, 0x00FFFFFF
    lea     rdx, [rel str_rep_failed]
    call    fb_draw_hud_bar
    jmp     .ret_false

.apply_fix:
    cmp     byte [rel g_patch_mode], 0
    jne     .do_patch_apply
    lea     rdi, [rel g_gen_raw_buf]
    call    text_starts_with_patch
    test    eax, eax
    jz      .do_full_extract

.do_patch_apply:
    lea     rdi, [rel g_uasm_buf]
    lea     rsi, [rel g_gen_raw_buf]
    lea     rdx, [rel g_patched_buf]
    mov     ecx, PATCHED_BUF_SIZE
    call    apply_uasm_patches
    test    eax, eax
    js      .patch_malformed

    mov     r12d, eax               ; plen
    lea     rdi, [rel g_uasm_buf]
    lea     rsi, [rel g_patched_buf]
    movsxd  rdx, r12d
    inc     rdx
    call    zapp_memcpy

    lea     rdi, [rel str_patch_applied]
    mov     esi, r12d
    call    ai_printf
    jmp     .next_attempt

.patch_malformed:
    mov     byte [rsp + 1269], 1    ; has_patch_err = true
    lea     rdi, [rsp + 544]        ; patch_err_obs
    mov     esi, 256
    lea     rdx, [rel str_patch_err_obs]
    call    zapp_snprintf
    lea     rdi, [rel str_patch_rejected]
    call    ai_printf
    jmp     .next_attempt

.do_full_extract:
    lea     rdi, [rel g_gen_raw_buf]
    lea     rsi, [rel g_uasm_buf]
    mov     edx, UASM_BUF_SIZE
    call    extract_uasm_clean

.next_attempt:
    inc     dword [rsp + 1256]
    jmp     .repair_loop

.ret_false:
    xor     eax, eax
.ret:
    lea     rsp, [rbp - 40]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; ----------------------------------------------------------------------------
; static const char *mandelbrot_preset_prompt(void)
; ----------------------------------------------------------------------------
mandelbrot_preset_prompt:
    cmp     byte [rel g_ai_ready], 0
    je      .v1
    mov     rax, [rel g_llm + ZLLM_HDR]
    test    dword [rax + ZMH_FLAGS], ZAPP_MODEL_PATCH
    jz      .v1
    lea     rax, [rel str_mandel_v2]
    ret
.v1:
    lea     rax, [rel str_mandel_v1]
    ret

; ----------------------------------------------------------------------------
; void zapp_ai_cmd_repairtest(void)
; ----------------------------------------------------------------------------
zapp_ai_cmd_repairtest:
    lea     rdi, [rel DEMO_PF_OCEAN_PROMPT]
    lea     rsi, [rel DEMO_PF_OCEAN_UASM]
    mov     edx, 60
    mov     ecx, 3
    lea     r8, [rel str_tag_repair]
    jmp     run_ai_pipeline

; ----------------------------------------------------------------------------
; void zapp_ai_cmd_gentest(const char *opt_prompt)
; rdi=opt_prompt
; ----------------------------------------------------------------------------
zapp_ai_cmd_gentest:
    test    rdi, rdi
    jz      .use_preset
    cmp     byte [rdi], 0
    jne     .launch
.use_preset:
    call    mandelbrot_preset_prompt
    mov     rdi, rax
.launch:
    xor     esi, esi
    mov     edx, 60
    mov     ecx, 3
    lea     r8, [rel str_tag_gen]
    jmp     run_ai_pipeline

; ----------------------------------------------------------------------------
; int zapp_ai_handle_line(const char *line)
; rdi=line -> eax (1 if handled, 0 otherwise)
; ----------------------------------------------------------------------------
zapp_ai_handle_line:
    push    rbx
    push    r12
    sub     rsp, 8                  ; 16-byte align
    mov     rbx, rdi

.skip_ws:
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .ws_inc
    cmp     al, 9
    jne     .chk_empty
.ws_inc:
    inc     rbx
    jmp     .skip_ws

.chk_empty:
    test    al, al
    jz      .handled

    ; "menu"
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_menu]
    call    zapp_strcmp
    test    eax, eax
    jnz     .chk_threads
    call    zapp_ai_print_menu
    jmp     .handled

.chk_threads:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_threads]
    mov     edx, 8
    call    zapp_strncmp
    test    eax, eax
    jnz     .chk_pm
    xor     ecx, ecx                ; n = 0
    lea     rax, [rbx + 8]
.thr_loop:
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 9
    ja      .thr_done
    imul    ecx, ecx, 10
    add     ecx, edx
    inc     rax
    jmp     .thr_loop
.thr_done:
    cmp     ecx, 1
    jl      .handled
    mov     edi, ecx
    call    zapp_smp_set_active_cpus
    xor     edi, edi
    call    ui_draw_controls_card
    call    zapp_smp_active_cpus
    lea     rdi, [rel str_smp_workers]
    mov     esi, eax
    mov     edx, [rel g_smp_cpus]
    call    ai_printf
    jmp     .handled

.chk_pm:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_patchmode]
    call    zapp_strcmp
    test    eax, eax
    jnz     .chk_pm_on
    lea     rsi, [rel str_pm_full_desc]
    cmp     byte [rel g_patch_mode], 0
    je      .pm_pr
    lea     rsi, [rel str_pm_patch_desc]
.pm_pr:
    lea     rdi, [rel str_pm_status]
    call    ai_printf
    jmp     .handled

.chk_pm_on:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_patchmode_on]
    call    zapp_strcmp
    test    eax, eax
    jnz     .chk_pm_off
    mov     byte [rel g_patch_mode], 1
    lea     rdi, [rel str_pm_set_on]
    call    ai_printf
    jmp     .handled

.chk_pm_off:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_patchmode_off]
    call    zapp_strcmp
    test    eax, eax
    jnz     .chk_patchtest
    mov     byte [rel g_patch_mode], 0
    lea     rdi, [rel str_pm_set_off]
    call    ai_printf
    jmp     .handled

.chk_patchtest:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_patchtest]
    call    zapp_strcmp
    test    eax, eax
    jnz     .chk_rt1
    movzx   r12d, byte [rel g_patch_mode]
    mov     byte [rel g_patch_mode], 1
    lea     rdi, [rel DEMO_PF_OCEAN_PROMPT]
    lea     rsi, [rel DEMO_PF_OCEAN_UASM]
    mov     edx, 60
    mov     ecx, 6
    lea     r8, [rel str_tag_patch]
    call    run_ai_pipeline
    mov     [rel g_patch_mode], r12b
    jmp     .handled

.chk_rt1:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_repairtest]
    call    zapp_strcmp
    test    eax, eax
    jnz     .chk_rt2
    call    zapp_ai_cmd_repairtest
    jmp     .handled

.chk_rt2:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_repairtest2]
    call    zapp_strcmp
    test    eax, eax
    jnz     .chk_rt3
    lea     rdi, [rel DEMO_PF_MANDEL_PROMPT]
    lea     rsi, [rel DEMO_PF_MANDEL_UASM]
    mov     edx, 60
    mov     ecx, 3
    lea     r8, [rel str_tag_repair]
    call    run_ai_pipeline
    jmp     .handled

.chk_rt3:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_repairtest3]
    call    zapp_strcmp
    test    eax, eax
    jnz     .chk_rt5
    lea     rdi, [rel DEMO_UD_MATRIX_PROMPT]
    lea     rsi, [rel DEMO_UD_MATRIX_UASM]
    mov     edx, 60
    mov     ecx, 3
    lea     r8, [rel str_tag_repair]
    call    run_ai_pipeline
    jmp     .handled

.chk_rt5:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_repairtest5]
    call    zapp_strcmp
    test    eax, eax
    jnz     .chk_gt
    lea     rdi, [rel DEMO_PF_CANARY_PROMPT]
    lea     rsi, [rel demo160_canary_broken_src]
    mov     edx, 60
    mov     ecx, 3
    lea     r8, [rel str_tag_repair]
    call    run_ai_pipeline
    jmp     .handled

.chk_gt:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_gentest]
    call    zapp_strcmp
    test    eax, eax
    jnz     .chk_gt_arg
    xor     edi, edi
    call    zapp_ai_cmd_gentest
    jmp     .handled

.chk_gt_arg:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_gentest_sp]
    mov     edx, 8
    call    zapp_strncmp
    test    eax, eax
    jnz     .chk_p1
    lea     rdi, [rbx + 8]
    call    zapp_ai_cmd_gentest
    jmp     .handled

.chk_p1:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_1]
    call    zapp_strcmp
    test    eax, eax
    jz      .run_p1
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_demo_pf]
    call    zapp_strcmp
    test    eax, eax
    jnz     .chk_p2
.run_p1:
    lea     rdi, [rel DEMO_PF_OCEAN_PROMPT]
    lea     rsi, [rel DEMO_PF_OCEAN_UASM]
    xor     edx, edx
    mov     ecx, 3
    xor     r8d, r8d
    call    run_ai_pipeline
    jmp     .handled

.chk_p2:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_2]
    call    zapp_strcmp
    test    eax, eax
    jz      .run_p2
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_demo_mandel]
    call    zapp_strcmp
    test    eax, eax
    jnz     .chk_p3
.run_p2:
    lea     rdi, [rel DEMO_PF_MANDEL_PROMPT]
    lea     rsi, [rel DEMO_PF_MANDEL_UASM]
    xor     edx, edx
    mov     ecx, 3
    xor     r8d, r8d
    call    run_ai_pipeline
    jmp     .handled

.chk_p3:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_3]
    call    zapp_strcmp
    test    eax, eax
    jz      .run_p3
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_demo_ud]
    call    zapp_strcmp
    test    eax, eax
    jnz     .chk_p4
.run_p3:
    lea     rdi, [rel DEMO_UD_MATRIX_PROMPT]
    lea     rsi, [rel DEMO_UD_MATRIX_UASM]
    xor     edx, edx
    mov     ecx, 3
    xor     r8d, r8d
    call    run_ai_pipeline
    jmp     .handled

.chk_p4:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_4]
    call    zapp_strcmp
    test    eax, eax
    jnz     .chk_p5
    call    mandelbrot_preset_prompt
    mov     rdi, rax
    xor     esi, esi
    xor     edx, edx
    mov     ecx, 3
    xor     r8d, r8d
    call    run_ai_pipeline
    jmp     .handled

.chk_p5:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_5]
    call    zapp_strcmp
    test    eax, eax
    jnz     .chk_p6
    lea     rdi, [rel DEMO_PF_CANARY_PROMPT]
    lea     rsi, [rel demo160_canary_broken_src]
    xor     edx, edx
    mov     ecx, 3
    xor     r8d, r8d
    call    run_ai_pipeline
    jmp     .handled

.chk_p6:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_6]
    call    zapp_strcmp
    test    eax, eax
    jnz     .chk_p7
    lea     rdi, [rel str_snow_prompt]
    xor     esi, esi
    xor     edx, edx
    mov     ecx, 3
    xor     r8d, r8d
    call    run_ai_pipeline
    jmp     .handled

.chk_p7:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_7]
    call    zapp_strcmp
    test    eax, eax
    jnz     .chk_ai_prefix
    lea     rdi, [rel str_badge_arkanoid]
    mov     esi, 0x0038EF7D
    mov     edx, 0x00123828
    mov     ecx, 0x0055FFAA
    call    ui_set_viewport_state

    lea     rdi, [rel demo160_arkanoid_src]
    mov     rsi, demo160_arkanoid_len
    xor     edx, edx
    lea     rcx, [rel str_name_arkanoid160]
    call    run160_program

    lea     rdi, [rel str_badge_exited]
    mov     esi, 0x002A486B
    mov     edx, 0x001B2B44
    mov     ecx, 0x00AADDFF
    call    ui_set_viewport_state
    jmp     .handled

.chk_ai_prefix:
    mov     rdi, rbx
    lea     rsi, [rel str_cmd_ai_sp]
    mov     edx, 3
    call    zapp_strncmp
    test    eax, eax
    jnz     .chk_free_text
    lea     rdi, [rbx + 3]
    xor     esi, esi
    xor     edx, edx
    mov     ecx, 3
    xor     r8d, r8d
    call    run_ai_pipeline
    jmp     .handled

.chk_free_text:
    cmp     byte [rel g_ai_ready], 0
    je      .not_handled
    mov     rdi, rbx
    xor     esi, esi
    xor     edx, edx
    mov     ecx, 3
    xor     r8d, r8d
    call    run_ai_pipeline

.handled:
    mov     eax, 1
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

.not_handled:
    xor     eax, eax
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
