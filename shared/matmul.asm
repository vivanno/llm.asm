; ============================================================================
; matmul.asm — High-throughput AVX2 + FMA + F16C Q8_0 matmul kernels (zero libc)
;
; Weight layout (per-row split Q8_0, block size = 32, int8 in [-127, 127]):
;   v2 (FP16 scales, HDR_FLAG_FP16_SCALES):
;     row_stride = K + (K / 32) * 2 = K + (K >> 4) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 IEEE-754 fp16 block scales
;   v1 (FP32 scales, legacy):
;     row_stride = K + (K / 32) * 4 = K + (K >> 3) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 fp32 block scales
;
; Compile-time modes:
;   FAST_Q8=1 (default): Q8_0 x Q8_0 INT8xINT8 AVX2 (vpabsb + vpsignb +
;                        vpmaddubsw + vpmaddwd + vcvtdq2ps + vfmadd231ps),
;                        1-row sequential 4-block (128B) unrolled with
;                        next-row software prefetch for max DRAM streaming BW.
;                        Auto-detects v1 (fp32) and v2 (fp16) scales.
;   FAST_Q8=0 (legacy) : Q8_0 x FP32 AVX2+FMA exact FP32-activation matmul,
;                        auto-detects v1 (fp32) and v2 (fp16) scales.
;   AVX1=1             : FAST_Q8=1 kernel on AVX + VEX-128 SSSE3/SSE4.1 only
;                        (Sandy/Ivy Bridge): two 16-byte halves per Q8_0
;                        block, separate mul+add, software fp16 scales.
;
; Functions:
;   matmul_set_fp16   : (uint64 is_fp16)
;   quantize_x_q8_0   : (const float *x, uint64 K)  [FAST_Q8=1]
;   dequant_row_q8_0  : (const void *row_ptr, float *out, uint64 K)
;   matmul_q8_0_range : (const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
;   dot_f32_avx2      : (const float *a, const float *b, uint64 n) -> xmm0
;   saxpy_f32_avx2    : (float *dst, const float *src, uint64 n, float alpha)
; ============================================================================

bits 64
default rel

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%include "isa.inc"


%ifndef Q8_PREFETCH
%define Q8_PREFETCH prefetcht0
%endif

%define Q8_MAX_K 16384

section .text

global matmul_set_fp16
global g_fp16_scales
%if FAST_Q8
global quantize_x_q8_0
global quantize_x_q8_0_to
global q8_xq
global q8_xs
global q8_xu8
global quantize_x_q7_u8
%endif
global dequant_row_q8_0
global matmul_q8_0_range
global dot_f32_avx2
global saxpy_f32_avx2

; ----------------------------------------------------------------------------
; void matmul_set_fp16(uint64 is_fp16)
; rdi = 0 for v1 FP32 scales, non-zero for v2 FP16 scales
; ----------------------------------------------------------------------------
matmul_set_fp16:
    xor     eax, eax
    test    rdi, rdi
    setnz   al
    mov     [rel g_fp16_scales], eax
    ret

; ----------------------------------------------------------------------------
; void dequant_row_q8_0(const void *row_ptr, float *out, uint64 K)
; rdi = row_ptr, rsi = out, rdx = K (multiple of 32)
; Auto-detects v1 FP32 vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
dequant_row_q8_0:
    lea     r8, [rdi + rdx]             ; scales_ptr = row_ptr + K
    mov     rcx, rdx
    shr     rcx, 5                      ; nb = K / 32
    mov     r11d, [rel g_fp16_scales]
    xor     eax, eax                    ; b = 0
.lp:
    cmp     rax, rcx
    jae     .done
    test    r11d, r11d
    jnz     .sc_f16
    vbroadcastss ymm4, [r8 + rax*4]     ; v1 fp32 scale[b]
    jmp     .sc_ok
.sc_f16:
    movzx   r10d, word [r8 + rax*2]     ; v2 fp16 scale[b]
    vmovd   xmm4, r10d
    CVTPH2PS4 xmm4, xmm5
    VBROADCASTSS_R ymm4, xmm4
.sc_ok:
    mov     r9, rax
    shl     r9, 5                       ; b * 32 (q offset)
    mov     r10, rax
    shl     r10, 7                      ; b * 128 (out offset)

%if AVX1
%assign i 0
%rep 4
    vpmovsxbd xmm %+ i, dword [rdi + r9 + i*8]
    vpmovsxbd xmm5, dword [rdi + r9 + i*8 + 4]
    vinsertf128 ymm %+ i, ymm %+ i, xmm5, 1
%assign i i+1
%endrep
%else
    vpmovsxbd ymm0, qword [rdi + r9]
    vpmovsxbd ymm1, qword [rdi + r9 + 8]
    vpmovsxbd ymm2, qword [rdi + r9 + 16]
    vpmovsxbd ymm3, qword [rdi + r9 + 24]
%endif
    vcvtdq2ps ymm0, ymm0
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vmulps  ymm0, ymm0, ymm4
    vmulps  ymm1, ymm1, ymm4
    vmulps  ymm2, ymm2, ymm4
    vmulps  ymm3, ymm3, ymm4
    vmovups [rsi + r10], ymm0
    vmovups [rsi + r10 + 32], ymm1
    vmovups [rsi + r10 + 64], ymm2
    vmovups [rsi + r10 + 96], ymm3

    inc     rax
    jmp     .lp
.done:
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void quantize_x_q8_0(const float *x, uint64 K)
; rdi = x (f32), rsi = K (multiple of 32, <= Q8_MAX_K)
; Quantizes x into Q8_0 blocks of 32 ONCE before matmul dispatch:
;   q8_xq[0..K-1]  : int8 in [-127, 127] (32-byte aligned, fits in L1D!)
;   q8_xs[0..K/32] : float32 scale = max_abs / 127.0f
; ----------------------------------------------------------------------------
quantize_x_q8_0:
    lea     rdx, [rel q8_xq]
    lea     rcx, [rel q8_xs]

; void quantize_x_q8_0_to(const float *x, uint64 K, int8_t *xq, float *xs)
; Same result as quantize_x_q8_0, but writes to caller-provided buffers.
quantize_x_q8_0_to:
    mov     r9, rdx                    ; xq destination
    mov     r10, rcx                   ; xs destination
    mov     rcx, rsi
    shr     rcx, 5                      ; nb = K / 32

%if AVX1
    vbroadcastss ymm12, [rel q8_abs_mask]
%else
    vpbroadcastd ymm12, [rel q8_abs_mask]
%endif
    vmovss  xmm13, [rel q8_inv_127]
    vmovss  xmm14, [rel q8_f127]
    vxorps  xmm15, xmm15, xmm15
%if AVX1
    vmovdqa xmm10, [rel q8_min_i8x16]
%else
    vmovdqa ymm11, [rel q8_pack_perm]
    vpbroadcastb ymm10, [rel q8_min_i8]
%endif

    xor     eax, eax                    ; b = 0
    xor     r8d, r8d                    ; x byte offset (b * 128)
    xor     edx, edx                    ; xq byte offset (b * 32)
.qlp:
    cmp     rax, rcx
    jae     .qdone

    vmovups ymm0, [rdi + r8]
    vmovups ymm1, [rdi + r8 + 32]
    vmovups ymm2, [rdi + r8 + 64]
    vmovups ymm3, [rdi + r8 + 96]

    vandps  ymm4, ymm0, ymm12
    vandps  ymm5, ymm1, ymm12
    vandps  ymm6, ymm2, ymm12
    vandps  ymm7, ymm3, ymm12
    vmaxps  ymm4, ymm4, ymm5
    vmaxps  ymm6, ymm6, ymm7
    vmaxps  ymm4, ymm4, ymm6

    vextractf128 xmm5, ymm4, 1
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x0E
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x01
    vmaxss  xmm4, xmm4, xmm5            ; xmm4 = max_abs

    vmulss  xmm5, xmm4, xmm13           ; scale_x = max_abs / 127.0f
    vmovss  [r10 + rax*4], xmm5

    vxorps  xmm6, xmm6, xmm6            ; inv_scale = 0.0f if max_abs == 0
    vucomiss xmm4, xmm15
    jbe     .qinv_ok
    vdivss  xmm6, xmm14, xmm4           ; inv_scale = 127.0f / max_abs
.qinv_ok:
    VBROADCASTSS_R ymm6, xmm6

    vmulps  ymm0, ymm0, ymm6
    vmulps  ymm1, ymm1, ymm6
    vmulps  ymm2, ymm2, ymm6
    vmulps  ymm3, ymm3, ymm6

    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3

%if AVX1
    ; 128-bit packs keep linear order, no cross-lane permute needed
    vextractf128 xmm4, ymm0, 1
    vextractf128 xmm5, ymm1, 1
    vextractf128 xmm6, ymm2, 1
    vextractf128 xmm7, ymm3, 1
    vpackssdw xmm0, xmm0, xmm4          ; [0..7]
    vpackssdw xmm1, xmm1, xmm5          ; [8..15]
    vpackssdw xmm2, xmm2, xmm6          ; [16..23]
    vpackssdw xmm3, xmm3, xmm7          ; [24..31]
    vpacksswb xmm0, xmm0, xmm1          ; [0..15]
    vpacksswb xmm2, xmm2, xmm3          ; [16..31]
    vpmaxsb xmm0, xmm0, xmm10           ; clamp >= -127
    vpmaxsb xmm2, xmm2, xmm10
    vmovdqa [r9 + rdx], xmm0
    vmovdqa [r9 + rdx + 16], xmm2
%else
    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm3
    vpacksswb ymm0, ymm0, ymm2
    vpermd  ymm0, ymm11, ymm0           ; restore exact linear [0..31] byte order
    vpmaxsb ymm0, ymm0, ymm10           ; clamp >= -127 (prevents -128 overflow)

    vmovdqa [r9 + rdx], ymm0            ; q8_xq[b*32 .. b*32+31]
%endif

    add     r8, 128
    add     rdx, 32
    inc     rax
    jmp     .qlp
.qdone:
    ret


%if FAST_Q8 && !AVX1
; ----------------------------------------------------------------------------
; void quantize_x_q7_u8(const float *x, uint64 K)
; Writes signed 7-bit values to q8_xq, their +64 unsigned form to q8_xu8,
; and FP32 scales max_abs/63 to q8_xs.
; ----------------------------------------------------------------------------
quantize_x_q7_u8:
    mov     rcx, rsi
    shr     rcx, 5
    lea     r9, [rel q8_xq]
    lea     r10, [rel q8_xs]
    lea     r11, [rel q8_xu8]

    vpbroadcastd ymm12, [rel q8_abs_mask]
    vmovss  xmm13, [rel q8_inv_63]
    vmovss  xmm14, [rel q8_f63]
    vxorps  xmm15, xmm15, xmm15
    vmovdqa ymm10, [rel q8_pack_perm]
    vpbroadcastb ymm11, [rel q8_min_i7]
    vpbroadcastb ymm9, [rel q8_i8_64]
    vpbroadcastb ymm8, [rel q8_i8_63]

    xor     eax, eax
    xor     r8d, r8d
    xor     edx, edx
.q7lp:
    cmp     rax, rcx
    jae     .q7done

    vmovups ymm0, [rdi + r8]
    vmovups ymm1, [rdi + r8 + 32]
    vmovups ymm2, [rdi + r8 + 64]
    vmovups ymm3, [rdi + r8 + 96]

    vandps  ymm4, ymm0, ymm12
    vandps  ymm5, ymm1, ymm12
    vandps  ymm6, ymm2, ymm12
    vandps  ymm7, ymm3, ymm12
    vmaxps  ymm4, ymm4, ymm5
    vmaxps  ymm6, ymm6, ymm7
    vmaxps  ymm4, ymm4, ymm6

    vextractf128 xmm5, ymm4, 1
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x0E
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x01
    vmaxss  xmm4, xmm4, xmm5

    vmulss  xmm5, xmm4, xmm13
    vmovss  [r10 + rax*4], xmm5

    vxorps  xmm6, xmm6, xmm6
    vucomiss xmm4, xmm15
    jbe     .q7inv_ok
    vdivss  xmm6, xmm14, xmm4
.q7inv_ok:
    vbroadcastss ymm6, xmm6

    vmulps  ymm0, ymm0, ymm6
    vmulps  ymm1, ymm1, ymm6
    vmulps  ymm2, ymm2, ymm6
    vmulps  ymm3, ymm3, ymm6

    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3

    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm3
    vpacksswb ymm0, ymm0, ymm2
    vpermd  ymm0, ymm10, ymm0
    vpmaxsb ymm0, ymm0, ymm11
    vpminsb ymm0, ymm0, ymm8
    vmovdqa [r9 + rdx], ymm0
    vpaddb  ymm1, ymm0, ymm9
    vmovdqa [r11 + rdx], ymm1

    add     r8, 128
    add     rdx, 32
    inc     rax
    jmp     .q7lp
.q7done:
    ret
%endif

;   AVX1 variant: one Q8_0 block (32 B) as two 16-byte halves.
;   %1 = byte offset of the block, %2 = vpermilps imm selecting its scale
;   from xmm12, %3 = xmm accumulator, %4..%7 = xmm scratch.
;   Both halves are summed in int32 (exact) before the single fp32 scale.
%macro INT8_BLK_AVX1 7
    vmovdqa    %4, [r11 + rbx + %1]          ; x int8 [0..15]
    vmovdqa    %5, [r11 + rbx + %1 + 16]     ; x int8 [16..31]
    vmovdqu    %6, [rax + rbx + %1]          ; w int8 [0..15]
    vmovdqu    %7, [rax + rbx + %1 + 16]     ; w int8 [16..31]
    vpsignb    %6, %6, %4                    ; w * sign(x)
    vpsignb    %7, %7, %5
    vpabsb     %4, %4                        ; |x|
    vpabsb     %5, %5
    vpmaddubsw %6, %4, %6
    vpmaddubsw %7, %5, %7
    vpmaddwd   %6, %6, xmm15
    vpmaddwd   %7, %7, xmm15
    vpaddd     %6, %6, %7
    vcvtdq2ps  %6, %6
    vpermilps  %4, xmm12, %2
    vmulps     %6, %6, %4
    vaddps     %3, %3, %6
%endmacro

%macro INT8_1ROW_4BLK_AVX1 0
    Q8_PREFETCH [r8 + rbx]
    Q8_PREFETCH [r8 + rbx + 64]
    INT8_BLK_AVX1 0,  0x00, xmm0, xmm4, xmm5, xmm6, xmm7
    INT8_BLK_AVX1 32, 0x55, xmm1, xmm8, xmm9, xmm10, xmm11
    INT8_BLK_AVX1 64, 0xAA, xmm2, xmm4, xmm5, xmm6, xmm7
    INT8_BLK_AVX1 96, 0xFF, xmm3, xmm8, xmm9, xmm10, xmm11
%endmacro

; Macro: 1-row x 4-block (128 bytes = 2 cache lines) INT8xINT8 AVX2 body.
; Preconditions:
;   rax = w (current row), r8 = s_cur = w + K (scales of current row)
;   r11 = q8_xq, rbx = byte offset into weights (multiple of 128)
;   ymm0..ymm3 = 4 independent f32 accumulators (hides FMA latency!)
;   ymm12 = [s0*xs0, s1*xs1, s2*xs2, s3*xs3] duplicated in both 128b lanes
;   ymm15 = 16x int16(1)
; Prefetching [r8 + rbx] (= [w + K + rbx]) streams monotonically across both
; the current row's scales and the entire next row without jumping pages or
; resetting the CPU's L1/L2 hardware stream prefetcher.
%macro INT8_1ROW_4BLK 0
    Q8_PREFETCH [r8 + rbx]
    Q8_PREFETCH [r8 + rbx + 64]

    ; Blocks 0 & 1 (+0, +32)
    vmovdqa    ymm4,  [r11 + rbx]
    vmovdqa    ymm10, [r11 + rbx + 32]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovdqu    ymm6,  [rax + rbx]
    vmovdqu    ymm7,  [rax + rbx + 32]
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm8,  ymm12, 0x00
    vpermilps  ymm9,  ymm12, 0x55
    vfmadd231ps ymm0, ymm6, ymm8
    vfmadd231ps ymm1, ymm7, ymm9

    ; Blocks 2 & 3 (+64, +96)
    vmovdqa    ymm4,  [r11 + rbx + 64]
    vmovdqa    ymm10, [r11 + rbx + 96]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovdqu    ymm6,  [rax + rbx + 64]
    vmovdqu    ymm7,  [rax + rbx + 96]
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm8,  ymm12, 0xAA
    vpermilps  ymm9,  ymm12, 0xFF
    vfmadd231ps ymm2, ymm6, ymm8
    vfmadd231ps ymm3, ymm7, ymm9
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=1: 1-row sequential 4-block (128B) unrolled AVX2 + FMA + F16C
; INT8xINT8 kernel with monotonic next-row software prefetch.
;   - Linear row-by-row memory traversal maximizes DRAM/L2 streaming BW
;   - 4 independent FP32 accumulators saturate Zen2/Haswell FMA & int pipes
;   - Zero stack accesses inside row/block loops
;   - 100% bit-for-bit identical per row for ANY partitioning (1T..64T)
; ----------------------------------------------------------------------------
matmul_q8_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rsi, r9
    sub     rsi, r8                     ; rsi = rows_left = r1 - r0
    jle     .exit

    lea     rdx, [rdx + r8 * 4]         ; rdx = out_ptr = out + r0 * 4
%if AVX1
    vmovdqa xmm15, [rel q8_one16x8]     ; 8x int16(1)
%else
    vpbroadcastw ymm15, [rel q8_one16]  ; 16x int16(1)
%endif
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    mov     r15, rcx                    ; r15 = K
    mov     r13, rcx
    and     r13, -128                   ; r13 = K_128 = K & ~127

    cmp     dword [rel g_fp16_scales], 0
    jne     .fast_fp16

    ; ========================================================================
    ; FAST_Q8=1, v1 FP32 scales: row_stride = K + (K >> 3)
    ; ========================================================================
    mov     r14, rcx
    shr     r14, 3
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride

align 16
.row_f32:
    lea     r12, [rax + r14]            ; r12 = w_next
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp32)

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 16, ... (fp32 scale & xs offset)
    test    r13, r13
    jz      .tail_f32

align 16
.blk4_f32:
    vmovups    xmm12, [r8 + r9]         ; 4x fp32 scale_w
    vmulps     xmm12, xmm12, [rbp + r9] ; * 4x fp32 scale_x
%if AVX1
    INT8_1ROW_4BLK_AVX1
%else
    vinsertf128 ymm12, ymm12, xmm12, 1

    INT8_1ROW_4BLK
%endif

    add     rbx, 128
    add     r9, 16
    cmp     rbx, r13
    jb      .blk4_f32

.tail_f32:
    cmp     rbx, r15
    jae     .red_f32
%if AVX1
    vmovss     xmm12, [r8 + r9]
    vmulss     xmm12, xmm12, [rbp + r9]
    INT8_BLK_AVX1 0, 0x00, xmm0, xmm4, xmm5, xmm6, xmm7
%else
    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vmovss     xmm8, [r8 + r9]
    vmulss     xmm8, xmm8, [rbp + r9]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8
%endif
    add     rbx, 32
    add     r9, 4
    jmp     .tail_f32

.red_f32:
%if AVX1
    vaddps  xmm0, xmm0, xmm1
    vaddps  xmm2, xmm2, xmm3
    vaddps  xmm0, xmm0, xmm2
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
%else
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
%endif
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f32
    jmp     .exit

    ; ========================================================================
    ; FAST_Q8=1, v2 FP16 scales: row_stride = K + (K >> 4)
    ; ========================================================================
.fast_fp16:
    mov     r14, rcx
    shr     r14, 4
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride

align 16
.row_f16:
    lea     r12, [rax + r14]            ; r12 = w_next
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp16)

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 8, ... (fp16 scale offset; xs = r9*2)
    test    r13, r13
    jz      .tail_f16

align 16
.blk4_f16:
    vmovq      xmm12, qword [r8 + r9]   ; 4x fp16 scale_w
    CVTPH2PS4  xmm12, xmm13             ; -> 4x fp32
    vmulps     xmm12, xmm12, [rbp + r9*2] ; * 4x fp32 scale_x
%if AVX1
    INT8_1ROW_4BLK_AVX1
%else
    vinsertf128 ymm12, ymm12, xmm12, 1

    INT8_1ROW_4BLK
%endif

    add     rbx, 128
    add     r9, 8
    cmp     rbx, r13
    jb      .blk4_f16

.tail_f16:
    cmp     rbx, r15
    jae     .red_f16
%if AVX1
    movzx      ecx, word [r8 + r9]
    vmovd      xmm12, ecx
    CVTPH2PS4  xmm12, xmm13
    vmulss     xmm12, xmm12, [rbp + r9*2]
    INT8_BLK_AVX1 0, 0x00, xmm0, xmm4, xmm5, xmm6, xmm7
%else
    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    movzx      ecx, word [r8 + r9]
    vmovd      xmm8, ecx
    vcvtph2ps  xmm8, xmm8
    vmulss     xmm8, xmm8, [rbp + r9*2]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8
%endif
    add     rbx, 32
    add     r9, 2
    jmp     .tail_f16

.red_f16:
%if AVX1
    vaddps  xmm0, xmm0, xmm1
    vaddps  xmm2, xmm2, xmm3
    vaddps  xmm0, xmm0, xmm2
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
%else
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
%endif
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f16

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%else
; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=0 (legacy): 4-row unrolled AVX2 + FMA Q8_0 x FP32 matmul
; (AVX1=1: the same structure through the isa.inc macros).
; Full FP32 activations (zero activation quantization noise).
; Auto-detects v1 FP32 scales vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
matmul_q8_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48
    ; [rsp + 0]  = out_ptr
    ; [rsp + 8]  = rows_left (r1 - r0)
    ; [rsp + 16] = row_stride
    ; [rsp + 24] = stride4
    ; [rsp + 32] = base_w_cur
    ; [rsp + 40] = is_fp16 (0 or 1)

    mov     rax, r9
    sub     rax, r8                     ; rows_left = r1 - r0
    jle     .exit
    mov     [rsp + 8], rax

    mov     ebp, [rel g_fp16_scales]
    mov     [rsp + 40], rbp

    ; row_stride = K + (K >> (is_fp16 ? 4 : 3))
    mov     rbx, rcx
    test    ebp, ebp
    jnz     .stride_f16
    shr     rbx, 3
    jmp     .stride_done
.stride_f16:
    shr     rbx, 4
.stride_done:
    add     rbx, rcx
    mov     [rsp + 16], rbx
    lea     rax, [rbx * 4]
    mov     [rsp + 24], rax

    lea     rdx, [rdx + r8 * 4]
    mov     [rsp + 0], rdx

    mov     rax, r8
    imul    rax, rbx
    add     rdi, rax
    mov     [rsp + 32], rdi

    mov     r11, rsi                    ; x_ptr (float*)
    mov     r15, rcx                    ; K

.row4_lp:
    cmp     qword [rsp + 8], 4
    jb      .row1_check

    mov     rax, [rsp + 32]             ; w0
    mov     rbx, [rsp + 16]             ; row_stride
    lea     rcx, [rax + rbx]            ; w1
    lea     rdx, [rcx + rbx]            ; w2
    lea     rsi, [rdx + rbx]            ; w3

    lea     rdi, [rax + r15]            ; s0
    lea     r8,  [rcx + r15]            ; s1
    lea     r9,  [rdx + r15]            ; s2
    lea     r10, [rsi + r15]            ; s3

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3

    xor     r12d, r12d                  ; b_x = 0, 128, ...
    xor     r13d, r13d                  ; b_q = 0, 32,  ...
    xor     r14d, r14d                  ; b_idx = 0, 1, 2, ... (block index)
    mov     ebp, [rsp + 40]             ; is_fp16

.blk4_lp:
    vmovups ymm4, [r11 + r12]
    vmovups ymm5, [r11 + r12 + 32]
    vmovups ymm6, [r11 + r12 + 64]
    vmovups ymm7, [r11 + r12 + 96]

    ; --- Interleaved Rows 0 & 1 ---
    PMOVSXBD8 ymm8, xmm8, rax + r13, xmm9
    PMOVSXBD8 ymm12, xmm12, rcx + r13, xmm13
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    PMOVSXBD8 ymm9, xmm9, rax + r13 + 8, xmm10
    PMOVSXBD8 ymm13, xmm13, rcx + r13 + 8, xmm14
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    VFMADD231PS ymm8, ymm9, ymm5, ymm9
    VFMADD231PS ymm12, ymm13, ymm5, ymm13

    PMOVSXBD8 ymm10, xmm10, rax + r13 + 16, xmm11
    PMOVSXBD8 ymm14, xmm14, rcx + r13 + 16, xmm15
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    VFMADD231PS ymm8, ymm10, ymm6, ymm10
    VFMADD231PS ymm12, ymm14, ymm6, ymm14

    PMOVSXBD8 ymm11, xmm11, rax + r13 + 24, xmm9
    PMOVSXBD8 ymm15, xmm15, rcx + r13 + 24, xmm13
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    VFMADD231PS ymm8, ymm11, ymm7, ymm11
    VFMADD231PS ymm12, ymm15, ymm7, ymm15

    test    ebp, ebp
    jnz     .s01_f16
    vbroadcastss ymm9,  dword [rdi + r14*4]
    vbroadcastss ymm13, dword [r8 + r14*4]
    jmp     .s01_ok
.s01_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm9, ebx
    CVTPH2PS4 xmm9, xmm10
    VBROADCASTSS_R ymm9, xmm9
    movzx   ebx, word [r8 + r14*2]
    vmovd   xmm13, ebx
    CVTPH2PS4 xmm13, xmm14
    VBROADCASTSS_R ymm13, xmm13
.s01_ok:
    VFMADD231PS ymm0, ymm8, ymm9, ymm8
    VFMADD231PS ymm1, ymm12, ymm13, ymm12

    ; --- Interleaved Rows 2 & 3 ---
    PMOVSXBD8 ymm8, xmm8, rdx + r13, xmm9
    PMOVSXBD8 ymm12, xmm12, rsi + r13, xmm13
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    PMOVSXBD8 ymm9, xmm9, rdx + r13 + 8, xmm10
    PMOVSXBD8 ymm13, xmm13, rsi + r13 + 8, xmm14
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    VFMADD231PS ymm8, ymm9, ymm5, ymm9
    VFMADD231PS ymm12, ymm13, ymm5, ymm13

    PMOVSXBD8 ymm10, xmm10, rdx + r13 + 16, xmm11
    PMOVSXBD8 ymm14, xmm14, rsi + r13 + 16, xmm15
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    VFMADD231PS ymm8, ymm10, ymm6, ymm10
    VFMADD231PS ymm12, ymm14, ymm6, ymm14

    PMOVSXBD8 ymm11, xmm11, rdx + r13 + 24, xmm9
    PMOVSXBD8 ymm15, xmm15, rsi + r13 + 24, xmm13
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    VFMADD231PS ymm8, ymm11, ymm7, ymm11
    VFMADD231PS ymm12, ymm15, ymm7, ymm15

    test    ebp, ebp
    jnz     .s23_f16
    vbroadcastss ymm9,  dword [r9 + r14*4]
    vbroadcastss ymm13, dword [r10 + r14*4]
    jmp     .s23_ok
.s23_f16:
    movzx   ebx, word [r9 + r14*2]
    vmovd   xmm9, ebx
    CVTPH2PS4 xmm9, xmm10
    VBROADCASTSS_R ymm9, xmm9
    movzx   ebx, word [r10 + r14*2]
    vmovd   xmm13, ebx
    CVTPH2PS4 xmm13, xmm14
    VBROADCASTSS_R ymm13, xmm13
.s23_ok:
    VFMADD231PS ymm2, ymm8, ymm9, ymm8
    VFMADD231PS ymm3, ymm12, ymm13, ymm12

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk4_lp

    vhaddps ymm0, ymm0, ymm1
    vhaddps ymm2, ymm2, ymm3
    vhaddps ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1

    mov     rax, [rsp + 0]
    vmovups [rax], xmm0
    add     rax, 16
    mov     [rsp + 0], rax

    mov     rax, [rsp + 24]
    add     [rsp + 32], rax
    sub     qword [rsp + 8], 4
    jmp     .row4_lp

.row1_check:
    cmp     qword [rsp + 8], 0
    je      .exit
.row1_lp:
    mov     rax, [rsp + 32]
    lea     rdi, [rax + r15]
    vxorps  ymm0, ymm0, ymm0
    xor     r12d, r12d
    xor     r13d, r13d
    xor     r14d, r14d
    mov     ebp, [rsp + 40]
.blk1_lp:
    PMOVSXBD8 ymm8, xmm8, rax + r13, xmm12
    PMOVSXBD8 ymm9, xmm9, rax + r13 + 8, xmm12
    PMOVSXBD8 ymm10, xmm10, rax + r13 + 16, xmm12
    PMOVSXBD8 ymm11, xmm11, rax + r13 + 24, xmm12
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm11, ymm11
    vmulps    ymm8,  ymm8,  [r11 + r12]
    VFMADD231PS ymm8, ymm9, [r11 + r12 + 32], ymm9
    VFMADD231PS ymm8, ymm10, [r11 + r12 + 64], ymm10
    VFMADD231PS ymm8, ymm11, [r11 + r12 + 96], ymm11
    test    ebp, ebp
    jnz     .s1_f16
    vbroadcastss ymm12, dword [rdi + r14*4]
    jmp     .s1_ok
.s1_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm12, ebx
    CVTPH2PS4 xmm12, xmm13
    VBROADCASTSS_R ymm12, xmm12
.s1_ok:
    VFMADD231PS ymm0, ymm8, ymm12, ymm8

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk1_lp

    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    mov     rax, [rsp + 0]
    vmovss  [rax], xmm0
    add     rax, 4
    mov     [rsp + 0], rax
    mov     rax, [rsp + 16]
    add     [rsp + 32], rax
    dec     qword [rsp + 8]
    jnz     .row1_lp

.exit:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; float dot_f32_avx2(const float *a, const float *b, uint64 n) -> xmm0
; rdi = a, rsi = b, rdx = n (multiple of 32, e.g. head_dim = 128)
; ----------------------------------------------------------------------------
dot_f32_avx2:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .red
    vmovups ymm4, [rdi + rax]
    vmovups ymm5, [rdi + rax + 32]
    vmovups ymm6, [rdi + rax + 64]
    vmovups ymm7, [rdi + rax + 96]
    VFMADD231PS ymm0, ymm4, [rsi + rax], ymm4
    VFMADD231PS ymm1, ymm5, [rsi + rax + 32], ymm5
    VFMADD231PS ymm2, ymm6, [rsi + rax + 64], ymm6
    VFMADD231PS ymm3, ymm7, [rsi + rax + 96], ymm7
    add     rax, 128
    jmp     .lp
.red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; void saxpy_f32_avx2(float *dst, const float *src, uint64 n, float alpha)
; rdi = dst, rsi = src, rdx = n (multiple of 32, e.g. head_dim = 128), xmm0 = alpha
; dst[i] += alpha * src[i]
; ----------------------------------------------------------------------------
saxpy_f32_avx2:
    VBROADCASTSS_R ymm0, xmm0
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .done
    vmovups ymm1, [rdi + rax]
    vmovups ymm2, [rdi + rax + 32]
    vmovups ymm3, [rdi + rax + 64]
    vmovups ymm4, [rdi + rax + 96]
    VFMADD231PS ymm1, ymm0, [rsi + rax], ymm5
    VFMADD231PS ymm2, ymm0, [rsi + rax + 32], ymm6
    VFMADD231PS ymm3, ymm0, [rsi + rax + 64], ymm7
    VFMADD231PS ymm4, ymm0, [rsi + rax + 96], ymm8
    vmovups [rdi + rax], ymm1
    vmovups [rdi + rax + 32], ymm2
    vmovups [rdi + rax + 64], ymm3
    vmovups [rdi + rax + 96], ymm4
    add     rax, 128
    jmp     .lp
.done:
    ret

%if FAST_Q8
section .rodata
align 32
q8_pack_perm: dd 0, 4, 1, 5, 2, 6, 3, 7
q8_abs_mask:  dd 0x7FFFFFFF
q8_f127:      dd 127.0
q8_inv_127:   dd 0.007874015748031496       ; 1.0f / 127.0f
q8_f63:       dd 63.0
q8_inv_63:    dd 0.015873015873015872       ; 1.0f / 63.0f
q8_one16:     dw 1
q8_min_i8:    db -127
q8_min_i7:    db -63
q8_i8_63:     db 63
q8_i8_64:     db 64
%if AVX1
align 16
q8_one16x8:   times 8 dw 1
q8_min_i8x16: times 16 db -127
%endif
%endif

%if AVX1
section .rodata
align 16
f16_sign_mask: times 4 dd 0x00008000
f16_magic:     times 4 dd 0x77800000    ; 2^112
%endif

section .bss
alignb 64
g_fp16_scales: resd 1
%if FAST_Q8
alignb 64
q8_xq:        resb Q8_MAX_K
alignb 64
q8_xs:        resb (Q8_MAX_K / 32) * 4
alignb 64
q8_xu8:       resb Q8_MAX_K
%endif
