; ============================================================================
; matmul_batch.asm — Q8_0 row kernel using caller-provided activation buffers
; ============================================================================
bits 64
default rel

%include "isa.inc"

%ifndef Q8_PREFETCH
%define Q8_PREFETCH prefetcht0
%endif

extern g_fp16_scales

section .text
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

global matmul_q8_0_range_xq
matmul_q8_0_range_xq:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r11, rsi
    mov     rbp, rdx
    mov     rsi, r10
    sub     rsi, r9
    jle     .exit
    lea     rdx, [rcx + r9*4]
    mov     rcx, r8
    mov     r15, rcx
    mov     r13, rcx
    and     r13, -128

    cmp     dword [rel g_fp16_scales], 0
    jne     .fast_fp16

    ; FAST_Q8=1, v1 FP32 scales: row_stride = K + (K >> 3)
    ; ========================================================================
    mov     r14, rcx
    shr     r14, 3
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r9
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
    mov     rax, r9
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

; ----------------------------------------------------------------------------
; void matmul_q8_0_range_xq2(const void *W, const void *desc,
;                            uint64 K, uint64 r0, uint64 r1)
; desc: [0]=XqA [8]=XsA [16]=outA [24]=XqB [32]=XsB [40]=outB
; FAST_Q8=1, v2 FP16 scales, K multiple of 128.
; Processes two tokens per weight block, preserving the single-token 4-block
; accumulation order.
; ----------------------------------------------------------------------------
%macro PAIR_BLOCK 4
    ; %1 = byte offset, %2 = vpermilps imm, %3 = accA, %4 = accB
    vmovdqu ymm4, [rax + rbx + %1]      ; weight block, loaded once
    vmovdqa ymm5, [r11 + rbx + %1]      ; Xq A
    vpabsb  ymm6, ymm5
    vmovdqa ymm7, ymm4
    vpsignb ymm7, ymm7, ymm5
    vpmaddubsw ymm7, ymm6, ymm7
    vpmaddwd ymm7, ymm7, [rel q8_one16x16]
    vcvtdq2ps ymm7, ymm7
    vpermilps ymm14, ymm12, %2
    vfmadd231ps %3, ymm7, ymm14

    vmovdqa ymm5, [r10 + rbx + %1]      ; Xq B
    vpabsb  ymm6, ymm5
    vmovdqa ymm7, ymm4
    vpsignb ymm7, ymm7, ymm5
    vpmaddubsw ymm7, ymm6, ymm7
    vpmaddwd ymm7, ymm7, [rel q8_one16x16]
    vcvtdq2ps ymm7, ymm7
    vpermilps ymm15, ymm13, %2
    vfmadd231ps %4, ymm7, ymm15
%endmacro

global matmul_q8_0_range_xq2
matmul_q8_0_range_xq2:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24

    mov     r15, rdx                    ; K
    mov     r11, [rsi + 0]              ; XqA
    mov     rbp, [rsi + 8]              ; XsA
    mov     r10, [rsi + 24]             ; XqB
    mov     rax, [rsi + 40]             ; outB
    lea     rax, [rax + rcx*4]          ; outB + r0
    mov     [rsp + 0], rax
    mov     rax, [rsi + 32]             ; XsB
    mov     [rsp + 8], rax

    mov     rax, [rsi + 16]             ; outA
    mov     r9, rcx                     ; r0
    mov     rsi, r8                     ; r1
    sub     rsi, r9
    jle     .exit
    lea     rdx, [rax + r9*4]           ; outA pointer
    mov     r13, r15
    and     r13, -128
    mov     r14, r15
    shr     r14, 4
    add     r14, r15                    ; row_stride v2
    mov     rax, r9
    imul    rax, r14
    add     rax, rdi                    ; W + r0*row_stride

align 16
.row:
    lea     r12, [rax + r14]            ; next row
    lea     r8,  [rax + r15]            ; weight scales
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm8, ymm8, ymm8
    vxorps  ymm9, ymm9, ymm9
    vxorps  ymm10, ymm10, ymm10
    vxorps  ymm11, ymm11, ymm11
    xor     ebx, ebx
    xor     r9d, r9d
    test    r13, r13
    jz      .red

align 16
.blk4:
    vmovq   xmm14, qword [r8 + r9]
    CVTPH2PS4 xmm14, xmm15
    vmovups xmm12, [rbp + r9*2]
    vmulps  xmm12, xmm12, xmm14
    mov     rcx, [rsp + 8]
    vmovups xmm13, [rcx + r9*2]
    vmulps  xmm13, xmm13, xmm14
    vinsertf128 ymm12, ymm12, xmm12, 1
    vinsertf128 ymm13, ymm13, xmm13, 1

    PAIR_BLOCK 0,  0x00, ymm0, ymm8
    PAIR_BLOCK 32, 0x55, ymm1, ymm9
    PAIR_BLOCK 64, 0xAA, ymm2, ymm10
    PAIR_BLOCK 96, 0xFF, ymm3, ymm11

    add     rbx, 128
    add     r9, 8
    cmp     rbx, r13
    jb      .blk4

.red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0

    vaddps  ymm8, ymm8, ymm9
    vaddps  ymm10, ymm10, ymm11
    vaddps  ymm8, ymm8, ymm10
    vhaddps ymm8, ymm8, ymm8
    vhaddps ymm8, ymm8, ymm8
    vextractf128 xmm1, ymm8, 1
    vaddss  xmm8, xmm8, xmm1
    mov     rcx, [rsp + 0]
    vmovss  [rcx], xmm8
    add     qword [rsp + 0], 4

    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row

.exit:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void matmul_q8_0_range_4x2(const void *W, const int8_t **xq,
;                            const float **xs, float **out,
;                            uint64 K, uint64 B, uint64 r0, uint64 r1)
; ABI: rdi=W, rsi=xq_arr, rdx=xs_arr, rcx=out_arr,
;      r8=K, r9=B, r10=r0, r11=r1
; 4 weight rows x 2 tokens. r1-r0 must be a multiple of 4.
; B is the token count; processes floor(B/2) pairs.
; FAST_Q8=1, v2 FP16 scales, K multiple of 32.
; ----------------------------------------------------------------------------
%define TILE_SCALE_BYTES 4096

%macro TILE_ROW 4
    ; %1 = weight row pointer, %2 = acc token0, %3 = acc token1,
    ; %4 = vpermilps selector for the row scale
    vmovdqu    ymm12, [%1 + rcx]
    vpabsb     ymm13, ymm12
    vpsignb    ymm14, ymm8, ymm12
    vpsignb    ymm12, ymm9, ymm12
    vpmaddubsw ymm14, ymm13, ymm14
    vpmaddubsw ymm12, ymm13, ymm12
    vpmaddwd   ymm14, ymm14, ymm15
    vpmaddwd   ymm12, ymm12, ymm15
    vcvtdq2ps  ymm14, ymm14
    vcvtdq2ps  ymm12, ymm12
    vpermilps  ymm13, ymm10, %4
    vfmadd231ps %2, ymm14, ymm13
    vpermilps  ymm13, ymm11, %4
    vfmadd231ps %3, ymm12, ymm13
%endmacro

%macro HSUM_ACC 2
    ; %1 = ymm accumulator, %2 = xmm scratch (also receives scalar sum)
    vextractf128 xmm%2, ymm%1, 1
    vaddps       xmm%1, xmm%1, xmm%2
    vmovhlps     xmm%2, xmm%1, xmm%1
    vaddps       xmm%1, xmm%1, xmm%2
    vmovshdup    xmm%2, xmm%1
    vaddss       xmm%1, xmm%1, xmm%2
%endmacro

%macro TILE_ROW_U7 4
    vmovdqu    ymm12, [%1 + rcx]
    vpmaddubsw ymm14, ymm8, ymm12
    vpmaddubsw ymm13, ymm9, ymm12
    vpmaddwd   ymm14, ymm14, [rel q8_one16x16]
    vpmaddwd   ymm13, ymm13, [rel q8_one16x16]
    vcvtdq2ps  ymm14, ymm14
    vcvtdq2ps  ymm13, ymm13
    vpermilps  ymm12, ymm10, %4
    vfmadd231ps %2, ymm14, ymm12
    vpermilps  ymm12, ymm11, %4
    vfmadd231ps %3, ymm13, ymm12
%endmacro

global matmul_q8_0_range_4x2
global matmul_q8_0_range_4x2_u7
global g_corr4_ptr
global g_u8_arr
matmul_q8_0_range_4x2:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 136 + TILE_SCALE_BYTES

    mov     [rsp + 0], rdi              ; W
    mov     [rsp + 8], rsi              ; xq_arr
    mov     [rsp + 16], rdx             ; xs_arr
    mov     [rsp + 24], rcx             ; out_arr
    mov     [rsp + 32], r8              ; K
    and     r9, -2
    mov     [rsp + 40], r9              ; even token count
    mov     [rsp + 48], r10             ; row
    mov     [rsp + 56], r11             ; r_end
    mov     rax, r8
    shr     rax, 4
    add     rax, r8
    mov     [rsp + 64], rax             ; row stride (v2)

    vpbroadcastw ymm15, [rel q8_one16]

.row_tile:
    mov     rax, [rsp + 48]
    lea     rcx, [rax + 4]
    cmp     rcx, [rsp + 56]
    ja      .done

    mov     rdi, [rsp + 0]
    mov     rdx, [rsp + 64]
    imul    rax, rdx
    lea     rbx, [rdi + rax]
    lea     rbp, [rbx + rdx]
    lea     r12, [rbp + rdx]
    lea     r13, [r12 + rdx]

    ; Pack this row tile's four FP16 scale sets once for all token pairs.
    mov     r10, [rsp + 32]             ; K
    mov     r11, r10
    shr     r11, 4                      ; scale bytes per row
    xor     ecx, ecx
    xor     edx, edx
.scale_pack:
    lea     r8, [rbx + r10]
    movzx   eax, word [r8 + rcx]
    lea     r8, [rbp + r10]
    movzx   r9d, word [r8 + rcx]
    shl     r9, 16
    or      rax, r9
    lea     r8, [r12 + r10]
    movzx   r9d, word [r8 + rcx]
    shl     r9, 32
    or      rax, r9
    lea     r8, [r13 + r10]
    movzx   r9d, word [r8 + rcx]
    shl     r9, 48
    or      rax, r9
    vmovq   xmm0, rax
    vcvtph2ps xmm0, xmm0
    vmovups [rsp + 136 + rdx], xmm0
    add     rcx, 2
    add     rdx, 16
    cmp     rcx, r11
    jb      .scale_pack

    mov     qword [rsp + 72], 0         ; token pair
.pair_loop:
    mov     rax, [rsp + 72]
    cmp     rax, [rsp + 40]
    jae     .next_row_tile

    mov     rcx, [rsp + 8]
    mov     r14, [rcx + rax*8]
    mov     r15, [rcx + rax*8 + 8]

    mov     rcx, [rsp + 16]
    mov     rdi, [rcx + rax*8]
    mov     rsi, [rcx + rax*8 + 8]

    mov     rcx, [rsp + 24]
    mov     r8,  [rcx + rax*8]
    mov     r9,  [rcx + rax*8 + 8]
    mov     [rsp + 80], r8              ; out token0
    mov     [rsp + 88], r9              ; out token1

    mov     r10, [rsp + 32]             ; K bytes
    xor     ecx, ecx                    ; block byte offset

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm4, ymm4, ymm4
    vxorps  ymm5, ymm5, ymm5
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7

align 16
.blk:
    vmovdqu ymm8, [r14 + rcx]           ; activation token 0
    vmovdqu ymm9, [r15 + rcx]           ; activation token 1

    ; Four packed FP16 weight scales for this block.
    mov     rdx, rcx
    shr     rdx, 1
    vmovups xmm10, [rsp + 136 + rdx]    ; da = 4 fp32 weight scales

    vmovaps xmm12, xmm10
    mov     rdx, rcx
    shr     rdx, 3
    vbroadcastss xmm13, [rdi + rdx]     ; xs token0
    vmulps  xmm10, xmm10, xmm13
    vinsertf128 ymm10, ymm10, xmm10, 1
    vbroadcastss xmm13, [rsi + rdx]     ; xs token1
    vmulps  xmm11, xmm12, xmm13
    vinsertf128 ymm11, ymm11, xmm11, 1

    TILE_ROW rbx, ymm0, ymm4, 0x00
    TILE_ROW rbp, ymm1, ymm5, 0x55
    TILE_ROW r12, ymm2, ymm6, 0xAA
    TILE_ROW r13, ymm3, ymm7, 0xFF

    add     rcx, 32
    cmp     rcx, r10
    jb      .blk

    HSUM_ACC 0, 8
    HSUM_ACC 1, 9
    HSUM_ACC 2, 10
    HSUM_ACC 3, 11
    vunpcklps xmm8, xmm0, xmm1
    vunpcklps xmm9, xmm2, xmm3
    vmovlhps  xmm8, xmm8, xmm9
    mov     rax, [rsp + 48]
    mov     rcx, [rsp + 80]
    vmovups [rcx + rax*4], xmm8

    HSUM_ACC 4, 8
    HSUM_ACC 5, 9
    HSUM_ACC 6, 10
    HSUM_ACC 7, 11
    vunpcklps xmm8, xmm4, xmm5
    vunpcklps xmm9, xmm6, xmm7
    vmovlhps  xmm8, xmm8, xmm9
    mov     rcx, [rsp + 88]
    vmovups [rcx + rax*4], xmm8

    add     qword [rsp + 72], 2
    jmp     .pair_loop

.next_row_tile:
    add     qword [rsp + 48], 4
    jmp     .row_tile

.done:
    add     rsp, 136 + TILE_SCALE_BYTES
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

global matmul_q8_0_range_4x2_u7
matmul_q8_0_range_4x2_u7:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 136 + TILE_SCALE_BYTES

    mov     [rsp + 0], rdi              ; W
    mov     [rsp + 8], rsi              ; xq_arr
    mov     [rsp + 16], rdx             ; xs_arr
    mov     [rsp + 24], rcx             ; out_arr
    mov     [rsp + 32], r8              ; K
    and     r9, -2
    mov     [rsp + 40], r9              ; even token count
    mov     [rsp + 48], r10             ; row
    mov     [rsp + 56], r11             ; r_end
    mov     rax, r8
    shr     rax, 4
    add     rax, r8
    mov     [rsp + 64], rax             ; row stride (v2)
    mov     rax, [rel g_corr4_ptr]
    mov     [rsp + 96], rax


.row_tile:
    mov     rax, [rsp + 48]
    lea     rcx, [rax + 4]
    cmp     rcx, [rsp + 56]
    ja      .done

    mov     rdi, [rsp + 0]
    mov     rdx, [rsp + 64]
    imul    rax, rdx
    lea     rbx, [rdi + rax]
    lea     rbp, [rbx + rdx]
    lea     r12, [rbp + rdx]
    lea     r13, [r12 + rdx]

    mov     rax, [rsp + 96]
    test    rax, rax
    jz      .no_corr_row
    mov     rdx, [rsp + 48]
    shr     rdx, 2
    mov     rcx, [rsp + 32]
    shr     rcx, 1                      ; K/2 = blocks * 16 bytes
    imul    rdx, rcx
    add     rax, rdx
.no_corr_row:
    mov     [rsp + 104], rax

    ; Pack this row tile's four FP16 scale sets once for all token pairs.
    mov     r10, [rsp + 32]             ; K
    mov     r11, r10
    shr     r11, 4                      ; scale bytes per row
    xor     ecx, ecx
    xor     edx, edx
.scale_pack:
    lea     r8, [rbx + r10]
    movzx   eax, word [r8 + rcx]
    lea     r8, [rbp + r10]
    movzx   r9d, word [r8 + rcx]
    shl     r9, 16
    or      rax, r9
    lea     r8, [r12 + r10]
    movzx   r9d, word [r8 + rcx]
    shl     r9, 32
    or      rax, r9
    lea     r8, [r13 + r10]
    movzx   r9d, word [r8 + rcx]
    shl     r9, 48
    or      rax, r9
    mov     [rsp + 136 + rdx], rax
    add     rcx, 2
    add     rdx, 8
    cmp     rcx, r11
    jb      .scale_pack

    mov     qword [rsp + 72], 0         ; token pair
.pair_loop:
    mov     rax, [rsp + 72]
    cmp     rax, [rsp + 40]
    jae     .next_row_tile

    mov     rcx, [rsp + 8]
    mov     r14, [rcx + rax*8]
    mov     r15, [rcx + rax*8 + 8]

    mov     rcx, [rsp + 16]
    mov     rdi, [rcx + rax*8]
    mov     rsi, [rcx + rax*8 + 8]

    mov     rcx, [rsp + 24]
    mov     r8,  [rcx + rax*8]
    mov     r9,  [rcx + rax*8 + 8]
    mov     [rsp + 80], r8              ; out token0
    mov     [rsp + 88], r9              ; out token1

    mov     r10, [rsp + 32]             ; K bytes
    xor     ecx, ecx                    ; block byte offset

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm4, ymm4, ymm4
    vxorps  ymm5, ymm5, ymm5
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7
    vxorps  ymm15, ymm15, ymm15

align 16
.blk:
    vmovdqu ymm8, [r14 + rcx]           ; activation token 0
    vmovdqu ymm9, [r15 + rcx]           ; activation token 1

    ; Four packed FP16 weight scales for this block.
    mov     rdx, rcx
    shr     rdx, 2
    vmovq   xmm10, [rsp + 136 + rdx]
    vcvtph2ps xmm10, xmm10              ; da = 4 weight scales

    vmovaps xmm12, xmm10
    mov     rdx, rcx
    shr     rdx, 3
    vbroadcastss xmm13, [rdi + rdx]     ; xs token0
    vmulps  xmm10, xmm10, xmm13
    vinsertf128 ymm10, ymm10, xmm10, 1
    vbroadcastss xmm13, [rsi + rdx]     ; xs token1
    vmulps  xmm11, xmm12, xmm13
    vinsertf128 ymm11, ymm11, xmm11, 1

    mov     rax, [rsp + 104]
    mov     rdx, rcx
    shr     rdx, 1
    vcvtdq2ps xmm13, [rax + rdx]
    vmulps  xmm14, xmm13, xmm10
    vmulps  xmm13, xmm13, xmm11
    vinsertf128 ymm14, ymm14, xmm13, 1
    vaddps  ymm15, ymm15, ymm14

    TILE_ROW_U7 rbx, ymm0, ymm4, 0x00
    TILE_ROW_U7 rbp, ymm1, ymm5, 0x55
    TILE_ROW_U7 r12, ymm2, ymm6, 0xAA
    TILE_ROW_U7 r13, ymm3, ymm7, 0xFF

    add     rcx, 32
    cmp     rcx, r10
    jb      .blk

    vmulps  ymm15, ymm15, [rel g_const64]
    HSUM_ACC 0, 8
    HSUM_ACC 1, 9
    HSUM_ACC 2, 10
    HSUM_ACC 3, 11
    vunpcklps xmm8, xmm0, xmm1
    vunpcklps xmm9, xmm2, xmm3
    vmovlhps  xmm8, xmm8, xmm9
    vsubps  xmm8, xmm8, xmm15
    mov     rax, [rsp + 48]
    mov     rcx, [rsp + 80]
    vmovups [rcx + rax*4], xmm8

    HSUM_ACC 4, 8
    HSUM_ACC 5, 9
    HSUM_ACC 6, 10
    HSUM_ACC 7, 11
    vunpcklps xmm8, xmm4, xmm5
    vunpcklps xmm9, xmm6, xmm7
    vmovlhps  xmm8, xmm8, xmm9
    vextractf128 xmm9, ymm15, 1
    vsubps  xmm8, xmm8, xmm9
    mov     rcx, [rsp + 88]
    vmovups [rcx + rax*4], xmm8

    add     qword [rsp + 72], 2
    jmp     .pair_loop

.next_row_tile:
    add     qword [rsp + 48], 4
    jmp     .row_tile

.done:
    add     rsp, 136 + TILE_SCALE_BYTES
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
align 32
q8_pack_perm: dd 0, 4, 1, 5, 2, 6, 3, 7
q8_abs_mask:  dd 0x7FFFFFFF
q8_f127:      dd 127.0
q8_inv_127:   dd 0.007874015748031496
q8_one16:     dw 1
q8_one16x16:  times 16 dw 1
g_const64: times 8 dd 64.0
q8_min_i8:    db -127


section .bss
alignb 64
g_corr4_ptr: resq 1
g_u8_arr:    resq 1
