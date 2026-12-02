; ============================================================================
; src/constants.inc — Hardware, GDT/TSS, Paging, Sandbox ABI, Fault Constants
; Zero-App Ephemeral OS (Stage 1) — Pure x86-64 NASM
; ============================================================================

; --- Multiboot 1 ---
%define MB_HEADER_MAGIC     0x1BADB002
%define MB_HEADER_FLAGS     0x00000007      ; PAGE_ALIGN | MEMORY_INFO | VIDEO_MODE
%define MB_HEADER_CHECKSUM  (-(MB_HEADER_MAGIC + MB_HEADER_FLAGS))
%define MB_BOOTLOADER_MAGIC 0x2BADB002
%define MBI_FLAGS           0
%define MBI_CMDLINE         16
%define MBI_FB_ADDR         88              ; uint64 (valid when MBI flags bit 12 is set)
%define MBI_FB_PITCH        96
%define MBI_FB_WIDTH        100
%define MBI_FB_HEIGHT       104
%define MBI_FB_BPP          108             ; uint8
%define MBI_FB_TYPE         109             ; uint8: 1 = direct RGB

; --- GDT Selectors ---
%define SEL_KCODE           0x08
%define SEL_KDATA           0x10
%define SEL_UDATA           0x1B            ; 0x18 | RPL 3
%define SEL_UCODE           0x23            ; 0x20 | RPL 3
%define SEL_TSS             0x28

; --- IDT Vectors ---
%define VEC_APIC_TIMER      0x20
%define VEC_PIC_BASE        0x28
%define VEC_EXIT            0x80
%define VEC_APIC_SPURIOUS   0xFF

; --- Serial COM1 (0x3F8, 115200 8N1) ---
%define COM1_PORT           0x3F8
%define COM1_IER            0x3F9
%define COM1_FCR            0x3FA
%define COM1_LCR            0x3FB
%define COM1_MCR            0x3FC
%define COM1_LSR            0x3FD

; --- PS/2 Controller (8042) ---
%define PS2_DATA            0x60
%define PS2_STATUS          0x64
%define PS2_CMD             0x64

; --- 8259 PIC ---
%define PIC1_CMD            0x20
%define PIC1_DATA           0x21
%define PIC2_CMD            0xA0
%define PIC2_DATA           0xA1

; --- PIT Channel 2 (1,193,182 Hz) ---
%define PIT_CH2_DATA        0x42
%define PIT_CMD             0x43
%define PIT_PORT_B          0x61
%define PIT_FREQ_HZ         1193182

; --- Local APIC MMIO ---
%define APIC_DEFAULT_BASE   0xFEE00000
%define APIC_REG_ID         0x020
%define APIC_REG_EOI        0x0B0
%define APIC_REG_SVR        0x0F0
%define APIC_REG_LVT_TIMER  0x320
%define APIC_REG_INIT_CNT   0x380
%define APIC_REG_CURR_CNT   0x390
%define APIC_REG_DIV_CFG    0x3E0

; --- PCI Configuration Space ---
%define PCI_CONFIG_ADDR     0x0CF8
%define PCI_CONFIG_DATA     0x0CFC

; --- Bochs VBE Dispi (BGA) ---
%define VBE_DISPI_IOPORT_INDEX  0x01CE
%define VBE_DISPI_IOPORT_DATA   0x01CF
%define VBE_DISPI_INDEX_ID          0
%define VBE_DISPI_INDEX_XRES        1
%define VBE_DISPI_INDEX_YRES        2
%define VBE_DISPI_INDEX_BPP         3
%define VBE_DISPI_INDEX_ENABLE      4
%define VBE_DISPI_INDEX_BANK        5
%define VBE_DISPI_INDEX_VIRT_WIDTH  6
%define VBE_DISPI_INDEX_VIRT_HEIGHT 7
%define VBE_DISPI_INDEX_X_OFFSET    8
%define VBE_DISPI_INDEX_Y_OFFSET    9
%define VBE_DISPI_DISABLED          0x00
%define VBE_DISPI_ENABLED           0x01
%define VBE_DISPI_LFB_ENABLED       0x40

; --- Display Geometry (1024x768x32bpp: 1 scanline == 4096 bytes == 1 page!) ---
%define FB_WIDTH            1024
%define FB_HEIGHT           768
%define FB_BPP              32
%define FB_STRIDE           4096            ; 1024 * 4 = 4096
%define HUD_ROWS            32              ; Top 32 scanlines = Supervisor-only HUD
%define APP_FB_WIDTH        1024
%define APP_FB_HEIGHT       736             ; 768 - 32 = 736 scanlines = 736 pages
%define APP_FB_PAGES        736

; --- User Sandbox Virtual Addresses ---
%define USER_ABI_VA         0x10000000      ; 4 KiB RO+NX (ABI + InputState)
%define USER_INPUT_VA       0x10000040      ; InputState inside ABI page
%define USER_CODE_VA        0x10010000      ; 64 KiB RX (16 pages)
%define USER_CODE_PAGES     16
%define USER_CODE_MAX       65536
%define USER_TRAMP_VA       0x10020000      ; 4 KiB RX (exit trampoline)
%define USER_DATA_VA        0x10100000      ; 1 MiB RW+NX (256 pages)
%define USER_DATA_PAGES     256
%define USER_STACK_VA       0x10300000      ; 64 KiB RW+NX (16 pages, guards at +/-4K)
%define USER_STACK_PAGES    16
%define USER_STACK_TOP_VA   0x10310000
%define USER_FB_VA          0x20000000      ; 736 pages RW+NX -> LFB + 32*4096

; --- Page Table Entry Flags ---
%define PTE_P               0x001
%define PTE_RW              0x002
%define PTE_U               0x004
%define PTE_PWT             0x008
%define PTE_PCD             0x010
%define PTE_PS              0x080
%define PTE_NX              0x8000000000000000

; --- ZeroAppABI Struct Offsets (at USER_ABI_VA) ---
%define ABI_FB_PTR          0x00            ; uint64
%define ABI_STRIDE          0x08            ; uint64
%define ABI_TICKS_MS        0x10            ; uint64
%define ABI_INPUT_PTR       0x18            ; uint64
%define ABI_FB_WIDTH        0x20            ; uint32
%define ABI_FB_HEIGHT       0x24            ; uint32

; --- InputState Struct Offsets (at USER_INPUT_VA = USER_ABI_VA + 0x40) ---
%define INP_MOUSE_X         0x00            ; int32
%define INP_MOUSE_Y         0x04            ; int32
%define INP_MOUSE_DX        0x08            ; int32
%define INP_MOUSE_DY        0x0C            ; int32
%define INP_MOUSE_BUTTONS   0x10            ; uint32 (bit0=L, bit1=R, bit2=M)
%define INP_LAST_KEY        0x14            ; uint32 (ASCII)
%define INP_LAST_SCANCODE   0x18            ; uint32
%define INP_KEY_SEQ         0x1C            ; uint32
%define INP_KEYS            0x20            ; uint8[128]

; --- Sandbox Exit Reasons ---
%define SB_REASON_EXIT      0
%define SB_REASON_FAULT     1
%define SB_REASON_TIMEOUT   2
%define SB_REASON_ABORT     3

; --- SandboxResult Struct Offsets ---
%define SBR_REASON          0x00            ; uint64
%define SBR_VEC             0x08            ; uint64
%define SBR_ERR             0x10            ; uint64
%define SBR_RIP             0x18            ; uint64
%define SBR_CR2             0x20            ; uint64
%define SBR_RSP             0x28            ; uint64
%define SBR_RFLAGS          0x30            ; uint64
%define SBR_EXIT_CODE       0x38            ; uint64
%define SBR_TICKS_MS        0x40            ; uint64
%define SBR_RAX             0x48            ; uint64
%define SBR_RBX             0x50            ; uint64
%define SBR_RCX             0x58            ; uint64
%define SBR_RDX             0x60            ; uint64
%define SBR_RSI             0x68            ; uint64
%define SBR_RDI             0x70            ; uint64
%define SBR_SIZE            0x78

; --- Stacks & Buffers ---
%define BSP_STACK_SIZE      65536
%define TRAP_STACK_SIZE     32768
%define DF_STACK_SIZE       16384
%define CMDLINE_BUF_SIZE    1024
%define LINE_BUF_SIZE       512
%define ASM_SRC_MAX         32768

; --- Stage 2.2: 160x120 Scaled Back-Buffer ("1 Call = 1 Frame") Mode ---
%define FB160_WIDTH         160
%define FB160_HEIGHT        120
%define FB160_STRIDE        640             ; 160 * 4 bytes
%define FB160_BYTES         76800           ; 160 * 120 * 4
%define FB160_PAGES         19              ; ceil(76800 / 4096) = 19 pages
%define FB160_SCALE         6               ; 160*6=960 x 120*6=720 centered in 1024x768
%define FB160_OFF_X         32              ; (1024 - 960) / 2
%define FB160_OFF_Y         40              ; below 32px HUD (40..759 inside 768)
%define USER_FB160_VA       0x20400000      ; 19 pages RW+NX, guard pages +/-4K
%define USER_TRAMP160_VA    0x10020010      ; int 0x80 preserving EAX (0=present, 1=exit)
