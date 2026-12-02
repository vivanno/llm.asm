#!/usr/bin/env bash
# Launch the bare-metal Qwen3 OS in QEMU from the current checkout.
#
# Default: direct Multiboot kernel + model, serial console in the terminal.
# This avoids needing a disk image or an ISO. KVM is used when /dev/kvm is
# accessible; otherwise QEMU falls back to TCG.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="$ROOT/models/qwen3-0.6b-q8_0.asmbin"
KERNEL="$ROOT/build/asm-llm-os.elf"
SMP=6
RAM=2G
ACCEL=auto
QEMU_BIN="${QEMU:-}"

usage() {
    cat <<'USAGE'
Usage: scripts/run_os_vm.sh [options]

Options:
  --model PATH     .asmbin model (default: models/qwen3-0.6b-q8_0.asmbin)
  --kernel PATH    OS kernel (default: build/asm-llm-os.elf)
  --smp N          virtual CPUs (default: 6)
  --ram SIZE       guest RAM (default: 2G)
  --tcg             force TCG instead of KVM
  --kvm             require KVM
  -h, --help        show this help

The default terminal mode uses COM1 serial:
  asm-llm> Bonjour
  asm-llm> /clear
  asm-llm> /halt

Set QEMU=/path/to/qemu-system-x86_64 to override the QEMU binary.
USAGE
}

while (($#)); do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --kernel) KERNEL="$2"; shift 2 ;;
        --smp) SMP="$2"; shift 2 ;;
        --ram) RAM="$2"; shift 2 ;;
        --tcg) ACCEL=tcg; shift ;;
        --kvm) ACCEL=kvm; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ ! -f "$MODEL" ]]; then
    echo "error: model not found: $MODEL" >&2
    exit 2
fi

if [[ ! -f "$KERNEL" ]]; then
    echo "[vm] kernel not found; building it..."
    NASM_BIN="${NASM:-$ROOT/.tools/nasm/usr/bin/nasm}"
    make -C "$ROOT" os FAST_Q8=1 NASM="$NASM_BIN"
fi

if [[ -z "$QEMU_BIN" ]]; then
    if command -v qemu-system-x86_64 >/dev/null 2>&1; then
        QEMU_BIN="$(command -v qemu-system-x86_64)"
    elif [[ -x "$ROOT/.tools/qemu/usr/bin/qemu-system-x86_64" ]]; then
        QEMU_BIN="$ROOT/.tools/qemu/usr/bin/qemu-system-x86_64"
    else
        echo "error: qemu-system-x86_64 not found." >&2
        echo "Install qemu-system-x86 or set QEMU=/path/to/qemu-system-x86_64." >&2
        exit 2
    fi
fi

ARGS=(-m "$RAM" -smp "$SMP" -kernel "$KERNEL" -initrd "$MODEL"
      -display none -serial stdio -monitor none -no-reboot)

# When using the extracted local QEMU, point it at the matching libraries and
# BIOS/VGA ROM data. A system QEMU normally finds these itself.
if [[ "$QEMU_BIN" == "$ROOT/.tools/qemu/"* ]]; then
    LOCAL_QEMU="$ROOT/.tools/qemu"
    export LD_LIBRARY_PATH="$LOCAL_QEMU/usr/lib/x86_64-linux-gnu:$LOCAL_QEMU/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    if [[ -d "$LOCAL_QEMU/share/qemu-data" ]]; then
        ARGS+=(-L "$LOCAL_QEMU/share/qemu-data")
    fi
fi

if [[ "$ACCEL" == tcg ]]; then
    ARGS+=(-accel tcg,thread=multi -cpu max)
elif [[ "$ACCEL" == kvm ]] || { [[ "$ACCEL" == auto ]] && [[ -r /dev/kvm && -w /dev/kvm ]]; }; then
    ARGS+=(-enable-kvm -cpu host)
else
    echo "[vm] /dev/kvm is not accessible; using TCG (slow)." >&2
    ARGS+=(-accel tcg,thread=multi -cpu max)
fi

echo "[vm] QEMU: $QEMU_BIN"
echo "[vm] kernel: $KERNEL"
echo "[vm] model: $MODEL"
echo "[vm] SMP=$SMP RAM=$RAM"
echo "[vm] Type /quit or /halt to power off."
exec "$QEMU_BIN" "${ARGS[@]}"
