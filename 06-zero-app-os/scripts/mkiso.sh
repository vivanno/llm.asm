#!/usr/bin/env bash
# ============================================================================
# Build BIOS-bootable GRUB2 Multiboot1 ISO for Zero-App Ephemeral OS
# Usage: scripts/mkiso.sh <zero-app-os.elf> <out.iso> [optional_model.zappm]
# ============================================================================
set -euo pipefail

ELF="${1:?usage: mkiso.sh <zero-app-os.elf> <out.iso> [model.zappm]}"
OUT_ISO="${2:?missing out.iso}"
MODEL="${3:-}"

OUT_DIR="$(dirname "$OUT_ISO")"
mkdir -p "$OUT_DIR"
WORK="$(mktemp -d "$OUT_DIR/iso-work.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

ISO_ROOT="$WORK/iso"
mkdir -p "$ISO_ROOT/boot/grub"
cp "$ELF" "$ISO_ROOT/boot/zero-app-os.elf"

MOD_LINE=""
if [[ -n "$MODEL" && -f "$MODEL" ]]; then
    # GRUB has to find ONE contiguous block below 4 GiB for each Multiboot module, which a
    # 2.5 GiB model often does not get ("error: out of memory"). So a big model goes in as
    # several modules of ZAPP_CHUNK_MB (default 512) MiB; the kernel maps them back together.
    CHUNK_MB="${ZAPP_CHUNK_MB:-512}"
    SIZE=$(stat -c %s "$MODEL")
    if (( SIZE > CHUNK_MB * 1048576 )); then
        echo "[mkiso] Bundling model as ${CHUNK_MB} MiB modules: $MODEL"
        split -b "${CHUNK_MB}M" -d -a 3 "$MODEL" "$ISO_ROOT/boot/minicpm5-2b-zeroapp.zappm."
        for part in "$ISO_ROOT"/boot/minicpm5-2b-zeroapp.zappm.[0-9][0-9][0-9]; do
            MOD_LINE+="    module /boot/$(basename "$part")"$'\n'
        done
    else
        echo "[mkiso] Bundling model into ISO: $MODEL"
        cp "$MODEL" "$ISO_ROOT/boot/minicpm5-2b-zeroapp.zappm"
        MOD_LINE="    module /boot/minicpm5-2b-zeroapp.zappm"
    fi
fi

cat > "$ISO_ROOT/boot/grub/grub.cfg" << GRUBEOF
serial --unit=0 --speed=115200 --word=8 --parity=no --stop=1
terminal_input console serial
terminal_output console serial
set timeout=1
set default=0

# Graphics for the kernel: on UEFI the GOP framebuffer (the Bochs VGA card does not exist
# on real hardware); on BIOS GRUB sets the VBE mode the Multiboot header asks for.
if [ "\$grub_platform" = "efi" ]; then
    insmod efi_gop
fi
set gfxmode=1024x768x32
set gfxpayload=keep

menuentry "Zero-App Ephemeral OS (Bare-Metal MiniCPM5-2B + Ring 3 Sandbox)" {
    multiboot /boot/zero-app-os.elf
${MOD_LINE}
    boot
}
GRUBEOF

grub-mkrescue -o "$OUT_ISO" "$ISO_ROOT" -iso-level 3 2>&1 | tail -n 10
ls -lh "$OUT_ISO"
