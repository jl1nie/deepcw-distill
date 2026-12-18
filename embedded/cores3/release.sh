#!/bin/bash
# Build the CoreS3 firmware with a model blob and write the two release images
# (docs/en/cores3.md): <out>/distillcw-cores3-<version>-full.bin (bootloader, partition table
# and app, written at 0x0; the settings region in it is blank) and -update.bin (the app alone,
# written at 0x10000; keeps the settings).
#
#   embedded/cores3/release.sh <version> [blob] [out dir]
#
# Needs the ESP Rust toolchain (~/export-esp.sh) and espflash.
set -euo pipefail
ver=${1:?version, e.g. 0.1.0}
here=$(cd "$(dirname "$0")" && pwd)
blob=$(realpath "${2:-$here/../../models/s3/s1b/s1b.dcwt}")
out=$(realpath -m "${3:-$here/../../export/cores3}")
mkdir -p "$out"
cd "$here"
# shellcheck disable=SC1090
source ~/export-esp.sh
unset DCW_EXP
DISTILLCW_BLOB="$blob" cargo build --release
rel=target/xtensa-esp32s3-espidf/release
# the bootloader of the esp-idf build just used (the newest)
bl=$(ls -t "$rel"/build/esp-idf-sys-*/out/build/bootloader/bootloader.bin | head -1)
# esp-idf's bootloader, DIO at 80 MHz in its header (it switches to QIO itself; see esp32.md)
args=(--chip esp32s3 --bootloader "$bl" --partition-table partitions.csv
      --flash-mode dio --flash-freq 80mhz --flash-size 16mb)
espflash save-image "${args[@]}" --merge --skip-padding "$rel/distillcw-cores3" "$out/distillcw-cores3-$ver-full.bin"
espflash save-image "${args[@]}" "$rel/distillcw-cores3" "$out/distillcw-cores3-$ver-update.bin"
# the full image must hold the update image at 0x10000 and nothing after it
python3 - "$out/distillcw-cores3-$ver-full.bin" "$out/distillcw-cores3-$ver-update.bin" <<'EOF'
import sys
f, a = (open(p, "rb").read() for p in sys.argv[1:])
assert f[0x10000:] == a, "full image does not end with the app"
assert set(f[0x9000:0xF000]) == {0xFF}, "settings region not blank"
EOF
echo "model $(basename "$blob" .dcwt)"
sha256sum "$out"/distillcw-cores3-"$ver"-*.bin
