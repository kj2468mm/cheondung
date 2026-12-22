#!/bin/bash
# Brown-out reset level 3 (2.7 V) + write protection of the firmware sectors 0-5 on the ONE XDrive Mini on USB.
# Usage: bash xdrive_protect.sh <output dir>
# The option-byte write restarts the drive: with bus power on, the boot calibration turns the motor (KJ's word first).
# Steps: state + settings backup -> boot mode -> option bytes and flash copy -> firmware compare (stop if different)
#        -> write -> state after the restart -> boot mode -> read back, protection test, flash copy, compare.
# The drive is left in boot mode (normal firmware again after a power cycle).
set -u
OUT="$1"; mkdir -p "$OUT"
HERE="$(cd "$(dirname "$0")" && pwd)"
DD="${DFU_UTIL_DIR:?set DFU_UTIL_DIR to the win64 folder of dfu-util 0.11}"
DU="$DD/dfu-util.exe"
FW="$HERE/../../hardware/motor_driver/firmware/CustomFirmware.bin"
TARGET='\xF3\xAA\x0C\x55\xF3\xAA\x0C\x55\xC0\xFF\x3F\x00\xC0\xFF\x3F\x00'
export PYTHONIOENCODING=utf-8
dfu_serials() { "$DU" -l 2>&1 | grep "Found DFU" | grep "alt=0" | grep -o 'serial="[0-9A-F]*"' | cut -d'"' -f2; }
optread() { rm -f "$2"; "$DU" -a 1 -S "$1" -s 0x1FFFC000:16 -U "$2" > /dev/null 2>&1; od -A n -t x1 "$2" | tr -s ' '; }
flashread() { rm -f "$2"; "$DU" -a 0 -S "$1" -s 0x08000000:0x100000 -U "$2" > /dev/null 2>&1; py -I "$HERE/flash_cmp.py" "$2" "$FW" | tail -4; }

echo "== 1. state"
NODE="boot"
if [ -z "$(dfu_serials)" ]; then
  timeout 90 py "$HERE/xdrive_state.py" --backup "$OUT" --dfu < /dev/null 2>&1 | tee "$OUT/state_before.txt" | grep -v "^$"
  NODE=$(grep -o "NODE 0x[0-9A-F]*" "$OUT/state_before.txt" | cut -d' ' -f2)
  sleep 6
fi
S="$(dfu_serials)"
[ "$(echo "$S" | wc -w)" = "1" ] || { echo "STOP: need exactly one drive in boot mode, found: '$S'"; exit 1; }
P="$OUT/${NODE}_${S}"
echo "drive $S (node $NODE) in boot mode"

echo "== 2. before"
printf "$TARGET" > "$OUT/optbytes_target.bin"
echo "option bytes before:$(optread "$S" "${P}_optbytes_before.bin")"
flashread "$S" "${P}_flash_before.bin" | tee "$OUT/cmp_before.txt"
grep -q "equals CustomFirmware.bin: True" "$OUT/cmp_before.txt" || { echo "STOP: firmware differs from the file - not protecting it"; exit 1; }
RDP=$(od -A n -t x1 -j 1 -N 1 "${P}_optbytes_before.bin" | tr -d ' ')
[ "$RDP" = "aa" ] || { echo "STOP: read protection byte is $RDP, not aa"; exit 1; }

echo "== 3. write"
if cmp -s "${P}_optbytes_before.bin" "$OUT/optbytes_target.bin"; then
  echo "already set - nothing written"
else
  "$DU" -a 1 -S "$S" -s 0x1FFFC000:will-reset -D "$OUT/optbytes_target.bin" 2>&1 | tr '\r' '\n' | grep -i "error\|File downloaded" | tail -2
  sleep 18
  if [ -z "$(dfu_serials)" ]; then
    echo "-- firmware state after the restart:"
    timeout 90 py "$HERE/xdrive_state.py" --dfu < /dev/null 2>&1 | tee "$OUT/state_after.txt" | grep -v "^$"
    sleep 6
  else
    echo "-- drive came back in boot mode (boot switch set): firmware state not checked"
  fi
fi

echo "== 4. verify"
echo "option bytes after: $(optread "$S" "${P}_optbytes_after.bin")"
cmp -s "${P}_optbytes_after.bin" "$OUT/optbytes_target.bin" && echo "option bytes equal to the target: PASS" || echo "option bytes differ from the target: FAIL"
timeout 120 py "$HERE/xdrive_wrp_test.py" "$DD/libusb-1.0.dll" "$S" 2>&1 | tail -3
flashread "$S" "${P}_flash_after.bin"
py -I -c "
import sys
a=open(sys.argv[1],'rb').read(); b=open(sys.argv[2],'rb').read()
print('sectors 0-9 unchanged against the copy before:', a[:0xC0000]==b[:0xC0000])
" "${P}_flash_before.bin" "${P}_flash_after.bin"
for f in state_before state_after cmp_before; do [ -f "$OUT/$f.txt" ] && mv -f "$OUT/$f.txt" "${P}_$f.txt"; done
echo "done: $S node $NODE (left in boot mode)"
