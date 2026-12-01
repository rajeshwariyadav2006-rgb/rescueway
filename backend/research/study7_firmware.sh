#!/usr/bin/env bash
# Study 7 — firmware verification.
#
# The first draft had to disclose that the Arduino firmware "has not been
# compiled or tested on physical hardware in this work -- only static
# structural analysis was possible", because no AVR toolchain was
# available in the development environment. That is no longer true: this
# script builds the firmware for its actual target (ATmega328P / Arduino
# Uno, 16 MHz) against the official Arduino AVR core, with warnings
# escalated to errors, and reports the linked flash and SRAM footprint.
#
# This is a real cross-compile and link of the exact source file the
# hardware runs, producing a flashable .hex. It is still not a
# hardware-in-the-loop test -- no physical board is attached -- and the
# paper says so. But "compiles clean for the target with -Werror and fits
# in 32 KB" is a materially stronger claim than "the brackets balance".
set -euo pipefail

CORE=${CORE:-/home/claude/work/ArduinoCore-avr}
SKETCH=${SKETCH:-$(dirname "$0")/../arduino/traffic_controller.ino}
BUILD=${BUILD:-/tmp/fw_build}
OUT=${OUT:-$(dirname "$0")/results/study7_firmware.json}

MCU=atmega328p
F_CPU=16000000L
CFLAGS="-mmcu=$MCU -DF_CPU=$F_CPU -DARDUINO=10819 -DARDUINO_AVR_UNO -DARDUINO_ARCH_AVR -Os -ffunction-sections -fdata-sections"
INC="-I$CORE/cores/arduino -I$CORE/variants/standard"

rm -rf "$BUILD"; mkdir -p "$BUILD"

echo "== building Arduino core =="
for f in "$CORE"/cores/arduino/*.c; do
  avr-gcc $CFLAGS $INC -std=gnu11 -c "$f" -o "$BUILD/$(basename "$f").o"
done
for f in "$CORE"/cores/arduino/*.cpp; do
  avr-g++ $CFLAGS $INC -std=gnu++11 -fno-exceptions -fno-threadsafe-statics -c "$f" -o "$BUILD/$(basename "$f").o"
done
avr-gcc-ar rcs "$BUILD/core.a" "$BUILD"/*.o

echo "== compiling sketch (warnings are errors) =="
# An .ino is C++ with two things the Arduino IDE inserts before the
# compiler ever sees it: '#include <Arduino.h>', and a forward
# declaration for every top-level function (which is why sketches can
# call a function defined further down the file). Both are reproduced
# here mechanically, so what gets compiled is the sketch source itself
# plus exactly the preamble the real toolchain would have added -- not a
# hand-edited variant of the firmware.
python3 - "$SKETCH" "$BUILD/sketch.cpp" <<'PYEOF'
import re, sys
src = open(sys.argv[1]).read()
pattern = re.compile(
    r'^((?:void|int|bool|long|unsigned long|float|char|byte|String)\s+\w+\s*\([^;{]*\))\s*\{',
    re.MULTILINE)
protos = [m.group(1) + ';' for m in pattern.finditer(src)]
preamble = '#include <Arduino.h>\n' + '\n'.join(protos) + '\n'
open(sys.argv[2], 'w').write(preamble + src)
print(f'generated {len(protos)} forward declarations')
PYEOF
avr-g++ $CFLAGS $INC -std=gnu++11 -fno-exceptions -fno-threadsafe-statics \
        -Wall -Wextra -Werror -c "$BUILD/sketch.cpp" -o "$BUILD/sketch.o" \
        2> "$BUILD/warnings.txt" || { echo "COMPILE FAILED"; cat "$BUILD/warnings.txt"; exit 1; }

echo "== linking =="
avr-gcc -mmcu=$MCU -Wl,--gc-sections -o "$BUILD/firmware.elf" "$BUILD/sketch.o" "$BUILD/core.a" -lm
avr-objcopy -O ihex -R .eeprom "$BUILD/firmware.elf" "$BUILD/firmware.hex"

SIZE=$(avr-size --format=avr --mcu=$MCU "$BUILD/firmware.elf")
echo "$SIZE"

FLASH=$(echo "$SIZE" | grep "Program:" | awk '{print $2}')
SRAM=$(echo "$SIZE" | grep "Data:"    | awk '{print $2}')
HEXBYTES=$(wc -c < "$BUILD/firmware.hex")
WARN=$(wc -l < "$BUILD/warnings.txt")

mkdir -p "$(dirname "$OUT")"
cat > "$OUT" <<JSON
{
  "study": "firmware_build_verification",
  "toolchain": "$(avr-gcc --version | head -1)",
  "core": "official ArduinoCore-avr (cores/arduino, variants/standard)",
  "target": "ATmega328P @ 16 MHz (Arduino Uno)",
  "flags": "-Os -Wall -Wextra -Werror -std=gnu++11",
  "compiled": true,
  "linked": true,
  "hex_produced": true,
  "compiler_warnings": $WARN,
  "flash_bytes": $FLASH,
  "flash_capacity_bytes": 32256,
  "sram_bytes": $SRAM,
  "sram_capacity_bytes": 2048,
  "hex_file_bytes": $HEXBYTES
}
JSON
echo "wrote $OUT"
