#!/usr/bin/env bash
# Compile-only check of the firmware's code generation: build clocked/target (main.c,
# haq_mac.h, CMakeLists.txt) with the fixture of an old in-FMA run and compare the
# disassembly of every function with that run's binary (addresses and branch targets
# stripped). usage: codegen_compare.sh LABEL OLD_VARIANT "OPTION=ON ..."
set -o pipefail
source "$HOME/master_thesis/env.sh"
set -u
label=$1 old=$2 options=$3
win=/mnt/c/Users/17961/Desktop/joy/master_thesis
src=$win/jack_redmule_hw/clocked/target
d=$HOME/master_thesis/codegen/$label
out=$win/jack_redmule_hw/dualpath/results/codegen
mkdir -p "$d" "$out"
export C_INCLUDE_PATH=$HOME/tools/corev-gcc/riscv32-corev-elf/include
if [[ ! -d $d/sdk ]]; then
    git clone --quiet --local --no-hardlinks "$HOME/master_thesis/magia-sdk-resnet8" "$d/sdk"
    python -B "$win/jack_redmule_hw/clocked/prepare_fast_boot.py" "$d/sdk" > /dev/null
fi
app=$d/sdk/tests/magia/mesh/resnet8_jack_w4a4
mkdir -p "$app"
grep -Fxq "add_subdirectory(resnet8_jack_w4a4)" "$d/sdk/tests/magia/mesh/CMakeLists.txt" ||
    printf '\nadd_subdirectory(resnet8_jack_w4a4)\n' >> "$d/sdk/tests/magia/mesh/CMakeLists.txt"
cp "$src/main.c" "$src/haq_mac.h" "$app/"
cp "$old/sdk/tests/magia/mesh/resnet8_jack_w4a4/resnet8_fixture.h" "$app/"
{
    for o in JACK_DIAGNOSTICS JACK_ZFINX HAQ_MIXED HAQ_DUALPATH HAQ_OUTSHIFT HAQ_FP16 HAQ_SELFTEST; do
        v=OFF
        [[ " $options " == *" $o=ON "* ]] && v=ON
        printf 'set(%s %s CACHE BOOL "" FORCE)\n' "$o" "$v"
    done
    cat "$src/CMakeLists.txt"
} > "$app/CMakeLists.txt"
make -C "$d/sdk" build test=resnet8_jack_w4a4 tiles=2 compiler=GCC_MULTILIB pulp_cores=0 > "$d/build.log" 2>&1 ||
    { echo "$label BUILD_FAIL"; tail -20 "$d/build.log"; exit 1; }
norm() {   # function -> normalized instruction list
    riscv64-unknown-elf-objdump -d "$1" | awk '
        /^[0-9a-f]+ <[^>]+>:$/ { f = $2; next }
        /^ *[0-9a-f]+:\t/ { sub(/^ *[0-9a-f]+:\t[0-9a-f]+[ \t]+/, ""); gsub(/[0-9a-f]+ <[^>]+>/, "T");
                            sub(/[ \t]*#.*/, ""); print f "\t" $0 }'
}
new=$d/sdk/build/bin/resnet8_jack_w4a4
ob=$old/sdk/build/bin/resnet8_jack_w4a4
norm "$ob" > "$d/old.s"
norm "$new" > "$d/new.s"
{
    echo "## $label: $options vs $(basename "$old")"
    echo "function sizes (old / new):"
    join -a1 -a2 -e - -o 0,1.2,2.2 \
        <(riscv64-unknown-elf-nm -S "$ob" | awk 'tolower($3)=="t" {print $4, strtonum("0x"$2)}' | sort) \
        <(riscv64-unknown-elf-nm -S "$new" | awk 'tolower($3)=="t" {print $4, strtonum("0x"$2)}' | sort) |
        awk '$2 != $3' | grep -E '^(mac|mac_part|mac_part_fp16|haq_|run_network|main|accelerator)' || echo "  (all MAC functions equal in size)"
    for f in mac mac_part; do
        if grep -q "^<$f>" "$d/old.s" || grep -q "^<$f>" "$d/new.s"; then
            n=$(diff <(grep "^<$f>" "$d/old.s") <(grep "^<$f>" "$d/new.s") | grep -c '^[<>]')
            echo "  $f: $(grep -c "^<$f>" "$d/old.s") / $(grep -c "^<$f>" "$d/new.s") instructions, $n differing lines"
            diff <(grep "^<$f>" "$d/old.s") <(grep "^<$f>" "$d/new.s") | grep '^[<>]' | head -12
        fi
    done
} | tee "$out/$label.txt"
