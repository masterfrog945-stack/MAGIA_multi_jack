#!/usr/bin/env bash
# Per-tile GEMM latency of ResNet-8's convolutions on the clocked MAGIA RTL (2 x 2 tiles) with
# the dual-path RedMulE: Huihang's test_jack_gemm (gvsoc_patch/0002) with the cases of
# gen_layer_test.py (8 shapes x FP16 / FP8 E4M3 / INT8 / INT4), run on all four tiles.
# Writes run.log and status to the Windows results folder.
set -o pipefail
source "$HOME/master_thesis/env.sh"
set -u
win=/mnt/c/Users/17961/Desktop/joy/master_thesis
work=$HOME/master_thesis/dualpath-rtl-20261208
hw=$HOME/master_thesis/dualpath-snap-20261208/dual_path_redmule_2026-12-08/hw
g=$work/gemm
out=$win/jack_redmule_hw/dualpath/results/gemm
mkdir -p "$g" "$out"
status=$out/status.txt
date >> "$status"
export C_INCLUDE_PATH="${MAGIA_C_HEADERS:-$HOME/tools/corev-gcc/riscv32-corev-elf/include}"
sim=$work/rtl-build/obj_dir/Vmagia_tb
test -x "$sim"

if [[ ! -d $g/sdk ]]; then
    git clone --quiet --local --no-hardlinks "$HOME/master_thesis/magia-sdk-resnet8" "$g/sdk"
fi
sdk=$g/sdk
test "$(git -C "$sdk" rev-parse HEAD)" = 20bb60c2be573da5f9bdbba10e80ecdf82d10946
if [[ ! -d $sdk/tests/magia/mesh/jack_gemm ]]; then
    git -C "$sdk" apply "$hw/gvsoc_patch/0002-sdk-test-jack-gemm.patch"
fi
t=$sdk/tests/magia/mesh/jack_gemm
cp -- "$win/jack_redmule_hw/dualpath/gemm_test/test.c" "$t/src/test.c"
mkdir -p "$t/include"
# One program per format, FP16 in two halves: the SDK's RTL loader keeps only the data at
# 0xCC010000 to 0xCC070000 (384 KB). PROGRAMS entries are FMT or FMT@FIRST:END (layers).
# Each program writes jobs-TAG.log (section "### format FMT first=FIRST") for gemm_table.py.
for prog in ${PROGRAMS:-fp16@0:4 fp16@4:8 e4m3 int8 int4}; do
    fmt=${prog%%@*}
    range=0:8
    [[ $prog == *@* ]] && range=${prog#*@}
    first=${range%%:*}
    tag=$fmt-${range/:/-}
    python "$win/jack_redmule_hw/dualpath/gemm_test/gen_layer_test_fmt.py" "$hw" "$fmt"         "$t/include/test.h" "$range" | tee "$out/gen-$tag.log"
    cp "$t/include/test.h" "$g/test-$tag.h"
    sha256sum "$t/src/test.c" "$t/include/test.h" > "$out/sources-$tag.sha256"
    make -C "$sdk" build test=test_jack_gemm tiles=2 compiler=GCC_MULTILIB pulp_cores=0         > "$out/build-$tag.log" 2>&1 || { echo "BUILD_FAIL $tag" >> "$status"; tail -30 "$out/build-$tag.log"; exit 1; }
    riscv64-unknown-elf-readelf -SW "$sdk/build/bin/test_jack_gemm" | grep -E ' \.(data|rodata|bss|sdata|sbss) '         > "$out/sections-$tag.txt" || true
    # Everything the program reads must lie below 0xCC070000, or it reads zeros.
    top=$(riscv64-unknown-elf-nm "$sdk/build/bin/test_jack_gemm" | awk '$3 == "_bss_end" {print $1}')
    if (( 16#$top > 16#cc070000 )); then echo "IMAGE_TOO_BIG $tag end=0x$top" >> "$status"; exit 1; fi
    echo "BUILD_OK $tag image_end=0x$top" >> "$status"
    start=$(date +%s)
    make -C "$sdk" run test=test_jack_gemm platform=verilator tiles=2 compiler=GCC_MULTILIB         pulp_cores=0 MAGIA_RTL_DIR="$work/MAGIA" MAGIA_VERILATOR_BIN="$sim"         BUILD_DIR="$g/run-$tag" BUILD_DIR_ABS="$g/run-$tag" > "$g/run-$tag.log" 2>&1
    rc=$?
    { echo "### format $fmt first=$first"
      grep -aE "JACK_GEMM|REDMULE_JOB|output [0-9]+ is" "$g/run-$tag.log"; } > "$out/jobs-$tag.log"
    echo "RUN $tag rc=$rc seconds=$(( $(date +%s) - start ))" >> "$status"
    grep -a "JACK_GEMM_DONE" "$g/run-$tag.log" >> "$status"
done
date >> "$status"
echo DONE >> "$status"
