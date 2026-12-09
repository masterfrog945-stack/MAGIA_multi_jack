#!/usr/bin/env bash
# Control run: the exact FP16 binary of the in-FMA E0 run (fp16-all16-s0, 2026-12-07, binary
# sha 0c713aad...) on the dual-path simulator. In FP16 mode that binary writes jack_fmt = 0
# and never touches mcnfig3 (reset 0), so it runs unchanged on the dual-path RedMulE. If its
# interval equals the old 9,401,364 cycles, the dual-path FP16 run's -126k cycles come from the
# rebuilt firmware (code generation), not from the hardware.
set -o pipefail
win=/mnt/c/Users/17961/Desktop/joy/master_thesis
old=$HOME/master_thesis/haq-redmule-integration-20261129/variants/fp16-all16-s0
work=$HOME/master_thesis/dualpath-rtl-20261208
d=$work/control/old-fp16-binary
out=$win/jack_redmule_hw/dualpath/results/network
status=$out/control-old-fp16-binary-status.txt
date > "$status"
mkdir -p "$d"
cp -r "$old/run/build" "$d/"
sha256sum "$d/build/verif" "$old/sdk/build/bin/resnet8_jack_w4a4" "$work/rtl-build/obj_dir/Vmagia_tb" >> "$status"
cd "$d" || exit 1
start=$(date +%s)
"$work/rtl-build/obj_dir/Vmagia_tb" +INST_HEX=build/stim_instr.txt +DATA_HEX=build/stim_data.txt \
    +INST_ENTRY=0xCC000000 +DATA_ENTRY=0xCC010000 +BOOT_ADDR=0xCC000080 +itb_file=build/verif.itb \
    > run.log 2>&1
rc=$?
{
    echo "# control: old in-FMA FP16 binary on the dual-path simulator; rc=$rc seconds=$(( $(date +%s) - start ))"
    grep -avE '^\[INFO\] [0-9]+ us elapsed|CORE_TRACER|axi_sim_mem' run.log
} > "$out/control-old-fp16-binary.log"
grep -aE 'JACK_RTL_INTERVAL|JACK_RESULT' run.log >> "$status"
echo "RUN_DONE rc=$rc seconds=$(( $(date +%s) - start ))" >> "$status"
date >> "$status"
echo DONE >> "$status"
