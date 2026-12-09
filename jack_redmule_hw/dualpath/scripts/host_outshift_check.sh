#!/usr/bin/env bash
# Host check of the one-job-per-block firmware (HAQ_OUTSHIFT) before the RTL runs: for each
# policy, generate the shifted fixture (sample 0), build clocked/target/main.c natively with
# the C model of the dual-path RedMulE (haq_launch_shift without __riscv) and run it. The
# firmware compares every layer with the generator's bit-exact model, so PASS here means the
# C side and the Python side agree on the shifts and the rounding.
# usage: host_outshift_check.sh [POLICY ...]   (default: the eight integer policies)
set -o pipefail
source "$HOME/master_thesis/env.sh"
set -u
win=/mnt/c/Users/17961/Desktop/joy/master_thesis
src=${HOST_CHECK_SRC:-$win/jack_redmule_hw/clocked}
out=$win/jack_redmule_hw/dualpath/results/outshift/host
work=$HOME/master_thesis/outshift-host
mkdir -p "$out" "$work"
policies=${*:-"all4 8444484448 8448884448 4848484848 8488884448 8448888888 8888888448 all8"}
summary=$out/summary.txt
date > "$summary"
for p in $policies; do
    d=$work/$p
    mkdir -p "$d"
    cp "$src/target/main.c" "$src/target/haq_mac.h" "$d/"
    if ! python -B "$src/generate_haq_fixture.py" "$d/resnet8_fixture.h" --policy "$p" --sample 0 \
            --out-shift > "$out/$p-gen.log" 2>&1; then
        echo "$p GEN_FAIL" >> "$summary"; continue
    fi
    if ! gcc -O2 -std=gnu11 -DHAQ_MIXED -DHAQ_DUALPATH -DHAQ_OUTSHIFT -I"$d" "$d/main.c" -lm \
            -o "$d/host" > "$out/$p-cc.log" 2>&1; then
        echo "$p CC_FAIL" >> "$summary"; continue
    fi
    "$d/host" > "$out/$p-host.log" 2>&1
    rc=$?
    echo "$p rc=$rc $(grep -a JACK_RESULT "$out/$p-host.log" | tail -1) shifts=$(grep -o '"out_shift": *[a-z]*' "$d/resnet8_fixture.json" | head -1)" >> "$summary"
done
date >> "$summary"
echo DONE >> "$summary"
