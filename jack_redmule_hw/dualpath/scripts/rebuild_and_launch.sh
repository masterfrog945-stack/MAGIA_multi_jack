#!/usr/bin/env bash
# Rebuild the dual-path MAGIA simulator (with the RedMulE job monitor), then run the per-tile
# GEMM test and the nine network runs on it. Keeps one WSL client attached until all are done.
win=/mnt/c/Users/17961/Desktop/joy/master_thesis
s=$win/jack_redmule_hw/dualpath/scripts
work=$HOME/master_thesis/dualpath-rtl-20261208
rsync -a --exclude=results --exclude=__pycache__ "$win/jack_redmule_hw/clocked" \
    "$HOME/master_thesis/dualpath-snap-20261208/jack_redmule_hw/"
rm -rf "$work/rtl-build" "$work/variants"/dp-* "$work/drivers" "$work/gemm/run-"*
rm -f "$win/jack_redmule_hw/dualpath/results/network/"dp-* "$win/jack_redmule_hw/dualpath/results/network/heartbeat.txt"
bash "$s/build_dualpath_rtl.sh"
grep -q "BUILD_RTL rc=0" "$win/jack_redmule_hw/dualpath/results/build-status.txt" || exit 1
grep -rlq REDMULE_JOB "$work/rtl-build/obj_dir/" || { echo "MONITOR_MISSING" >> "$win/jack_redmule_hw/dualpath/results/build-status.txt"; exit 1; }
echo MONITOR_OK >> "$win/jack_redmule_hw/dualpath/results/build-status.txt"
bash "$win/jack_redmule_hw/dualpath/gemm_test/run_gemm_rtl.sh" > "$work/gemm-driver.log" 2>&1 &
bash "$s/launch_network_runs.sh"
wait
