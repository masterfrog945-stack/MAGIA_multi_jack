#!/usr/bin/env bash
# Snapshot the sources, then build the clocked MAGIA RTL (34e5023) with the dual-path
# RedMulE of dual_path_redmule_2026-12-08. Status goes to the Windows results folder.
set -o pipefail
win=/mnt/c/Users/17961/Desktop/joy/master_thesis
snap=$HOME/master_thesis/dualpath-snap-20261208
work=$HOME/master_thesis/dualpath-rtl-20261208
status=$win/jack_redmule_hw/dualpath/results/build-status.txt
exec > >(tee -a "$HOME/master_thesis/dualpath-build-driver.log") 2>&1
date > "$status"
if [[ ! -d $snap ]]; then
    mkdir -p "$snap/jack_redmule_hw" "$snap/dual_path_redmule_2026-12-08"
    for d in clocked model rtl mixed; do
        rsync -a --exclude=results --exclude=__pycache__ "$win/jack_redmule_hw/$d" "$snap/jack_redmule_hw/"
    done
    rsync -a --exclude=__pycache__ "$win/dual_path_redmule_2026-12-08/hw" "$snap/dual_path_redmule_2026-12-08/"
    ln -s "$win/resnet8_redmule" "$snap/resnet8_redmule"
    echo SNAPSHOT_OK >> "$status"
fi
run=$snap/jack_redmule_hw/clocked/run_magia_rtl.sh
if [[ ! -d $work ]]; then
    bash "$run" prepare "$work" || { echo "PREPARE_FAIL" >> "$status"; date >> "$status"; exit 1; }
fi
start=$(date +%s)
JACK_RTL_MODE=dualpath JACK_REDMULE_MONITOR=1 MAGIA_VERILATOR_JOBS=20 bash "$run" build-rtl "$work"
rc=$?
echo "BUILD_RTL rc=$rc seconds=$(( $(date +%s) - start ))" >> "$status"
cat "$work/jack-simulator.sha256" >> "$status" 2>/dev/null
date >> "$status"
echo DONE >> "$status"
