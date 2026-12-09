#!/usr/bin/env bash
# Snapshot the current sources (with HAQ_OUTSHIFT) next to the exact runs' snapshot, then
# start the eight one-job-per-block runs in parallel on the same dual-path simulator and keep
# this WSL client attached until all have finished.
win=/mnt/c/Users/17961/Desktop/joy/master_thesis
here=$win/jack_redmule_hw/dualpath/scripts
snap=$HOME/master_thesis/dualpath-snap-20261208-shift
out=$win/jack_redmule_hw/dualpath/results/outshift/network
mkdir -p "$out"
if [[ ! -d $snap ]]; then
    mkdir -p "$snap/jack_redmule_hw" "$snap/dual_path_redmule_2026-12-08"
    for d in clocked model rtl mixed; do
        rsync -a --exclude=results --exclude=__pycache__ "$win/jack_redmule_hw/$d" "$snap/jack_redmule_hw/"
    done
    rsync -a --exclude=__pycache__ "$win/dual_path_redmule_2026-12-08/hw" "$snap/dual_path_redmule_2026-12-08/"
    for l in resnet8_redmule resnet8_baseline tmp; do ln -s "$win/$l" "$snap/$l"; done
fi
sha256sum "$snap/jack_redmule_hw/clocked/"{generate_haq_fixture.py,run_magia_rtl.sh} \
    "$snap/jack_redmule_hw/clocked/target/"{main.c,haq_mac.h,CMakeLists.txt} > "$out/snapshot.sha256"
policies=${POLICIES:-"all4 8444484448 8448884448 4848484848 8488884448 8448888888 8888888448 all8"}
for p in $policies; do
    bash "$here/run_policy_outshift.sh" "$p" &
    sleep 20
done
while sleep 60; do
    {
        date
        free -m | sed -n 2p
        ps -eo rss,etimes,args --sort=-rss | grep -a "variants/dps-" | grep -av grep | head -12
    } > "$out/heartbeat.txt"
    jobs -r | grep -q . || break
done
wait
date >> "$out/heartbeat.txt"
echo ALL_DONE >> "$out/heartbeat.txt"
