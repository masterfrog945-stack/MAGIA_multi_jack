#!/usr/bin/env bash
# Round 2: snapshot the fixed sources, then run the nine exact runs and the eight one-job
# runs in parallel on the round-1 dual-path simulator; stay attached until all finish.
win=/mnt/c/Users/17961/Desktop/joy/master_thesis
here=$win/jack_redmule_hw/dualpath/scripts
snap=$HOME/master_thesis/dualpath-snap-20261208-v2
out=$win/jack_redmule_hw/dualpath/results/v2
mkdir -p "$out"
if [[ ! -d $snap ]]; then
    mkdir -p "$snap/jack_redmule_hw" "$snap/dual_path_redmule_2026-12-08"
    for d in clocked model rtl mixed; do
        rsync -a --exclude=results --exclude=__pycache__ "$win/jack_redmule_hw/$d" "$snap/jack_redmule_hw/"
    done
    rsync -a --exclude=__pycache__ "$win/dual_path_redmule_2026-12-08/hw" "$snap/dual_path_redmule_2026-12-08/"
    for l in resnet8_redmule resnet8_baseline tmp; do ln -s "$win/$l" "$snap/$l"; done
fi
mkdir -p "$out/firmware"
c=$snap/jack_redmule_hw/clocked
cp "$c/generate_haq_fixture.py" "$c/run_magia_rtl.sh" "$c/target/main.c" "$c/target/haq_mac.h" \
   "$c/target/CMakeLists.txt" "$out/firmware/"
(cd "$out/firmware" && sha256sum -- * > SHA256SUMS)
runs=${RUNS:-"all16:exact all4:exact 8444484448:exact 8448884448:exact 4848484848:exact
 8488884448:exact 8448888888:exact 8888888448:exact all8:exact all4:shift 8444484448:shift
 8448884448:shift 4848484848:shift 8488884448:shift 8448888888:shift 8888888448:shift all8:shift"}
for r in $runs; do
    bash "$here/run_policy_v2.sh" "${r%%:*}" "${r##*:}" &
    sleep 15
done
while sleep 60; do
    {
        date
        free -m | sed -n 2p
        ps -eo etimes,args | grep -a "variants/dps\?2-" | grep -av grep | sed -E 's#.*variants/([^/]+)/.*#\1#' | sort | uniq -c
    } > "$out/heartbeat.txt"
    jobs -r | grep -q . || break
done
wait
date >> "$out/heartbeat.txt"
echo ALL_DONE >> "$out/heartbeat.txt"
