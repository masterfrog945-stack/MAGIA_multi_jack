#!/usr/bin/env bash
# Start the nine whole-network runs (FP16 + eight integer policies) in parallel and keep this
# WSL client attached until all have finished.
here=/mnt/c/Users/17961/Desktop/joy/master_thesis/jack_redmule_hw/dualpath/scripts
out=/mnt/c/Users/17961/Desktop/joy/master_thesis/jack_redmule_hw/dualpath/results/network
mkdir -p "$out"
policies=${POLICIES:-"all16 all4 8444484448 8448884448 4848484848 8488884448 8448888888 8888888448 all8"}
for p in $policies; do
    bash "$here/run_policy.sh" "$p" &
    sleep 20
done
while sleep 60; do
    {
        date
        free -m | sed -n 2p
        ps -eo rss,etimes,args --sort=-rss | grep -a "Vmagia_tb" | grep -v grep | head -12
    } > "$out/heartbeat.txt"
    jobs -r | grep -q . || break
done
wait
date >> "$out/heartbeat.txt"
echo ALL_DONE >> "$out/heartbeat.txt"
