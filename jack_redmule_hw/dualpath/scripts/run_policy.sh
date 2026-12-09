#!/usr/bin/env bash
# One whole-network ResNet-8 run on the clocked MAGIA RTL with the dual-path RedMulE.
# usage: run_policy.sh POLICY   (all16, all4, all8 or ten digits such as 8444484448)
# Same flags as the in-FMA runs (haqv3f-*-s0, fp16-all16-s0): sample 0, Zfinx, fast boot;
# the firmware adds HAQ_DUALPATH (jack_fmt, signedness, shift 0). Status and the filtered log
# go to the Windows results folder.
set -o pipefail
policy=${1:?policy}
win=/mnt/c/Users/17961/Desktop/joy/master_thesis
snap=$HOME/master_thesis/dualpath-snap-20261208
work=$HOME/master_thesis/dualpath-rtl-20261208
variant=dp-$policy-s0
out=$win/jack_redmule_hw/dualpath/results/network
mkdir -p "$out" "$work/drivers"
status=$out/$variant-status.txt
date > "$status"
run=$snap/jack_redmule_hw/clocked/run_magia_rtl.sh
export JACK_VARIANT=$variant HAQ_POLICY=$policy JACK_SAMPLE=0 JACK_ZFINX=ON HAQ_DUALPATH=ON \
       MAGIA_RTL_FAST_BOOT=1
art=$work/variants/$variant
if ! bash "$run" build-app "$work" > "$work/drivers/$variant-build.out" 2>&1; then
    echo BUILD_FAIL >> "$status"; tail -20 "$work/drivers/$variant-build.out" >> "$status"
    date >> "$status"; echo DONE >> "$status"; exit 1
fi
echo BUILD_OK >> "$status"
grep -E '^/\* node' "$art/sdk/tests/magia/mesh/resnet8_jack_w4a4/resnet8_fixture.h" >> "$status" || true
cp "$art/haq-fixture.json" "$out/$variant.fixture.json"
cat "$art/jack-app.sha256" >> "$status"
start=$(date +%s)
bash "$run" run "$work" > "$work/drivers/$variant-run.out" 2>&1
rc=$?
seconds=$(( $(date +%s) - start ))
{
    echo "# $variant: run rc=$rc seconds=$seconds; MAGIA $(cat "$work/magia-revision.txt") SDK $(cat "$work/sdk-revision.txt")"
    echo "# dual-path RedMulE (dual_path_redmule_2026-12-08); run.log without per-10us progress and tracer lines"
    grep -avE '^\[INFO\] [0-9]+ us elapsed|CORE_TRACER|axi_sim_mem' "$art/run.log"
} > "$out/$variant.log"
grep -aE 'JACK_RTL_INTERVAL|JACK_RESULT' "$art/run.log" >> "$status"
echo "RUN_DONE rc=$rc seconds=$seconds" >> "$status"
date >> "$status"
echo DONE >> "$status"
