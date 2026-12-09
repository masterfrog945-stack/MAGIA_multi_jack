#!/usr/bin/env bash
# One whole-network ResNet-8 run on the clocked MAGIA RTL with the dual-path RedMulE, one
# RedMulE job per block (HAQ_OUTSHIFT): the output stage returns sat16(floor(acc/2^s + 1/2))
# and the firmware scales it back by 2^s. Same simulator and flags as run_policy.sh (sample 0,
# Zfinx, fast boot); sources from the -shift snapshot (launch_outshift_runs.sh).
# usage: run_policy_outshift.sh POLICY   (all4, all8 or ten digits such as 8444484448)
set -o pipefail
policy=${1:?policy}
win=/mnt/c/Users/17961/Desktop/joy/master_thesis
snap=$HOME/master_thesis/dualpath-snap-20261208-shift
work=$HOME/master_thesis/dualpath-rtl-20261208
variant=dps-$policy-s0
out=$win/jack_redmule_hw/dualpath/results/outshift/network
mkdir -p "$out" "$work/drivers"
status=$out/$variant-status.txt
date > "$status"
run=$snap/jack_redmule_hw/clocked/run_magia_rtl.sh
export JACK_VARIANT=$variant HAQ_POLICY=$policy JACK_SAMPLE=0 JACK_ZFINX=ON HAQ_DUALPATH=ON \
       HAQ_OUTSHIFT=ON MAGIA_RTL_FAST_BOOT=1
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
    echo "# dual-path RedMulE (dual_path_redmule_2026-12-08), one job per block with output shift;"
    echo "# run.log without per-10us progress and tracer lines"
    grep -avE '^\[INFO\] [0-9]+ us elapsed|CORE_TRACER|axi_sim_mem' "$art/run.log"
} > "$out/$variant.log"
grep -aE 'JACK_RTL_INTERVAL|JACK_RESULT' "$art/run.log" >> "$status"
echo "RUN_DONE rc=$rc seconds=$seconds" >> "$status"
date >> "$status"
echo DONE >> "$status"
