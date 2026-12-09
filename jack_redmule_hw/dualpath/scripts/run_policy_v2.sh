#!/usr/bin/env bash
# One whole-network run, second round (v2): firmware whose MAC code GCC compiles exactly as
# in the in-FMA runs (haq_mac.h launch in its old form; FP16 path only for all16), on the
# same dual-path simulator as round 1.
# usage: run_policy_v2.sh POLICY MODE   (MODE: exact = in-FMA plans, shift = one job per block)
set -o pipefail
policy=${1:?policy} mode=${2:?mode}
win=/mnt/c/Users/17961/Desktop/joy/master_thesis
snap=$HOME/master_thesis/dualpath-snap-20261208-v2
work=$HOME/master_thesis/dualpath-rtl-20261208
case $mode in
    exact) variant=dp2-$policy-s0; outshift=OFF; out=$win/jack_redmule_hw/dualpath/results/v2/network ;;
    shift) variant=dps2-$policy-s0; outshift=ON; out=$win/jack_redmule_hw/dualpath/results/v2/outshift ;;
    *) echo "MODE must be exact or shift" >&2; exit 2 ;;
esac
mkdir -p "$out" "$work/drivers"
status=$out/$variant-status.txt
date > "$status"
run=$snap/jack_redmule_hw/clocked/run_magia_rtl.sh
export JACK_VARIANT=$variant HAQ_POLICY=$policy JACK_SAMPLE=0 JACK_ZFINX=ON HAQ_DUALPATH=ON \
       HAQ_OUTSHIFT=$outshift MAGIA_RTL_FAST_BOOT=1
art=$work/variants/$variant
if ! bash "$run" build-app "$work" > "$work/drivers/$variant-build.out" 2>&1; then
    echo BUILD_FAIL >> "$status"; tail -20 "$work/drivers/$variant-build.out" >> "$status"
    date >> "$status"; echo DONE >> "$status"; exit 1
fi
echo BUILD_OK >> "$status"
grep -E '^set\(HAQ_' "$art/sdk/tests/magia/mesh/resnet8_jack_w4a4/CMakeLists.txt" >> "$status"
grep -E '^/\* node' "$art/sdk/tests/magia/mesh/resnet8_jack_w4a4/resnet8_fixture.h" >> "$status" || true
cp "$art/haq-fixture.json" "$out/$variant.fixture.json"
cat "$art/jack-app.sha256" >> "$status"
start=$(date +%s)
bash "$run" run "$work" > "$work/drivers/$variant-run.out" 2>&1
rc=$?
seconds=$(( $(date +%s) - start ))
{
    echo "# $variant: run rc=$rc seconds=$seconds; MAGIA $(cat "$work/magia-revision.txt") SDK $(cat "$work/sdk-revision.txt")"
    echo "# dual-path RedMulE (dual_path_redmule_2026-12-08), firmware v2 ($mode);"
    echo "# run.log without per-10us progress and tracer lines"
    grep -avE '^\[INFO\] [0-9]+ us elapsed|CORE_TRACER|axi_sim_mem' "$art/run.log"
} > "$out/$variant.log"
grep -aE 'JACK_RTL_INTERVAL|JACK_RESULT' "$art/run.log" >> "$status"
echo "RUN_DONE rc=$rc seconds=$seconds" >> "$status"
date >> "$status"
echo DONE >> "$status"
