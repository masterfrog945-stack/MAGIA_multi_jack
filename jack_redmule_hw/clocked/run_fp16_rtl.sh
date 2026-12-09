#!/usr/bin/env bash
# Build an isolated FP16 MAGIA simulator and replay the same ResNet-8 input.
set -eo pipefail

action=${1:?Usage: bash run_fp16_rtl.sh build WORK_DIR | run WORK_DIR NEW_OUTPUT_DIR [SAMPLE]}
work=$(realpath -m -- "${2:?Choose an isolated WORK_DIR}")
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "${MAGIA_ENV_FILE:-$HOME/master_thesis/env.sh}"
set -u
base=$(realpath -- "${MAGIA_BASE_RTL:-$HOME/master_thesis/MAGIA}")
rtl="$work/MAGIA"
out_build="$work/rtl-build"
sim="$out_build/obj_dir/Vmagia_tb"

if [[ "$work/" == "$base/"* || "$base/" == "$work/"* ]]; then
    echo "WORK_DIR must be separate from $base" >&2
    exit 2
fi

case "$action" in
    build)
        mkdir -p -- "$work"
        mkdir -- "$rtl"
        git -C "$base" rev-parse HEAD > "$work/magia-revision.txt"
        rsync -a --exclude='/verilator/build/' --exclude='/sim/work/' \
            --exclude='/sw/tests/test_*/' --exclude='/sw/tests/resnet-reduced_fp16_spatz/' \
            "$base/" "$rtl/"
        printf '\n%s\n' 'bender_defs += -D PROFILE_SENTINEL' >> "$rtl/bender_common.mk"
        redmule=$(cd -- "$rtl" && realpath -- "$(bender path redmule)")
        [[ "$redmule/" == "$rtl/"* ]]
        test "$(git -C "$redmule" rev-parse HEAD)" = 7fa9fbe8a29e8572810ae12b92c19749045ac860
        git -C "$redmule" show HEAD:rtl/redmule_fma.sv | cmp - "$redmule/rtl/redmule_fma.sv"
        sha256sum "$redmule/rtl/redmule_fma.sv" > "$work/fp16-rtl.sha256"
        make -C "$rtl" verilate core=CV32E40P mesh_dv=1 SPATZ_XDIVSQRT=1 \
            VERILATOR_BUILD_DIR="$out_build" VERILATOR_JOBS="${MAGIA_VERILATOR_JOBS:-12}" \
            VERILATOR_THREADS="${MAGIA_VERILATOR_THREADS:-1}" 2>&1 | tee "$work/rtl-build.log"
        grep -Fxq '+define+PROFILE_SENTINEL' "$out_build/magia.f"
        grep -Fxq '+define+SPATZ_XDIVSQRT=1' "$out_build/magia.f"
        sha256sum "$sim" > "$work/fp16-simulator.sha256"
        ;;
    run)
        out=${3:?Choose a NEW_OUTPUT_DIR for the result}
        test -x "$sim"
        MAGIA_RUN_PLATFORM=verilator MAGIA_RUN_TIMEOUT="${MAGIA_RUN_TIMEOUT:-3600}" \
            MAGIA_RTL_DIR="$rtl" MAGIA_VERILATOR_BIN="$sim" \
            bash "$here/../../resnet8_redmule/run_variant.sh" allconv "$out" "${4:-official}" timing
        ;;
    *)
        echo "Unknown action: $action" >&2
        exit 2
        ;;
esac
