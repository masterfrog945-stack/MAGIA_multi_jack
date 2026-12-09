#!/usr/bin/env bash
# Build and run the Jack ResNet-8 app on the real MAGIA RTL with Verilator.
set -eo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: bash $0 <prepare|build-rtl|build-app|run> WORK_DIR" >&2
    exit 2
fi

action=$1
clocked=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "${MAGIA_ENV_FILE:-$HOME/master_thesis/env.sh}"
set -u

magia_base=$(realpath -- "${MAGIA_BASE_RTL:-$HOME/master_thesis/MAGIA}")
sdk_base=$(realpath -- "${MAGIA_BASE_SDK:-$HOME/master_thesis/magia-sdk-resnet8}")
work=$(realpath -m -- "$2")
for base in "$magia_base" "$sdk_base"; do
    if [[ "$work/" == "$base/"* || "$base/" == "$work/"* ]]; then
        echo "WORK_DIR must be separate from $base" >&2
        exit 2
    fi
done
rtl="$work/MAGIA"
sdk="$work/sdk"
rtl_build="$work/rtl-build"
target=resnet8_jack_w4a4
sim="$rtl_build/obj_dir/Vmagia_tb"
artifacts="$work"
if [[ -n "${JACK_VARIANT:-}" ]]; then
    if [[ ! "$JACK_VARIANT" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
        echo "JACK_VARIANT must start with a letter or number and use letters, numbers, - or _." >&2
        exit 2
    fi
    artifacts="$work/variants/$JACK_VARIANT"
    sdk="$artifacts/sdk"
fi
app="$sdk/tests/magia/mesh/$target"
export C_INCLUDE_PATH="${MAGIA_C_HEADERS:-$HOME/tools/corev-gcc/riscv32-corev-elf/include}"

case "$action" in
prepare)
    if [[ "$artifacts" != "$work" || -e "$rtl" || -e "$sdk" ]]; then
        echo "Existing build sources in $work. Use a new directory for prepare." >&2
        exit 2
    fi
    mkdir -p -- "$work" "$rtl"
    git -C "$magia_base" rev-parse HEAD > "$work/magia-revision.txt"
    test "$(git -C "$sdk_base" rev-parse HEAD)" = 20bb60c2be573da5f9bdbba10e80ecdf82d10946
    # Copy the current source configuration and the populated Bender cache.
    # Avoid linking files that will be replaced in the isolated checkout.
    rsync -a --exclude='/verilator/build/' --exclude='/sim/work/' \
        --exclude='/sw/tests/test_*/' "$magia_base/" "$rtl/"
    git clone --quiet --local --no-hardlinks "$sdk_base" "$sdk"
    git -C "$sdk" rev-parse HEAD > "$work/sdk-revision.txt"
    ;;
build-rtl)
    test -d "$rtl/.bender"
    redmule=$(cd -- "$rtl" && realpath -- "$(bender path redmule)")
    if [[ "$redmule/" != "$rtl/"* ]]; then
        echo "Refusing to patch RedMulE outside the isolated RTL tree: $redmule" >&2
        exit 2
    fi
    test "$(git -C "$redmule" rev-parse HEAD)" = 7fa9fbe8a29e8572810ae12b92c19749045ac860
    unit=jack_int_unit
    case "${JACK_RTL_MODE:-w4a4}" in
    mixed)
        python -B "$clocked/../mixed/install.py" "$redmule"
        ;;
    dualpath)
        # Dual-path compute element (FP16 FMA + Jack-style unit, INT32 partial sums):
        # the 2026-12-08 snapshot's patch against RedMulE 7fa9fbe8, with its one copy
        # of jack_unit.sv placed inside the RedMulE tree instead of ../rtl.
        hw=$(realpath -- "${DUALPATH_HW:-$clocked/../../dual_path_redmule_2026-12-08/hw}")
        unit=jack_unit
        if ! grep -q jack_fmt "$redmule/rtl/redmule_pkg.sv"; then
            if grep -q integer_mode "$redmule/rtl/redmule_pkg.sv"; then
                echo "Use a separate work directory for the dual-path build." >&2
                exit 2
            fi
            git -C "$redmule" apply "$hw/redmule_patch/0001-dual-path-jack-unit.patch"
        fi
        cp -- "$hw/rtl/jack_unit.sv" "$redmule/rtl/"
        sed -i 's#- \.\./rtl/jack_unit\.sv#- rtl/jack_unit.sv#' "$redmule/Bender.yml"
        sha256sum "$hw/redmule_patch/0001-dual-path-jack-unit.patch" "$hw/rtl/jack_unit.sv" \
            > "$work/dualpath-sources.sha256"
        ;;
    w4a4)
        if grep -q integer_mode_i "$redmule/rtl/redmule_fma.sv"; then
            echo "Use a separate work directory for the W4A4-only build." >&2
            exit 2
        fi
        cp -- "$clocked/../rtl/jack_int_unit.sv" "$redmule/rtl/"
        cp -- "$clocked/rtl/redmule_fma.sv" "$redmule/rtl/"
        if ! grep -q 'rtl/jack_int_unit.sv' "$redmule/Bender.yml"; then
            sed -i '/- rtl\/redmule_fma\.sv/i\    - rtl/jack_int_unit.sv' "$redmule/Bender.yml"
        fi
        ;;
    *) echo "Invalid JACK_RTL_MODE (use mixed, dualpath or w4a4)." >&2; exit 2 ;;
    esac
    grep -q "^ *- rtl/$unit.sv" "$redmule/Bender.yml"
    python -B "$clocked/install_timing_monitor.py" "$rtl"
    python -B "$clocked/bound_tracer_queue.py" "$rtl"
    if [[ "${JACK_REDMULE_MONITOR:-0}" == 1 ]]; then
        python -B "$clocked/install_redmule_monitor.py" "$rtl"
    fi
    sha256sum "$redmule/rtl/"{$unit,redmule_fma}.sv > "$work/jack-rtl.sha256"
    make -C "$rtl" verilate core=CV32E40P mesh_dv=1 \
        VERILATOR_BUILD_DIR="$rtl_build" VERILATOR_JOBS="${MAGIA_VERILATOR_JOBS:-12}" \
        VERILATOR_THREADS="${MAGIA_VERILATOR_THREADS:-1}" 2>&1 | tee "$work/rtl-build.log"
    grep -F "$redmule/rtl/$unit.sv" "$rtl_build/magia.f"
    sha256sum "$sim" > "$work/jack-simulator.sha256"
    ;;
build-app)
    if [[ "$artifacts" != "$work" && ! -d "$sdk" ]]; then
        mkdir -p -- "$artifacts"
        git clone --quiet --local --no-hardlinks "$sdk_base" "$sdk"
        test "$(git -C "$sdk" rev-parse HEAD)" = 20bb60c2be573da5f9bdbba10e80ecdf82d10946
    fi
    test -d "$sdk/tests/magia/mesh"
    mkdir -p -- "$app"
    cp -- "$clocked/target/main.c" "$app/"
    # HAQ_POLICY selects the per-layer W4A4/W8A8 firmware for the mixed RedMulE:
    # a policy JSON, all4, all8 or ten digits such as 8888888448.
    # HAQ_FP16 builds the FP16 path, for the all-FP16 policy only: integer policies leave
    # it out, so that their MAC code is compiled as in the in-FMA integer runs.
    HAQ_FP16=OFF
    if [[ -n "${HAQ_POLICY:-}" ]]; then
        cp -- "$clocked/target/haq_mac.h" "$app/"
        HAQ_MIXED=ON
        [[ "$HAQ_POLICY" == all16 ]] && HAQ_FP16=ON
    else
        rm -f -- "$app/haq_mac.h"
        HAQ_MIXED=OFF
    fi
    {
        for option in JACK_DIAGNOSTICS JACK_ZFINX HAQ_MIXED HAQ_DUALPATH HAQ_OUTSHIFT HAQ_FP16 HAQ_PACKWORD HAQ_HWC HAQ_SELFTEST; do
            value=${!option:-OFF}
            case "$value" in
                ON|OFF) printf 'set(%s %s CACHE BOOL "" FORCE)\n' "$option" "$value" ;;
                *) echo "$option must be ON or OFF" >&2; exit 2 ;;
            esac
        done
        cat "$clocked/target/CMakeLists.txt"
    } > "$app/CMakeLists.txt"
    if ! grep -Fxq "add_subdirectory($target)" "$sdk/tests/magia/mesh/CMakeLists.txt"; then
        printf '\nadd_subdirectory(%s)\n' "$target" >> "$sdk/tests/magia/mesh/CMakeLists.txt"
    fi
    if [[ "$HAQ_MIXED" == ON ]]; then
        shift_option=()
        if [[ "${HAQ_OUTSHIFT:-OFF}" == ON ]]; then
            shift_option=(--out-shift)
        fi
        if [[ "${HAQ_HWC:-OFF}" == ON ]]; then
            shift_option+=(--hwc)
        fi
        python -B "$clocked/generate_haq_fixture.py" "$app/resnet8_fixture.h" \
            --policy "$HAQ_POLICY" --sample "${JACK_SAMPLE:-official}" "${shift_option[@]}" \
            | tee "$artifacts/haq-fixture.log"
        cp -- "$app/resnet8_fixture.json" "$artifacts/haq-fixture.json"
    else
        python -B "$clocked/generate_resnet8_fixture.py" "$app/resnet8_fixture.h" \
            --sample "${JACK_SAMPLE:-official}"
    fi
    if [[ "${MAGIA_RTL_FAST_BOOT:-0}" == 1 ]]; then
        python -B "$clocked/prepare_fast_boot.py" "$sdk"
    fi
    make -C "$sdk" build "test=$target" tiles=2 compiler=GCC_MULTILIB pulp_cores=0 \
        2>&1 | tee "$artifacts/app-build.log"
    if [[ "${MAGIA_RTL_FAST_BOOT:-0}" == 1 ]]; then
        riscv64-unknown-elf-readelf -SW "$sdk/build/bin/$target" \
            | grep -E '[[:space:]]\.bss[[:space:]]+PROGBITS'
    fi
    sha256sum "$app/"{main.c,CMakeLists.txt,resnet8_fixture.h} "$sdk/build/bin/$target" \
        > "$artifacts/jack-app.sha256"
    if [[ "$HAQ_MIXED" == ON ]]; then
        sha256sum "$app/haq_mac.h" >> "$artifacts/jack-app.sha256"
    fi
    ;;
run)
    test -x "$sim"
    test -f "$sdk/build/bin/$target"
    make -C "$sdk" run "test=$target" platform=verilator tiles=2 compiler=GCC_MULTILIB \
        pulp_cores=0 MAGIA_RTL_DIR="$rtl" MAGIA_VERILATOR_BIN="$sim" \
        BUILD_DIR="$artifacts/run" BUILD_DIR_ABS="$artifacts/run" 2>&1 | tee "$artifacts/run.log"
    grep -E 'JACK_RESULT .*status=PASS' "$artifacts/run.log"
    grep -E 'JACK_RTL_INTERVAL tile=0 cycles=[1-9][0-9]*' "$artifacts/run.log" | tee "$artifacts/jack-cycles.txt"
    ;;
*)
    echo "Unknown action: $action" >&2
    exit 2
    ;;
esac
