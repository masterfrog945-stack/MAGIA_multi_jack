#!/usr/bin/env bash
# Run one RedMulE GEMM test in the standalone Verilator testbench.
#
# usage: [OP=gemm|matmul] [DATA=normal|wide|codes|hand] [SEED=1] [CHECKS=1] \
#        [XS=1] [WS=1] [SHIFT=auto] [FORCE_JACK_FMT=] [FORCE_X_SIGNED=] \
#        [OBJ_DIR_NAME=obj_dir] scripts/run_redmule_test.sh [M] [N] [K] [fmt]
#   RedMulE naming: Z(MxK) = Y(MxK) + X(MxN) * W(NxK); N is the reduction dimension.
#   fmt: FP16 (default; RedMulE's own golden model and FMA path) or a packed format of the
#        Jack-style unit: E4M3x2 or E5M2x2 (two FP8 values per 16-bit element, FP16 Y/Z),
#        INT8x2 (two INT8 per element) or INT4x4 (four INT4 per element); the integer
#        formats take an INT16 Y, keep INT32 partial sums and return
#        Z = sat16(floor(acc / 2^SHIFT + 1/2)); XS / WS = 1 for signed X / W, 0 for unsigned;
#        SHIFT=auto picks the smallest shift without clamping.
#        For packed formats N counts values (a multiple of 2, or 4 for INT4x4); RedMulE then
#        sees N/2 (N/4) elements and the golden data come from
#        model/redmule_packed_golden.py. OP applies to both
#        (FP16 uses RedMulE's golden scripts gemm.py / matmul.py). These only apply to
#        packed formats: DATA, SEED, CHECKS (0 skips the exact and NumPy cross-checks, for
#        big sizes) and FORCE_JACK_FMT (negative control: program another jack_fmt code;
#        the test must then fail). DATA=hand is the worked example (1 4 1 E4M3x2).
#   OBJ_DIR_NAME: Verilator model folder in redmule/target/sim/verilator, e.g. a model
#        built with another stall probability (ProbStall=0.25 ObjDirName=obj_dir_ps025).
#   Defaults: M=24 N=16 K=16 fmt=FP16.
#
# Requires: riscv32-unknown-elf-gcc and bender on PATH (on our setup ~/thesis/env.sh adds
# them; it is sourced if present), RedMulE cloned into redmule/ with our patch applied and
# its Verilator model built (`make hw-build target=verilator Bender=bender` in redmule/),
# and the golden-model venv in redmule/golden-model/venv (numpy + CPU torch). See README.md.
set -euo pipefail

M=${1:-24}; N=${2:-16}; K=${3:-16}; FMT=${4:-FP16}
OP=${OP:-gemm}; DATA=${DATA:-normal}; SEED=${SEED:-1}; CHECKS=${CHECKS:-1}
FORCE_JACK_FMT=${FORCE_JACK_FMT:-}; FORCE_X_SIGNED=${FORCE_X_SIGNED:-}
XS=${XS:-1}; WS=${WS:-1}; SHIFT=${SHIFT:-auto}
OBJ_DIR_NAME=${OBJ_DIR_NAME:-obj_dir}   # Verilator model folder (e.g. a build with other ProbStall)
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck disable=SC1090
if [[ -f ~/thesis/env.sh ]]; then source ~/thesis/env.sh; fi
cd "$here/redmule"
export PENV=$PWD/golden-model/venv

case "$FMT" in
  E4M3x2|E5M2x2|INT8x2|INT4x4)
    lanes=${FMT##*x}
    if (( N % lanes )); then echo "N must be a multiple of $lanes for $FMT"; exit 2; fi
    fmt=$(echo "${FMT%x*}" | tr '[:upper:]' '[:lower:]')
    TEST_ID=${OP}_${FMT}_${M}x${N}x${K}_${DATA}_s${SEED}
    extra=()
    if [[ $fmt == int* ]]; then
      TEST_ID+=_x${XS}w${WS}_sh${SHIFT}
      extra+=(--x_signed "$XS" --w_signed "$WS" --shift "$SHIFT")
    fi
    TEST_ID+=${FORCE_JACK_FMT:+_force$FORCE_JACK_FMT}${FORCE_X_SIGNED:+_forcexs$FORCE_X_SIGNED}
    if [[ $CHECKS == 0 ]]; then extra+=(--no_checks); fi
    if [[ -n $FORCE_JACK_FMT ]]; then extra+=(--force_jack_fmt "$FORCE_JACK_FMT"); fi
    if [[ -n $FORCE_X_SIGNED ]]; then extra+=(--force_x_signed "$FORCE_X_SIGNED"); fi
    log=$here/build/redmule_$TEST_ID
    mkdir -p "$log"
    "$PENV/bin/python" "$here/model/redmule_packed_golden.py" --m "$M" --n "$N" --k "$K" \
      --fmt "$fmt" --op "$OP" --data "$DATA" --seed "$SEED" ${extra[@]+"${extra[@]}"} \
      --inc_dir "$PWD/sw/inc/$TEST_ID" > "$log/golden.log" 2>&1 || { cat "$log/golden.log"; exit 1; }
    make sw-build TEST_ID="$TEST_ID" Gcc= PYTHON="$PENV/bin/python" > "$log/sw.log" 2>&1
    timeout 600 make hw-run target=verilator TEST_ID="$TEST_ID" ObjDirName="$OBJ_DIR_NAME" \
      > "$log/run.log" 2>&1 || true
    { grep -E "golden vs|largest" "$log/golden.log" || true; } | sed 's/^/  /'
    ;;
  *)
    args=("OP=$OP" "fp_fmt=$FMT" "M=$M" "N=$N" "K=$K")
    log=$here/build/redmule_${OP}_${FMT}_${M}x${N}x${K}
    mkdir -p "$log"
    make golden "${args[@]}" > "$log/golden.log" 2>&1
    make sw-build "${args[@]}" Gcc= PYTHON="$PENV/bin/python" > "$log/sw.log" 2>&1
    timeout 600 make hw-run target=verilator "${args[@]}" ObjDirName="$OBJ_DIR_NAME" \
      > "$log/run.log" 2>&1 || true
    ;;
esac

tr -d '\r' < "$log/run.log" | grep -E "hwpe cycles|\[TB\] - (Success|errors)" | sed 's/^/  /'
grep -q "\[TB\] - Success!" "$log/run.log"
