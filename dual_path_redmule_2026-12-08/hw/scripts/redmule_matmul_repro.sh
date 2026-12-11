#!/usr/bin/env bash
# Reproduce RedMulE's MATMUL assertion (memory scheduler, Y config FIFO popped while empty)
# on the FP16 path, i.e. without the Jack-style unit.
#
# RedMulE's own MATMUL golden flow does not build (golden-model/FP16/scripts/matmul.py
# writes no y_input.h), so this takes GEMM data from gemm.py and switches the test program
# to MATMUL. The result comparison is then expected to fail (the golden values include Y);
# only whether the simulation hits the assertion matters here.
#
# usage: scripts/redmule_matmul_repro.sh [verilator model binary]
#   default model: redmule/target/sim/verilator/obj_dir/Vredmule_tb_wrap (our build)
set -uo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck disable=SC1090
if [[ -f ~/thesis/env.sh ]]; then source ~/thesis/env.sh; fi
cd "$here/redmule"
export PENV=$PWD/golden-model/venv
model=${1:-$PWD/target/sim/verilator/obj_dir/Vredmule_tb_wrap}
echo "model: $model"
echo "| M | N | K | MATMUL run |"
echo "| --- | --- | --- | --- |"

for s in "32 32 32" "33 32 32" "32 33 32" "32 32 33" "33 33 33" "24 16 16" "17 17 17"; do
  read -r m n k <<< "$s"
  t=mmrepro_FP16_${m}x${n}x${k}
  make golden OP=gemm fp_fmt=FP16 M="$m" N="$n" K="$k" TEST_ID="$t" > /dev/null 2>&1
  sed -i 's/uint8_t gemm_ops = GEMM;/uint8_t gemm_ops = MATMUL; \/* repro *\//' "sw/inc/$t/tensor_dim.h"
  make sw-build TEST_ID="$t" Gcc= PYTHON="$PENV/bin/python" > /dev/null 2>&1
  b=$PWD/sw/build/$t
  out=$(cd "$b" && timeout 300 "$model" +STIM_INSTR="$b/stim_instr.txt" \
        +STIM_DATA="$b/stim_data.txt" +NOTRACE 2>&1 | tr -d '\r')
  if grep -q "empty_read" <<< "$out"; then r="assertion: Y config FIFO popped while empty"
  elif grep -q "TB\] - errors" <<< "$out"; then r="runs to the end"
  else r="no result (timeout?)"; fi
  echo "| $m | $n | $k | $r |"
done
