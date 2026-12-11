#!/usr/bin/env bash
# Same-layer latency in the RTL: the per-tile GEMM of each of ResNet-8's convolutions runs in
# FP16, FP8 E4M3 (two values per 16-bit element), INT8 (two) and INT4 (four) in RedMulE's
# Verilator testbench, by default without memory stalls (obj_dir_ps00). Every run still checks
# all outputs bit for bit against the golden models.
#
# Shapes: estimate/int8_estimate.txt, MAGIA naming M x K x N = output channels x reduction x
# output columns of one tile's GEMM (node 6 has the same shape as node 3 and is not rerun).
#
# usage: scripts/layer_latency_rtl.sh [OUT.csv]
set -uo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:-$here/build/layer_latency/rtl.csv}
mkdir -p "$(dirname "$out")"
export OBJ_DIR_NAME=${OBJ_DIR_NAME:-obj_dir_ps00}

layers=("0 16 32 256" "3 16 144 256" "10 32 16 64" "11 32 144 64"
        "14 32 288 64" "18 64 32 16" "19 64 288 16" "22 64 576 16")

echo "node,M,K,N,format,elements,cycles,result" > "$out"
for l in "${layers[@]}"; do
  read -r node m k n <<< "$l"
  for fmt in FP16 E4M3x2 INT8x2 INT4x4; do
    lanes=1
    [[ $fmt == *x* ]] && lanes=${fmt##*x}
    # Testbench naming: M rows of X, N = reduction (counted in values), K = columns.
    log=$(bash "$here/scripts/run_redmule_test.sh" "$m" "$k" "$n" "$fmt" 2>&1); rc=$?
    cycles=$(sed -n 's/.*hwpe cycles = \([0-9]*\).*/\1/p' <<< "$log" | head -1)
    result=PASS
    if [[ $rc != 0 ]]; then result=FAIL; echo "$log" | tail -15 >&2; fi
    echo "$node,$m,$k,$n,$fmt,$(( k / lanes )),${cycles:-?},$result" | tee -a "$out"
  done
done
