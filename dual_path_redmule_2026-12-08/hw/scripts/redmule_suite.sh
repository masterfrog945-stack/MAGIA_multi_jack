#!/usr/bin/env bash
# Regression of the dual-path RedMulE (FP16 FMA + Jack-style unit) in the Verilator testbench.
#
#   FP16:   shapes from RedMulE's own regression list (scripts/regression.yml), FP16 FMA path.
#   FP8:    the same shapes with two FP8 values per element (N doubled), E4M3 and E5M2,
#           three data sets (normal, wide, codes).
#   INT8:   the same shapes with two INT8 values per element (N doubled); INT4: four INT4 per
#           element (N x 4). All four signedness combinations, normal and full-range data,
#           automatic output shift, plus runs with shift 0 so that outputs clamp.
#   negative controls: the hardware is told the wrong format or signedness; these must FAIL.
#   MATMUL only at 24 x 32 x 16: in this RedMulE revision (7fa9fbe8) MATMUL hits an assertion
#   in the memory scheduler at most sizes, on the FP16 path too and in the unmodified RTL
#   (scripts/redmule_matmul_repro.sh).
#   OBJ_DIR_NAME selects the Verilator model folder, e.g. one built with another ProbStall:
#     (in redmule/) make hw-build target=verilator Bender=bender ProbStall=0.25 \
#                     ObjDirName=obj_dir_ps025
#
# usage: scripts/redmule_suite.sh [quick]      (quick: skip the 128 x 128 sizes)
# Prints a Markdown table; exits non-zero if any run ends differently from what is expected.
set -uo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
run=$here/scripts/run_redmule_test.sh
quick=${1:-}
unexpected=0

echo "Verilator model: redmule/target/sim/verilator/${OBJ_DIR_NAME:-obj_dir}"
echo
echo "| Path | Format | Op | M | N | K | Data | MACs | Cycles | Expected | Result |"
echo "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"

# case EXPECT FMT M N K [VAR=value ...]
case_() {
  local expect=$1 fmt=$2 m=$3 n=$4 k=$5; shift 5
  local out rc cycles result path op data xs=1 ws=1 sh sums clamped
  out=$(env "$@" bash "$run" "$m" "$n" "$k" "$fmt" 2>&1); rc=$?
  cycles=$(sed -n 's/.*hwpe cycles = \([0-9]*\).*/\1/p' <<< "$out" | head -1)
  if [[ $rc == 0 ]]; then result=PASS; else result=FAIL; fi
  if [[ $result != "$expect" ]]; then
    unexpected=$((unexpected + 1)); result="$result (unexpected)"
    echo "$out" | sed 's/^/    /' >&2
  fi
  path=FMA; op=gemm; data=-
  if [[ $fmt != FP16 ]]; then
    path=Jack; data=normal
    for kv in "$@"; do
      case $kv in
        OP=*) op=${kv#OP=};;
        DATA=*) data=${kv#DATA=};;
        XS=*) xs=${kv#XS=};;
        WS=*) ws=${kv#WS=};;
        FORCE_JACK_FMT=*) path="Jack, jack_fmt forced to ${kv#FORCE_JACK_FMT=}";;
        FORCE_X_SIGNED=*) path="Jack, X signedness forced to ${kv#FORCE_X_SIGNED=}";;
      esac
    done
  fi
  if [[ $fmt == INT* ]]; then
    sh=$(sed -n 's/.*; shift \([0-9]*\);.*/\1/p' <<< "$out" | head -1)
    sums=$(sed -n 's/.*(\([0-9]*\) bits with sign).*/\1/p' <<< "$out" | head -1)
    clamped=$(sed -n 's/.*; \([0-9]*\) of [0-9]* outputs clamped.*/\1/p' <<< "$out" | head -1)
    data="$data; X $([[ $xs == 1 ]] && echo s || echo u), W $([[ $ws == 1 ]] && echo s || echo u)"
    data="$data; sums ${sums:-?} bits; shift ${sh:-?}; ${clamped:-?} clamped"
  fi
  echo "| $path | $fmt | $op | $m | $n | $k | $data | $((m * n * k)) | ${cycles:--} | $expect | $result |"
}

# FP16 FMA path: shapes from RedMulE's regression list
for s in "1 1 1" "1 16 1" "2 24 8" "4 32 4" "12 16 16" "12 30 15" "16 16 13" "16 32 33" \
         "17 17 17" "24 16 16" "24 20 32" "32 48 25" "33 33 33" "48 48 48"; do
  case_ PASS FP16 $s
done
[[ $quick == quick ]] || case_ PASS FP16 128 128 128

# Jack path, packed FP8: the same shapes with N doubled (N counts FP8 values)
i=0
for s in "1 2 1" "1 32 1" "2 48 8" "4 64 4" "12 32 16" "12 60 15" "16 32 13" "16 64 33" \
         "17 34 17" "24 32 16" "24 40 32" "32 96 25" "33 66 33" "48 96 48"; do
  fmts=(E4M3x2 E5M2x2); data=(normal wide codes)
  case_ PASS ${fmts[$((i % 2))]} $s DATA=${data[$((i % 3))]}
  case_ PASS ${fmts[$(((i + 1) % 2))]} $s DATA=${data[$(((i + 1) % 3))]} SEED=2
  i=$((i + 1))
done
case_ PASS E4M3x2 24 32 16 OP=matmul
case_ PASS E5M2x2 24 32 16 OP=matmul DATA=wide
case_ PASS E4M3x2 1 4 1 DATA=hand
[[ $quick == quick ]] || case_ PASS E4M3x2 128 256 128 CHECKS=0

# Jack path, packed INT8 (N doubled) and INT4 (N x 4): the same shapes, every signedness
i=0
for s in "1 1 1" "1 16 1" "2 24 8" "4 32 4" "12 16 16" "12 30 15" "16 16 13" "16 32 33" \
         "17 17 17" "24 16 16" "24 20 32" "32 48 25" "33 33 33" "48 48 48"; do
  read -r m n k <<< "$s"
  sgn=("XS=1 WS=1" "XS=0 WS=1" "XS=1 WS=0" "XS=0 WS=0"); data=(normal codes)
  # shellcheck disable=SC2086
  case_ PASS INT8x2 "$m" $((2 * n)) "$k" ${sgn[$((i % 4))]} DATA=${data[$((i % 2))]}
  # shellcheck disable=SC2086
  case_ PASS INT4x4 "$m" $((4 * n)) "$k" ${sgn[$(((i + 1) % 4))]} DATA=${data[$(((i + 1) % 2))]} SEED=2
  i=$((i + 1))
done
case_ PASS INT8x2 24 96 16 DATA=codes SHIFT=0          # outputs clamp to INT16
case_ PASS INT4x4 24 192 16 DATA=codes XS=0 SHIFT=0    # outputs clamp to INT16
case_ PASS INT8x2 24 64 32 DATA=codes XS=0 SHIFT=9
case_ PASS INT8x2 24 32 16 OP=matmul DATA=codes
case_ PASS INT4x4 24 64 16 OP=matmul XS=0
case_ PASS INT8x2 1 4 1 DATA=hand
[[ $quick == quick ]] || case_ PASS INT8x2 128 256 128 DATA=codes CHECKS=0

# Negative controls: the test must notice a wrong format or signedness
case_ FAIL E4M3x2 24 32 16 FORCE_JACK_FMT=0
case_ FAIL E4M3x2 24 32 16 FORCE_JACK_FMT=2
case_ FAIL E5M2x2 24 32 16 FORCE_JACK_FMT=1
case_ FAIL INT8x2 24 32 16 DATA=codes FORCE_JACK_FMT=0
case_ FAIL INT8x2 24 32 16 DATA=codes FORCE_JACK_FMT=4
case_ FAIL INT4x4 24 64 16 DATA=codes FORCE_JACK_FMT=3
case_ FAIL INT8x2 24 32 16 DATA=codes FORCE_X_SIGNED=0

echo
echo "unexpected results: $unexpected"
exit $((unexpected > 0))
