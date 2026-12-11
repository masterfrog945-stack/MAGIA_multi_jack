#!/usr/bin/env bash
# Build and run the MAGIA SDK test test_jack_gemm on GVSoC (magia_v4, 2x2 tiles) and
# print each case's result and RedMulE cycles (from the RedMulE trace).
#
# Needs: GVSoC rebuilt with the extended light_redmule_v2.cpp, the test in
# $SDK/tests/magia/mesh/jack_gemm (registered in tests/magia/mesh/CMakeLists.txt).
# usage: gvsoc_port/run_sdk_test.sh
set -uo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
sdk=${MAGIA_BASE_SDK:-$HOME/thesis/magia-sdk-resnet8}
log=$here/../build/gvsoc_jack
mkdir -p "$log"
# shellcheck disable=SC1090
source ~/thesis/resnet8-env.sh
cd "$sdk" || exit 2
export PYTHONPATH=$sdk/deps/Deeploy

# NO_GEN=1 keeps an existing test.h (e.g. one edited by hand for a negative control)
if [[ ${NO_GEN:-0} != 1 ]]; then
  python "$here/gen_sdk_test.py" tests/magia/mesh/jack_gemm/include/test.h || exit 1
fi
make build test=test_jack_gemm tiles=2 compiler=GCC_MULTILIB pulp_cores=0 > "$log/build.log" 2>&1 \
  || { tail -20 "$log/build.log"; exit 1; }
timeout 600 make run test=test_jack_gemm platform=gvsoc tiles=2 compiler=GCC_MULTILIB \
  'GVRUN_ARGS=$(GVRUN_COMMON_ARGS) --trace-level=debug --trace=tile-0-redmule/trace run' \
  > "$log/run.log" 2>&1
echo "make run exit status: $?"

grep -a "\[jack\]" "$log/run.log"
echo "RedMulE jobs (tile 0), from the trace:"
grep -a "Finished :" "$log/run.log" | sed -n 's/.*(\([0-9]*\) cyc).*M-N-K = \([0-9-]*\).*/  M-N-K (elements) \2: \1 cycles/p'
grep -aq "\[jack\] total: 0 errors" "$log/run.log"
