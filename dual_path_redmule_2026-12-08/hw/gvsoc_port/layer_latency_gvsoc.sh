#!/usr/bin/env bash
# Same-layer latency in GVSoC: ResNet-8's convolution GEMMs (gen_layer_test.py) in FP16, FP8,
# INT8 and INT4 on tile 0 of a 2 x 2 MAGIA, through the test_jack_gemm program. Keeps the run
# output, then puts the regular test.h (gen_sdk_test.py) back.
#
# usage: gvsoc_port/layer_latency_gvsoc.sh [OUT_DIR]
set -uo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
sdk=${MAGIA_BASE_SDK:-$HOME/thesis/magia-sdk-resnet8}
outdir=${1:-$here/../build/layer_latency}
mkdir -p "$outdir"
th=$sdk/tests/magia/mesh/jack_gemm/include/test.h
# shellcheck disable=SC1090
source ~/thesis/resnet8-env.sh

python "$here/gen_layer_test.py" "$th" || exit 1
NO_GEN=1 bash "$here/run_sdk_test.sh" > "$outdir/gvsoc_run.txt" 2>&1; rc=$?
cp "$here/../build/gvsoc_jack/run.log" "$outdir/gvsoc_run.log"
python "$here/gen_sdk_test.py" "$th" > /dev/null   # back to the regular cases
echo "run_sdk_test exit status: $rc"
exit $rc
