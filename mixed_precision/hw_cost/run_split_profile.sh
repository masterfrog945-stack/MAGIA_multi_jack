#!/usr/bin/env bash
# Measure where the FP16 allconv convolution time goes, one level below the node profile:
# im2col/pack (Spatz), GEMM (launch + RedMulE + wait) and bias (Spatz).
#
# Same pinned SDK, Deeploy, GVSoC, toolchain and official input as
# resnet8_redmule/run_variant.sh; the work happens in a throwaway clone, nothing in the
# base SDK changes. Run in WSL:
#
#   bash run_split_profile.sh ../results/hw_cost/fp16_split_run
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
redmule=$(cd "$here/../../resnet8_redmule" && pwd)
out=${1:?Usage: bash run_split_profile.sh NEW_OUTPUT_DIR}
source "${MAGIA_ENV_FILE:-/home/joy/master_thesis/env.sh}"
set -u
base=${MAGIA_BASE_SDK:-/home/joy/master_thesis/magia-sdk-resnet8}
pin=20bb60c2be573da5f9bdbba10e80ecdf82d10946
test "$(git -C "$base" rev-parse HEAD)" = "$pin"
test "$(git -C "$base/gvsoc" rev-parse HEAD)" = b64a84056a66164f5a20d8b960dd877c65a0aedf
export PYTHONPATH="$base/deps/Deeploy"
export C_INCLUDE_PATH="${MAGIA_C_HEADERS:-/home/joy/tools/corev-gcc/riscv32-corev-elf/include}"
mkdir -- "$out"
out=$(cd "$out" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/magia-split-XXXXXXXX")
echo "$work" > "$out/workspace.txt"
git clone -q --local --no-hardlinks "$base" "$work/sdk"
cd "$work/sdk"
git checkout -q --detach "$pin"
ln -s "$base/gvsoc" gvsoc
target=resnet-reduced_fp16_spatz
project="tests/spatz_on_magia/deeploy_$target"
kernel=kernels/conv2dgemm/fp16/spatz/src/conv2dgemm_fp16_spatz.c
python deployment/generate_with_spatz.py -t resnet-reduced/fp16/spatz > "$out/generate.log" 2>&1
git apply --check "$redmule/kernel/allconv.patch"
git apply "$redmule/kernel/allconv.patch"
python "$redmule/bind_allconv.py" "$project/src/network.c" > "$out/binding.txt"
python "$here/add_split_timers.py" "$kernel" > "$out/run_redmule_conv_with_timers.c"
{
    git rev-parse HEAD; git -C "$base/gvsoc" rev-parse HEAD
    sha256sum "$redmule/kernel/allconv.patch" "$here/add_split_timers.py" "$kernel"
} > "$out/versions.txt"
make build "test=$target" tiles=2 compiler=GCC_MULTILIB pulp_cores=0 enable_node_profiling=1 > "$out/build.log" 2>&1
status=0
timeout "${MAGIA_RUN_TIMEOUT:-600}" make run "test=$target" platform=gvsoc tiles=2 compiler=GCC_MULTILIB > "$out/run.log" 2>&1 || status=$?
echo "$status" > "$out/run.exit"
grep -F '[CV32] Test completed with 0 mismatches' "$out/run.log"
grep -F '[SPLIT]' "$out/run.log" > "$out/split.txt"
python scripts/prof_report.py "$out/run.log" --agg crit --csv "$out/nodes.csv" > "$out/profile.txt"
echo "split lines: $(wc -l < "$out/split.txt") (expect 36 = 9 convolutions x 4 tiles)"
