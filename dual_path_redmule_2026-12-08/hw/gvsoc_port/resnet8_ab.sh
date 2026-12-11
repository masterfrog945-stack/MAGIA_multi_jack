#!/usr/bin/env bash
# A/B check: the ResNet-8 FP16 allconv baseline on GVSoC, once with the original RedMulE
# model and once with the extended one (packed formats), on this machine with the same
# toolchain. FP16 jobs never enter the new code, so both runs must give the same cycles,
# the same per-node profile and the same outputs.
#
# usage: gvsoc_port/resnet8_ab.sh        (about 10 to 20 minutes)
set -uo pipefail
sdk=${MAGIA_BASE_SDK:-$HOME/thesis/magia-sdk-resnet8}
headers=${MAGIA_C_HEADERS:-$HOME/tools/corev-gcc/riscv64-unknown-elf/include}
model=$sdk/gvsoc/pulp/pulp/light_redmule/light_redmule_v2.cpp
out=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/build/resnet8_ab
rm -rf "$out" && mkdir -p "$out"
cp "$model" "$out/light_redmule_v2.extended.cpp"
# Whatever happens, leave the extended model in place (rebuilt at the end).
trap 'cp "$out/light_redmule_v2.extended.cpp" "$model"' EXIT

build() {
  (source ~/thesis/resnet8-env.sh && cd "$sdk/gvsoc" &&
   make build TARGETS="magia_v4:n_tiles_x=2,n_tiles_y=2,nb_pulp_cores=8") > "$out/gvsoc_build_$1.log" 2>&1
}
run() {
  MAGIA_ENV_FILE=~/thesis/resnet8-env.sh MAGIA_BASE_SDK=$sdk MAGIA_C_HEADERS=$headers \
    bash ~/thesis/resnet8_redmule/run_variant.sh allconv "$out/$1" official timing > "$out/run_$1.log" 2>&1
  echo "$1: run_variant exit status $?"
}

git -C "$sdk/gvsoc/pulp" checkout -- pulp/light_redmule/light_redmule_v2.cpp   # original model
build orig && run orig
cp "$out/light_redmule_v2.extended.cpp" "$model"
build extended && run extended

for v in orig extended; do
  echo "== $v"
  grep -h "Run completed in\|Test completed" "$out/$v/baseline.log" 2>/dev/null
done
if cmp -s "$out/orig/nodes.csv" "$out/extended/nodes.csv"; then
  echo "per-node profile: identical"
else
  echo "per-node profile: DIFFERENT"
fi
diff <(grep -h "Run completed in" "$out/orig/baseline.log") \
     <(grep -h "Run completed in" "$out/extended/baseline.log") > /dev/null && echo "network cycles: identical"
