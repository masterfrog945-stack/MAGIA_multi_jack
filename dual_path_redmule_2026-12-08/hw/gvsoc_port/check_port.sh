#!/usr/bin/env bash
# Check the GVSoC port of the Jack-style unit against the bit-exact Python models.
# Cuts the helper functions out of light_redmule_v2.cpp (so the code GVSoC compiles is
# what gets tested), compiles them with a small harness and replays model vectors.
#
# usage: gvsoc_port/check_port.sh [path/to/light_redmule_v2.cpp]
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
src=${1:-$HOME/thesis/magia-sdk-resnet8/gvsoc/pulp/pulp/light_redmule/light_redmule_v2.cpp}
build=$here/../build/gvsoc_port
mkdir -p "$build"

# From the window constant to the end of jack_requant (the line before matmul_jack's comment)
sed -n '/^static constexpr int JACK_FP_WINDOW/,/^\/\/ One N tile of a Z tile/p' "$src" \
  | sed '$d' > "$build/jack_port.inc"
python3 "$here/gen_port_vectors.py" "$build/port_vectors.txt"
g++ -O2 -Wall -Wextra -I"$build" -o "$build/port_test" "$here/port_test.cpp"
"$build/port_test" "$build/port_vectors.txt"
