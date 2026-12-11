#!/usr/bin/env bash
# Regenerate RedMulE's SystemVerilog register file from rtl/ctrl/redmule_regif.rdl.
#
# This is the SystemVerilog half of redmule/rtl/ctrl/gen_regif.sh, run through uvx with
# PeakRDL-regblock 1.3.1. On the unmodified RDL it reproduces the committed
# redmule_regif.sv and redmule_regif_pkg.sv byte for byte (checked on 2026-11-30).
# The C header half is left out on purpose: regenerating sw/hwpe_ctrl_target.h also
# rewrites registers we did not touch (the committed header is older than the RDL), so the
# defines of our one new field (mcnfig1.jack_fmt) were added to that header by hand.
#
# usage: scripts/regen_redmule_regif.sh     (needs uv: https://docs.astral.sh/uv/)
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$here/redmule/rtl/ctrl"
UVX=${UVX:-$(command -v uvx || echo ~/.local/bin/uvx)}

mkdir -p regif
"$UVX" --quiet --from peakrdl-cli --with peakrdl-regblock==1.3.1 peakrdl regblock \
  redmule_regif.rdl -o regif/ --cpuif passthrough --default-reset arst_n --hwif-report \
  --addr-width 32
rm -f regif/redmule_regif_hwif.rpt

# Same post-processing as gen_regif.sh: packed structs and the SPDX header.
sed -E 's/typedef[[:space:]]+struct([[:space:]])/typedef struct packed\1/g' \
  regif/redmule_regif_pkg.sv > regif/redmule_regif_pkg.sv.tmp
mv regif/redmule_regif_pkg.sv.tmp regif/redmule_regif_pkg.sv
HEADER='// Copyright 2025 ETH Zurich and University of Bologna.
// Solderpad Hardware License, Version 0.51, see LICENSE for details.
// SPDX-License-Identifier: SHL-0.51'
for f in regif/redmule_regif.sv regif/redmule_regif_pkg.sv; do
  printf '%s\n' "$HEADER" | cat - "$f" > "$f.tmp" && mv "$f.tmp" "$f"
done
echo "regenerated $(pwd)/regif/redmule_regif.sv and redmule_regif_pkg.sv"
