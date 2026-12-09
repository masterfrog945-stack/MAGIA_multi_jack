"""test.h with the ResNet-8 convolution GEMMs of gen_layer_test.py, one format per program.

The RTL loader of the SDK (scripts/s19tomem.rs) keeps only the data at 0xCC010000 to
0xCC070000 (384 KB; it drops the rest without a warning), and the 32 cases of
gen_layer_test.py need about 1 MB, so each format gets its own program, and FP16 (394 KB of
data and strings) is split in two with the optional FIRST:END range of layers. Shapes,
data kinds, signedness and the golden models are those of gen_layer_test.py and
gen_sdk_test.py (Huihang Li, dual_path_redmule_2026-12-08/hw/gvsoc_port).

usage: python3 gen_layer_test_fmt.py HW_DIR {fp16,e4m3,int8,int4} OUT_TEST_H [FIRST:END]
"""
import sys
from pathlib import Path

hw, fmt_name, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
first, end = map(int, (sys.argv[4] if len(sys.argv) > 4 else "0:8").split(":"))
sys.path.insert(0, str(hw / "gvsoc_port"))
import gen_layer_test as layers  # noqa: E402
import gen_sdk_test as base  # noqa: E402

fmt = dict(layers.FORMATS)[fmt_name]
base.CASES = [(f"L{node} {fmt_name} {m}x{k}x{n}", fmt, m, k, n, "normal",
               int(fmt >= 3), int(fmt >= 3), None)
              for node, m, k, n in layers.LAYERS[first:end]]
sys.argv = [sys.argv[0], out]
base.main()
