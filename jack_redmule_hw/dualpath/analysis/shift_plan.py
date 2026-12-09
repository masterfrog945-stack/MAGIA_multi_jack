"""Exact launch plan (INT16-safe chunks/planes, shift 0) vs. one job per block with the
dual-path output stage z = sat16(floor(acc/2^s + 1/2)), s the smallest shift that cannot
saturate for any input (worst case from the actual weights, full-width activation codes)."""
import json, sys
from pathlib import Path
snap = Path(sys.argv[1])
sys.path.insert(0, str(snap / "jack_redmule_hw/clocked"))
sys.path.insert(0, str(snap / "resnet8_redmule/haq"))
import blas_threads  # noqa
import numpy as np
from generate_haq_fixture import plan_launches
from quant import MAC_NODES, QuantEvaluator

ev = QuantEvaluator()
rows = []
for bits in (4, 8):
    model = ev.model_for([bits] * len(MAC_NODES))
    for index in MAC_NODES:
        w = model.weights[index]["q"].astype(np.int64)
        plane_bits, ends = plan_launches(w, bits)
        top = (1 << bits) - 1
        hi = int(np.maximum(w, 0).sum(axis=1).max()) * top
        lo = int(np.minimum(w, 0).sum(axis=1).min()) * top
        s = 0
        while (hi + (1 << s >> 1)) >> s > 32767 or (lo + (1 << s >> 1)) >> s < -32768:
            s += 1
        rows.append(dict(node=index, bits=bits, depth=w.shape[1], exact_jobs=bits // plane_bits * len(ends),
                         plane_bits=plane_bits, chunks=len(ends), bound_hi=hi, bound_lo=lo, shift=s))
        print(rows[-1])
Path(sys.argv[2]).write_text(json.dumps(rows, indent=1))
