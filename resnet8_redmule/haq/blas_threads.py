"""Pin the BLAS thread count before NumPy loads. Import this first.

W8A8 activation ranges are calibrated from an FP32 forward pass. OpenBLAS splits
each GEMM by thread count, so the FP32 sums, and through them a few activation
scales, change in the last bits with the thread count (on 10,000 test images,
12 threads gave 8727 correct for all-W8A8, the other counts 8728). 24 threads is
the default on the 24-core machine that generated the RTL fixtures, the exhaustive
table and the reported results, so every artifact uses the same calibration.
"""
import os
import sys

BLAS_THREADS = "24"
if "numpy" in sys.modules and os.environ.get("OPENBLAS_NUM_THREADS") != BLAS_THREADS:
    raise RuntimeError("Import blas_threads before NumPy so the calibration is reproducible")
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = BLAS_THREADS
