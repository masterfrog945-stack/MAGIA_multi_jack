"""Add sub-phase cycle stamps to the allconv RedMulE convolution (FP16 measurement run only).

    python add_split_timers.py kernels/conv2dgemm/fp16/spatz/src/conv2dgemm_fp16_spatz.c

Applied by run_split_profile.sh to a throwaway clone of the pinned SDK, after
resnet8_redmule/kernel/allconv.patch. Inside run_redmule_conv() it stamps
perf_get_cycles() around the three steps of the compute phase and prints one line
per convolution and tile:

    [SPLIT] tile=T M=.. K=.. N=.. pack=.. gemm=.. bias=..

pack = Spatz task: im2col into B (K padded to 16) and Y zeroed
gemm = redmule_init + job submission + RedMulE execution + wait for its event
bias = Spatz task: bias added to Y
The printf sits after the last stamp, so it is not inside any measured step.
"""
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
src = path.read_text()
start = src.index("static int run_redmule_conv(")
end = src.index("\n}\n", start) + 3
fn = src[start:end]
orig = fn

fn = fn.replace("{\n", "{\n    uint32_t _sp_t0 = perf_get_cycles();\n", 1)
fn = fn.replace("int ret = offload_spatz_task((void *)params);",
                "int ret = offload_spatz_task((void *)params);\n    uint32_t _sp_t1 = perf_get_cycles();", 1)
fn = fn.replace("    params->stage = CONV2DGEMM_ADD_BIAS;",
                "    uint32_t _sp_t2 = perf_get_cycles();\n    params->stage = CONV2DGEMM_ADD_BIAS;", 1)
tail = ("    ret = offload_spatz_task((void *)params);\n"
        "    uint32_t _sp_t3 = perf_get_cycles();\n"
        "    printf(\"[SPLIT] tile=%u M=%u K=%u N=%u pack=%u gemm=%u bias=%u\\n\", (unsigned)HID,\n"
        "           (unsigned)params->M, (unsigned)params->redmule_k, (unsigned)params->N,\n"
        "           _sp_t1 - _sp_t0, _sp_t2 - _sp_t1, _sp_t3 - _sp_t2);\n"
        "    return ret;\n}")
# a function replacement keeps the C escape "\n" literal (a string replacement would expand it)
fn, n = re.subn(r"    return offload_spatz_task\(\(void \*\)params\);\n\}", lambda _m: tail, fn)
if n != 1 or fn.count("_sp_t") != 10:     # 4 stamps + 6 uses in the printf
    sys.exit("run_redmule_conv() does not have the expected allconv shape; timers not added")
src = src.replace(orig, fn)

# Data-in phase (init_input_params): DMA of the whole input X, DMA of the weights A, and the
# CV32 scalar loop that broadcasts the bias over the M x N matrix C.
start = src.index("static int init_input_params(")
end = src.index("\n}\n", start) + 3
fi = src[start:end]
orig_in = fi
fi = fi.replace("    /* The whole input, contiguous in L2 -> a straight 1D transfer */",
                "    uint32_t _si_t0 = perf_get_cycles();\n"
                "    /* The whole input, contiguous in L2 -> a straight 1D transfer */", 1)
fi = fi.replace("    eu_idma_wait_a2o(WFE);\n",
                "    eu_idma_wait_a2o(WFE);\n    uint32_t _si_t1 = perf_get_cycles(), _si_t2 = _si_t1;\n", 1)
fi = fi.replace("        eu_idma_wait_a2o(WFE);\n",
                "        eu_idma_wait_a2o(WFE);\n        _si_t2 = perf_get_cycles();\n", 1)
tail_in = ("    uint32_t _si_t3 = perf_get_cycles();\n"
           "    printf(\"[SPLITIN] tile=%u M=%u N=%u xbytes=%u wbytes=%u x_dma=%u w_dma=%u bias_bcast=%u\\n\",\n"
           "           (unsigned)HID, (unsigned)M, (unsigned)N, (unsigned)(total_in * sizeof(float16)),\n"
           "           (unsigned)(M * K_g * sizeof(float16)), _si_t1 - _si_t0, _si_t2 - _si_t1, _si_t3 - _si_t2);\n"
           "    return 0;\n}")
fi, n = re.subn(r"    return 0;\n\}\n$", lambda _m: tail_in + "\n", fi)
if n != 1 or fi.count("_si_t") != 12:     # 5 stamps/defs + 6 uses in the printf + 1 initialiser
    sys.exit("init_input_params() does not have the expected allconv shape; timers not added")
src = src.replace(orig_in, fi)
path.write_text(src, newline="\n")
print(fn)
print(fi)
