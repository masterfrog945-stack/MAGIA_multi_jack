# Why the dual-path network runs differ from the in-FMA runs (2026-12-08)

The nine dual-path runs (dp-*-s0) use the same plan, fixture and main.c as the in-FMA runs
(haqv3f-*-s0, fp16-all16-s0). The only source change is the launch function in haq_mac.h
(HAQ_DUALPATH: jack_fmt codes, the signedness bits 30/31, and one more register write,
mcnfig3 = 0). Yet the intervals differ by -1.3% (FP16) to +9.0% (all W8A8).

The difference is not RedMulE:

* RedMulE is busy at most 83,012 cycles on tile 0 in any run (all8, 67 jobs), while the
  difference reaches 1,808,231 cycles. The per-tile GEMM test shows the dual-path RedMulE's busy
  cycles equal its stand-alone testbench, cycle for cycle.
* The per-node differences depend only on the node's own mode, identically in every policy
  (e.g. node 3 W8A8: +397,946 in 8888888448 and all8, +397,865 in 4848484848; node 3 W4A4:
  +27,470 everywhere), and they sit in the MAC phase (the HAQ_NODE "busy" field: CV32 code
  packing, launches and accumulation), not in the rest of the layer.

It is the CV32 code that GCC generates for the MAC phase (objdump of the all8 binaries):

| Build | Functions | MAC code | sp loads/stores in mac_part |
| --- | --- | --- | ---: |
| in-FMA (haqv3f-all8-s0) | `mac` 0x7c, `mac_part` 0x718, `haq_launch` inlined | 636 instructions | 161 |
| dual-path (dp-all8-s0) | `haq_launch` 0xa2 out of line, `mac_part` inlined into `mac` (0xbee) | | 197 (in `mac`) |
| dual-path, `haq_launch` always_inline, `mac_part` noinline (compile only) | `mac` 0x7c, `mac_part` 0xc48 | 1,069 instructions | 211 |

With the launch forced inline, the dual-path `mac_part` is still 1.7x larger: it now branches on
`bits == 16` (the sign bits depend on it) and GCC appears to duplicate the hot loop per mode.

A control run of the exact in-FMA FP16 binary on the dual-path simulator
(scripts/run_old_fp16_binary.sh) is not possible: its start-up check (accelerator_check)
launches packed W4A4/W8A8 jobs with the in-FMA codes (mcnfig1[29:27] = 1, 2), which mean
FP8 E4M3 and an undefined format on the dual-path RedMulE, so every tile stops at
`JACK_ERROR ... packed_gemm_smoke`. The run was stopped after the error.

## Resolution (round 2, 2026-12-08)

The firmware now keeps the launch in its in-FMA form (only the jack_fmt constants differ; the
mcnfig3 write exists only in the one-job build) and builds the FP16 path only for the all-FP16
policy (HAQ_FP16), as the in-FMA integer runs did. scripts/codegen_compare.sh shows `mac_part`
of the integer builds identical to the in-FMA binaries but for the constant (635 instructions,
4 differing lines). The nine runs were repeated on the same simulator (results/v2): all eight
integer runs now take exactly the in-FMA cycles, at every node; FP16 is -0.79% against E0
(its binary still differs in register allocation and scheduling).
