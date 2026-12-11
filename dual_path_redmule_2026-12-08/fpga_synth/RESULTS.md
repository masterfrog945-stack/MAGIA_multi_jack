# FPGA cost of each resolution (Vivado, Zynq-7020)

Run on 2026-12-07 with Vivado 2025.2.1 on this PC, for the Zybo Z7-20's part
`xc7z020clg400-1` (speed grade -1). Each variant is synthesized, placed and routed out of
context with a 10 ns clock target; the maximum clock is 1 / (10 ns - worst slack). The
scripts and this note were written with an AI assistant; the numbers come from Vivado's
reports in `runs/` and can be re-read there.

## The compute element: what each added resolution costs

One RedMulE compute element as MAGIA configures it (FP16, one pipeline register),
post-route, DSP slices allowed:

| Compute element | LUTs | Flip-flops | DSPs | Max clock | Critical path |
| --- | --- | --- | --- | --- | --- |
| FP16 FMA only (RedMulE 7fa9fbe8) | 812 | 136 | 1 | 52 MHz | inside the FMA, 25 logic levels |
| + INT8 / INT4 (Jack-style path, integer modes) | 1,331 | 169 | 1 | 51 MHz | still the FMA, 28 levels |
| + FP8 E4M3 / E5M2 (the full dual-path element) | 4,957 | 169 | 1 | 13 MHz | through the FP8 path, 138 levels (77 carry chains) |

With DSP slices forbidden, the FMA's multiplier moves into LUTs: 993, 1,479 and 5,104 LUTs,
clocks 52, 48 and 13 MHz. The small 5-bit multipliers of the Jack-style unit go into LUTs
even when DSPs are allowed.

## The unit alone (register wrapper around the combinational unit)

| Unit | LUTs | Max clock | Note |
| --- | --- | --- | --- |
| INT8 / INT4 only (earlier version, 4 INT8 or 16 INT4 products) | 949 | 62 MHz | 24 logic levels |
| All four modes (4 INT8, 16 INT4 or 16 FP8 products) | 7,501 | 9 MHz | 204 logic levels on the FP8 path |
| All four modes, fed one 16-bit element (what a compute element uses) | 4,159 | 13 MHz | unused products removed; the FP8 alignment, sum and rounding stay |

Flip-flops of the unit rows are the wrapper's registers (200, 324 and 102), not the unit's.

## What it means

1. **INT8 and INT4 are cheap.** They add 519 LUTs (+64%) and 33 flip-flops to a compute
   element and leave the clock where it was: the FP16 FMA stays the critical path. With 2x
   (INT8) or 4x (INT4) the multiply-adds per cycle, the operations per cycle per LUT rise
   from 1.2 (FP16) to 1.5 (INT8) and 3.0 (INT4) per 1,000 LUTs.
2. **FP8, as built, is expensive.** It adds another 3,626 LUTs and lowers the clock about
   4x, from 51 to 13 MHz. FP8's 2x operations per cycle at a quarter of the clock would be
   slower than FP16. This is the "efficiency drops when too many resolutions are combined"
   point of the meeting of 1 December, measured.
3. **Why FP8 is slow here.** The FP8 path does the alignment of every product into a 42-bit
   window, the sum, the normalization and the FP16 rounding in one combinational stage,
   with 32-bit integer arithmetic for the shift amounts and a sequential sum. The RTL was
   written to be bit-exact and readable, not for an FPGA, so these numbers are an upper
   bound. Fixes to try: a pipeline register inside the FP8 path, a datapath sized for the
   two products of one 16-bit element, a narrower window (the model study shows E4M3 exact
   down to 20 bits and E5M2 down to 24 on network-like data), and explicitly sized shift
   arithmetic.
4. **The full array does not fit this FPGA.** 64 elements need about 52,000 LUTs even in
   FP16 (the device has 53,200), and about 317,000 with the full dual path. FPGA numbers are
   therefore compared per element, as here.

## Limits

* FPGA numbers (LUTs, carry chains, DSP slices), not ASIC area or energy: the Jack Unit
  paper's savings are for standard cells.
* Power from Vivado's default switching activity at 100 MHz, and clock gating is not
  modelled on the FPGA (tech_cells_generic's FPGA clock gate passes the clock through):
  dynamic power 8, 14 and 86 mW for the three compute elements is only a rough indication.
* One element out of context, inputs and outputs timed with zero external delay.

## Reproduce

```powershell
cd C:\Users\<user>\thesis_synth
powershell -File run_all.ps1      # the unit and element variants, 3 Vivado runs at a time
python collect.py                 # results_table.md
```

The integer-only element is variant `ce_int` (`synth.tcl`; the wrapper ties the FP8 mode bit
to 0 so synthesis removes the FP8 path). Sources: `src/` (RedMulE 7fa9fbe8 in `orig/`, the
patched RedMulE and the unit in `patched/`, the earlier INT-only unit in `intonly/`, FPnew,
common_cells and the FPGA clock cells in `common/`).
