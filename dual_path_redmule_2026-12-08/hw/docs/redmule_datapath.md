# RedMulE datapath map (MAGIA configuration)

Source: `redmule/` at commit `7fa9fbe8` (v2.2.0), the revision MAGIA pins in `Bender.lock`.
MAGIA instantiates it in `hw/tile/magia_redmule_wrap.sv` with `Height = 8`, `Width = 8`,
`NumPipeRegs = 1`, `FpFormat = FP16`, a 256-bit data port and the memory-mapped
`HWPE_TARGET` control interface.

## What it computes

RedMulE computes `Z = Y + X * W` (or a GEMM-Op such as max-plus) with

| Tensor | Shape | Role |
| --- | --- | --- |
| X | M x N | left operand; each engine row gets its own elements |
| W | N x K | right operand; the same elements go to every row |
| Y | M x K | addend (bias or partial result) |
| Z | M x K | result |

N is the reduction dimension. The MAGIA HAL call `redmule_gemm(A, B, Y, M, K, N)` uses
its own names: its M = output rows, its K = reduction length, its N = output columns. In
the ResNet-8 kernel, X = A is the weight matrix (rows = output channels) and W = B is the
im2col matrix (columns = output positions).

## Blocks

| Block | File | What it does | Width in MAGIA |
| --- | --- | --- | --- |
| Register file / control | `redmule_ctrl.sv`, `ctrl/` | Job registers: `x_add`, `w_add`, `z_add`; `mcfg0` = {M, K}; `mcfg1` = {N, GEMM-Op, input format, output format}; `mcfg3` = W column offset. Memory-mapped at tile offset 0x100 | 32-bit registers |
| Streamer | `redmule_streamer.sv` | Three load streams (X, W, Y) and one store stream (Z) over one HCI port | 256 bits = 16 FP16 values per beat |
| Cast-in / cast-out | `redmule_castin.sv`, `redmule_castout.sv` | Convert formats at the memory boundary: FP8 / FP8alt loads become FP16, FP16 results become the output format. Active only when the input format is not FP16 | per beat |
| X buffer | `x_buffer/redmule_x_buffer.sv` | Holds a tile of X; outputs `[W][H]` elements, i.e. 8 elements for each of the 8 rows | 8 x 8 x 16 bits |
| W buffer | `w_buffer/redmule_w_buffer.sv` | Outputs H = 8 elements per cycle, broadcast to all rows; registers handle the pipeline skew | 8 x 16 bits |
| Engine | `redmule_engine.sv` | W = 8 rows (`gen_redmule_rows`) | |
| Row | `redmule_row.sv` | A chain of H = 8 compute elements; CE h computes `x_h * w_h + z_(h-1)`; CE 0 starts from Y or the fed-back partial result; the row outputs the last CE's value | 16-bit partial sums between CEs |
| Compute element | `redmule_ce.sv` | One FMA (`redmule_fma.sv`, derived from FPnew's FMA) plus a non-computational unit for GEMM-Ops (max/min) | FP16 |
| Z buffer | `z_buffer/redmule_z_buffer.sv` | Collects one result per row per cycle, returns Y / partial sums to the engine, writes Z back | 8 x 16 bits in, 256 bits out |
| Schedulers | `redmule_scheduler.sv`, `redmule_memory_scheduler.sv`, `redmule_tiler.sv` | Compute sequencing, address generation and tiling of M, N, K | |

## Dataflow

* Each row holds 8 consecutive elements of its own X row (one output channel's weights in
  the convolution mapping).
* Every cycle, the W buffer sends 8 elements of one W column (one output position's
  im2col column) to all 8 rows.
* Partial sums move along the row through the 8 FMAs. With 1 pipeline stage per FMA,
  H x (P + 1) = 16 output columns are in flight, so the natural output block is
  8 rows x 16 columns. This is why the ResNet-8 kernel requires M % 8 == 0 and N % 16 == 0.
* A reduction longer than 8 is handled by feeding the row's partial results back as Y.
* Peak: 64 FP16 FMAs per cycle. Measured in the standalone testbench: a 24 x 16 x 16
  GEMM (6,144 MACs, 96 cycles at peak) takes 160 cycles including setup and drain without
  memory stalls, and 237 cycles with the testbench's default 5% random stalls.

## Where the Jack-style path plugs in (status)

Done for packed FP8, INT8 and INT4; details in `redmule_integration.md`.

| Place | Change | Status |
| --- | --- | --- |
| `redmule_ce.sv` | `jack_unit` next to `redmule_fma`, selected by `jack_fmt`; a 16-bit element carries 2 FP8, 2 INT8 or 4 INT4 values | done |
| `redmule_row.sv`, `redmule_engine.sv` | 32-bit partial sums between compute elements and in the row feedback (an INT8 dot product over N = 576 needs about 25 bits); in integer modes Y is sign-extended and results leave through a shift-and-saturate stage | done |
| `z_buffer/`, streamer, `x_buffer/`, `w_buffer/` | No change: they still move 16-bit elements; the packing does the rest, and partial sums stay inside the engine within a job | unchanged |
| `redmule_castin.sv` / `redmule_castout.sv` | No change: packed jobs use the Float16 formats, so no cast happens | unchanged |
| Register file, `redmule_pkg.sv` | `jack_fmt` (mcnfig1[29:27]), `jack_x_signed` / `jack_w_signed` (mcnfig1[30] / [31]), `jack_shift` (mcnfig3[20:16]) | done |
| HAL (`sw/hal_redmule.h`) | `redmule_cfg_jack()` | done |
| MAGIA SDK (`redmule.h`) | The same fields for `redmule_gemm` | to do |
| GVSoC (`gvsoc/pulp/pulp/light_redmule/light_redmule_v2.cpp`, the `magia_v4` model) | The same modes, for cycle estimates of whole networks (`gvsoc_packed_formats.md`) | done |

## Decisions

1. Partial-sum width in integer modes: 32 bits inside the engine and conversion at the row
   outputs (option B), chosen for now; INT32 results to memory (option A) only if a kernel
   splits reductions over several jobs. To confirm with Steven.
2. Throughput: Jack-style lanes inside the 16-bit element (2 FP8, 2 INT8 or 4 INT4 values),
   so the streamer is unchanged and the multiply-adds per cycle double or quadruple.
3. Requantization (INT32 to the next layer's format): in RedMulE's output stage. Step 1 (done):
   power-of-two scale to INT16. Step 2: a real scale and INT8 outputs packed two per element.
