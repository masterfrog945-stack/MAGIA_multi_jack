// Thesis extension (KU Leuven), written with an AI assistant: the Jack-style unit
// (../rtl/jack_unit.sv) wrapped as a sibling of redmule_fma, so a compute element can use
// either of them.
//
// One evaluation on one 16-bit element of X (x_i) and of W (w_i):
//   mode_i = 2 / 3, packed FP8 E4M3 / E5M2 (two values per element):
//     result[15:0] = round_FP16( acc[15:0] + x[7:0]*w[7:0] + x[15:8]*w[15:8] ), result[31:16] = 0
//   mode_i = 0, packed INT8 (two values per element):
//     result = acc + x[7:0]*w[7:0] + x[15:8]*w[15:8]                       (INT32)
//   mode_i = 1, packed INT4 (four values per element, nibble i of x times nibble i of w):
//     result = acc + sum over i = 0..3 of x[4i+3:4i]*w[4i+3:4i]            (INT32)
// x_signed_i / w_signed_i choose two's complement or unsigned integers (ignored in FP8).
// The 16-bit element fills the low slots of the unit; its other slots are tied to zero.
//
// Handshake and latency are those of redmule_fma: the same number of pipeline registers
// (NumPipeRegs), the same valid/ready, flush and reg_enable behaviour. Here all registers
// sit after the unit (redmule_fma spreads them); where to put them is a timing question
// for synthesis, not a functional one.
// The unit raises no IEEE status flags, so status_o is zero.

`include "common_cells/registers.svh"

module redmule_jack_fma #(
  parameter int unsigned  NumPipeRegs = 1,
  parameter type          TagType     = logic,
  parameter type          AuxType     = logic,
  parameter logic         Stallable   = 1'b0,
  parameter int unsigned  FpWindow    = 42,   // jack_unit FP_W: alignment window in bits
  localparam int unsigned WIDTH       = 16,   // element width
  localparam int unsigned ACCW        = 32    // partial-sum width
)(
  input  logic                  clk_i,
  input  logic                  rst_ni,
  input  logic [WIDTH-1:0]      x_i,          // one element of X
  input  logic [WIDTH-1:0]      w_i,          // one element of W
  input  logic [ACCW-1:0]       acc_i,        // partial sum: FP16 in [15:0], or INT32
  input  logic [1:0]            mode_i,       // jack_unit mode: 0 INT8, 1 INT4, 2 E4M3, 3 E5M2
  input  logic                  x_signed_i,
  input  logic                  w_signed_i,
  input  TagType                tag_i,
  input  AuxType                aux_i,
  input  logic                  in_valid_i,
  output logic                  in_ready_o,
  input  logic                  reg_enable_i,
  input  logic                  flush_i,
  output logic [ACCW-1:0]       result_o,
  output fpnew_pkg::status_t    status_o,
  output logic                  extension_bit_o,
  output TagType                tag_o,
  output AuxType                aux_o,
  output logic                  out_valid_o,
  input  logic                  out_ready_i,
  output logic                  busy_o
);

  // ------------------------------------------------------------------------------------
  // Datapath: the verified unit, combinational
  // ------------------------------------------------------------------------------------
  logic [ACCW-1:0] acc_out;

  jack_unit #(
    .ACC_W ( ACCW     ),
    .FP_W  ( FpWindow )
  ) i_jack_unit (
    .mode_i     ( mode_i         ),
    .x_signed_i ( x_signed_i     ),
    .w_signed_i ( w_signed_i     ),
    .x_i        ( {112'b0, x_i}  ),
    .w_i        ( {112'b0, w_i}  ),
    .acc_i      ( acc_i          ),
    .acc_o      ( acc_out        )
  );

  // ------------------------------------------------------------------------------------
  // Pipeline: same stage logic as each register stage of redmule_fma
  // ------------------------------------------------------------------------------------
  // Index i holds the signal after i register stages.
  logic   [0:NumPipeRegs][ACCW-1:0] pipe_result_q;
  TagType [0:NumPipeRegs]           pipe_tag_q;
  AuxType [0:NumPipeRegs]           pipe_aux_q;
  logic   [0:NumPipeRegs]           pipe_valid_q;
  logic   [0:NumPipeRegs]           pipe_ready;   // combinational for all stages

  assign pipe_result_q[0] = acc_out;
  assign pipe_tag_q[0]    = tag_i;
  assign pipe_aux_q[0]    = aux_i;
  assign pipe_valid_q[0]  = in_valid_i;
  assign in_ready_o       = pipe_ready[0];

  for (genvar i = 0; i < NumPipeRegs; i++) begin : gen_pipeline
    logic reg_ena;
    // Advance if the next stage is ready or only holds a bubble.
    assign pipe_ready[i] = pipe_ready[i+1] | ~pipe_valid_q[i+1];
    // Valid: enabled by ready, synchronous clear with flush.
    `FFLARNC(pipe_valid_q[i+1], pipe_valid_q[i], pipe_ready[i], flush_i, 1'b0, clk_i, rst_ni)
    if (Stallable) begin : gen_stallable
      assign reg_ena = pipe_ready[i] & pipe_valid_q[i] & reg_enable_i;
    end else begin : gen_non_stallable
      assign reg_ena = pipe_ready[i] & pipe_valid_q[i];
    end
    `FFL(pipe_result_q[i+1], pipe_result_q[i], reg_ena, '0)
    `FFL(pipe_tag_q[i+1],    pipe_tag_q[i],    reg_ena, TagType'('0))
    `FFL(pipe_aux_q[i+1],    pipe_aux_q[i],    reg_ena, AuxType'('0))
  end

  assign pipe_ready[NumPipeRegs] = out_ready_i;

  assign result_o        = pipe_result_q[NumPipeRegs];
  assign status_o        = '0;
  assign extension_bit_o = 1'b1;
  assign tag_o           = pipe_tag_q[NumPipeRegs];
  assign aux_o           = pipe_aux_q[NumPipeRegs];
  assign out_valid_o     = pipe_valid_q[NumPipeRegs];
  assign busy_o          = |pipe_valid_q;

endmodule : redmule_jack_fma
