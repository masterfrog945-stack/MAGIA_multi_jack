// Copyright 2023 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: SHL-0.51
// Interface and pipeline handshake adapted from RedMulE's redmule_fma.
//
// Packed W4A4 replacement for redmule_fma in the isolated Jack build.
// The RedMulE scheduler and streamer continue to transport raw 16-bit words.
module redmule_fma #(
  parameter fpnew_pkg::fp_format_e   FpFormat    = fpnew_pkg::fp_format_e'(0),
  parameter int unsigned             NumPipeRegs = 0,
  parameter fpnew_pkg::pipe_config_t  PipeConfig  = fpnew_pkg::BEFORE,
  parameter type                      TagType     = logic,
  parameter type                      AuxType     = logic,
  parameter logic                     Stallable   = 1'b0,
  localparam int unsigned             WIDTH       = fpnew_pkg::fp_width(FpFormat)
) (
  input  logic                         clk_i,
  input  logic                         rst_ni,
  input  logic [2:0][WIDTH-1:0]        operands_i,
  input  logic [2:0]                   is_boxed_i,
  input  fpnew_pkg::roundmode_e         rnd_mode_i,
  input  fpnew_pkg::operation_e         op_i,
  input  logic                         op_mod_i,
  input  TagType                       tag_i,
  input  AuxType                       aux_i,
  input  logic                         in_valid_i,
  output logic                         in_ready_o,
  input  logic                         reg_enable_i,
  input  logic                         flush_i,
  output logic [WIDTH-1:0]             result_o,
  output fpnew_pkg::status_t           status_o,
  output logic                         extension_bit_o,
  output TagType                       tag_o,
  output AuxType                       aux_o,
  output logic                         out_valid_o,
  input  logic                         out_ready_i,
  output logic                         busy_o
);
  logic unused_fp_controls;
  assign unused_fp_controls = ^{is_boxed_i, rnd_mode_i, op_i, op_mod_i, PipeConfig};

  if (FpFormat != fpnew_pkg::FP16) begin : gen_invalid_transport
    initial $fatal(1, "Jack W4A4 requires RedMulE's raw FP16-width transport");
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk_i) begin
    if (rst_ni && in_valid_i && in_ready_o && (!Stallable || reg_enable_i) && !flush_i)
      assert (op_i == fpnew_pkg::FMADD && !op_mod_i)
        else $fatal(1, "Jack W4A4 requires the RedMulE MATMUL or GEMM operation");
  end
`endif

  logic signed [31:0] acc_in, acc_out;
  assign acc_in = 32'($signed(operands_i[2]));

  // RedMulE X holds weights and W holds im2col activations. Jack takes the
  // unsigned activation first and the signed two's-complement weight second.
  jack_int_unit #(.ACC_W(32)) i_jack (
    .mode_int4_i (1'b1),
    .x_signed_i  (1'b0),
    .w_signed_i  (1'b1),
    .x_i         (64'(operands_i[1])),
    .w_i         (64'(operands_i[0])),
    .acc_i       (acc_in),
    .acc_o       (acc_out)
  );

  logic [WIDTH-1:0] result_pipe [NumPipeRegs + 1];
  TagType tag_pipe [NumPipeRegs + 1];
  AuxType aux_pipe [NumPipeRegs + 1];
  logic [NumPipeRegs:0] valid_pipe, ready_pipe;

  // Retain the original CE latency and the original ready/valid update,
  // even when the scheduler pauses the data registers with reg_enable_i.
  assign result_pipe[0] = acc_out[WIDTH-1:0];
  assign tag_pipe[0] = tag_i;
  assign aux_pipe[0] = aux_i;
  assign valid_pipe[0] = in_valid_i;
  assign ready_pipe[NumPipeRegs] = out_ready_i;

  for (genvar i = 0; i < NumPipeRegs; i++) begin : gen_pipe
    assign ready_pipe[i] = ready_pipe[i+1] | ~valid_pipe[i+1];

    always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin
        valid_pipe[i+1] <= 1'b0;
        result_pipe[i+1] <= '0;
        tag_pipe[i+1] <= '0;
        aux_pipe[i+1] <= '0;
      end else begin
        if (flush_i)
          valid_pipe[i+1] <= 1'b0;
        else if (ready_pipe[i])
          valid_pipe[i+1] <= valid_pipe[i];

        if (ready_pipe[i] && valid_pipe[i] && (!Stallable || reg_enable_i)) begin
          result_pipe[i+1] <= result_pipe[i];
          tag_pipe[i+1] <= tag_pipe[i];
          aux_pipe[i+1] <= aux_pipe[i];
        end
      end
    end
  end

  // The host proves the INT16 range for each output channel and expands
  // the stored result to INT32 before floating-point bias and rescaling.
  assign in_ready_o = ready_pipe[0];
  assign out_valid_o = valid_pipe[NumPipeRegs];
  assign result_o = result_pipe[NumPipeRegs];
  assign tag_o = tag_pipe[NumPipeRegs];
  assign aux_o = aux_pipe[NumPipeRegs];
  assign busy_o = |valid_pipe;
  assign status_o = '0;
  assign extension_bit_o = 1'b1;
endmodule : redmule_fma
