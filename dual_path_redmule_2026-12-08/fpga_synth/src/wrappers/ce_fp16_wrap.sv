// Top for out-of-context synthesis of RedMulE's original compute element (7fa9fbe8):
// fixes the parameters as MAGIA uses them (FP16, one pipeline register) and turns the
// enum and struct ports into plain vectors, which Vivado accepts at the top level.
module ce_fp16_wrap (
  input  logic        clk_i,
  input  logic        rst_ni,
  input  logic [15:0] x_input_i,
  input  logic [15:0] w_input_i,
  input  logic [15:0] y_bias_i,
  input  logic [2:0]  fma_is_boxed_i,
  input  logic [1:0]  noncomp_is_boxed_i,
  input  logic [2:0]  stage1_rnd_i,
  input  logic [2:0]  stage2_rnd_i,
  input  logic [4:0]  op1_i,
  input  logic [4:0]  op2_i,
  input  logic        op_mod_i,
  input  logic        in_valid_i,
  output logic        in_ready_o,
  input  logic        reg_enable_i,
  input  logic        flush_i,
  output logic [15:0] z_output_o,
  output logic [4:0]  status_o,
  output logic        extension_bit_o,
  output logic [9:0]  class_mask_o,
  output logic        is_class_o,
  output logic        out_valid_o,
  input  logic        out_ready_i,
  output logic        busy_o
);
  fpnew_pkg::status_t    status;
  fpnew_pkg::classmask_e class_mask;

  redmule_ce #(
    .FpFormat    ( fpnew_pkg::FP16        ),
    .NumPipeRegs ( 1                      ),
    .PipeConfig  ( fpnew_pkg::DISTRIBUTED ),
    .TagType     ( logic                  ),
    .AuxType     ( logic                  ),
    .Stallable   ( 1'b0                   )
  ) i_ce (
    .clk_i, .rst_ni, .x_input_i, .w_input_i, .y_bias_i, .fma_is_boxed_i, .noncomp_is_boxed_i,
    .stage1_rnd_i    ( fpnew_pkg::roundmode_e'(stage1_rnd_i) ),
    .stage2_rnd_i    ( fpnew_pkg::roundmode_e'(stage2_rnd_i) ),
    .op1_i           ( fpnew_pkg::operation_e'(op1_i)        ),
    .op2_i           ( fpnew_pkg::operation_e'(op2_i)        ),
    .op_mod_i,
    .tag_i           ( 1'b0                                  ),
    .aux_i           ( 1'b0                                  ),
    .in_valid_i, .in_ready_o, .reg_enable_i, .flush_i, .z_output_o,
    .status_o        ( status                                ),
    .extension_bit_o,
    .class_mask_o    ( class_mask                            ),
    .is_class_o,
    .tag_o           (                                       ),
    .aux_o           (                                       ),
    .out_valid_o, .out_ready_i, .busy_o
  );

  assign status_o     = status;
  assign class_mask_o = class_mask;
endmodule
