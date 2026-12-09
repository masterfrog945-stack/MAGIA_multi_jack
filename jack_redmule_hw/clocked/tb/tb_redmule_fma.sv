module tb_redmule_fma;
  timeunit 1ns;
  timeprecision 1ps;

  logic clk = 1'b0;
  logic rst_n = 1'b0;
  logic [2:0][15:0] operands;
  logic in_valid, in_ready, reg_enable, flush, out_valid, out_ready, busy;
  logic [15:0] result;
  logic [2:0] tag_i, tag_o;
  logic [1:0] aux_i, aux_o;
  logic extension_bit;
  fpnew_pkg::status_t status;

  always #5 clk = ~clk;

  redmule_fma #(
    .FpFormat(fpnew_pkg::FP16),
    .NumPipeRegs(1),
    .PipeConfig(fpnew_pkg::DISTRIBUTED),
    .TagType(logic [2:0]),
    .AuxType(logic [1:0]),
    .Stallable(1'b1)
  ) dut (
    .clk_i(clk),
    .rst_ni(rst_n),
    .operands_i(operands),
    .is_boxed_i('1),
    .rnd_mode_i(fpnew_pkg::RNE),
    .op_i(fpnew_pkg::FMADD),
    .op_mod_i(1'b0),
    .tag_i(tag_i),
    .aux_i(aux_i),
    .in_valid_i(in_valid),
    .in_ready_o(in_ready),
    .reg_enable_i(reg_enable),
    .flush_i(flush),
    .result_o(result),
    .status_o(status),
    .extension_bit_o(extension_bit),
    .tag_o(tag_o),
    .aux_o(aux_o),
    .out_valid_o(out_valid),
    .out_ready_i(out_ready),
    .busy_o(busy)
  );

  task automatic advance;
    @(posedge clk);
    #1;
  endtask

  initial begin
    operands = '0;
    tag_i = '0;
    aux_i = '0;
    in_valid = 1'b0;
    reg_enable = 1'b1;
    flush = 1'b0;
    out_ready = 1'b1;
    advance();
    if ({out_valid, busy, status} !== '0 || extension_bit !== 1'b1)
      $fatal(1, "Replacement failed reset");

    @(negedge clk);
    rst_n = 1'b1;
    operands = {16'hfff6, 16'h3fa2, 16'hf87f};
    tag_i = 3'd5;
    aux_i = 2'd2;
    in_valid = 1'b1;
    #1;
    if (out_valid !== 1'b0 || in_ready !== 1'b1)
      $fatal(1, "Replacement must retain one clock of CE latency");
    advance();
    if ({out_valid, result, tag_o, aux_o} !== {1'b1, 16'hffbf, 3'd5, 2'd2})
      $fatal(1, "Mixed signs or metadata mismatch, got result %h", result);

    @(negedge clk);
    operands = {16'hffc4, 16'h4321, 16'h7654};
    tag_i = 3'd2;
    aux_i = 2'd1;
    out_ready = 1'b0;
    advance();
    if ({in_ready, out_valid, result, tag_o, aux_o} !== {2'b01, 16'hffbf, 3'd5, 2'd2})
      $fatal(1, "Output changed under backpressure");

    @(negedge clk);
    out_ready = 1'b1;
    reg_enable = 1'b0;
    advance();
    if ({out_valid, result, tag_o, aux_o} !== {1'b1, 16'hffbf, 3'd5, 2'd2})
      $fatal(1, "Data registers advanced while disabled");

    @(negedge clk);
    reg_enable = 1'b1;
    advance();
    if ({out_valid, result, tag_o, aux_o} !== {1'b1, 16'h0000, 3'd2, 2'd1})
      $fatal(1, "Replacement failed to resume or lost the incoming partial sum");

    @(negedge clk);
    in_valid = 1'b0;
    out_ready = 1'b0;
    flush = 1'b1;
    advance();
    if ({in_ready, out_valid, busy} !== 3'b100)
      $fatal(1, "Replacement flush must clear valid under backpressure");

    $display("Jack RedMulE FMA clocked smoke passed");
    $finish;
  end
endmodule : tb_redmule_fma
