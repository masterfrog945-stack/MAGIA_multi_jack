// Register wrappers so that Vivado can time the purely combinational units:
// every input and the output pass through one register (clk_i), so the reported
// critical path is register to register through the unit. The wrapper registers
// count in the flip-flop totals (see the report notes); LUTs are the unit's own.

// The full unit: 4 INT8, 16 INT4 or 16 FP8 products per evaluation (128-bit inputs).
module jack_unit_reg (
  input  logic         clk_i,
  input  logic [1:0]   mode_i,
  input  logic         x_signed_i,
  input  logic         w_signed_i,
  input  logic [127:0] x_i,
  input  logic [127:0] w_i,
  input  logic [31:0]  acc_i,
  output logic [31:0]  acc_o
);
  logic [1:0]   mode_q;
  logic         xs_q, ws_q;
  logic [127:0] x_q, w_q;
  logic [31:0]  acc_q, res;
  always_ff @(posedge clk_i) begin
    mode_q <= mode_i; xs_q <= x_signed_i; ws_q <= w_signed_i;
    x_q <= x_i; w_q <= w_i; acc_q <= acc_i; acc_o <= res;
  end
  jack_unit #(.ACC_W(32), .FP_W(42)) i_unit (
    .mode_i(mode_q), .x_signed_i(xs_q), .w_signed_i(ws_q),
    .x_i(x_q), .w_i(w_q), .acc_i(acc_q), .acc_o(res)
  );
endmodule

// The full unit as one RedMulE compute element uses it: one 16-bit element of x
// and one of w, zero-extended to 128 bits (as in redmule_jack_fma.sv). Synthesis
// removes the multipliers and aligners that only see zeros.
module jack_unit16_reg (
  input  logic        clk_i,
  input  logic [1:0]  mode_i,
  input  logic        x_signed_i,
  input  logic        w_signed_i,
  input  logic [15:0] x_i,
  input  logic [15:0] w_i,
  input  logic [31:0] acc_i,
  output logic [31:0] acc_o
);
  logic [1:0]  mode_q;
  logic        xs_q, ws_q;
  logic [15:0] x_q, w_q;
  logic [31:0] acc_q, res;
  always_ff @(posedge clk_i) begin
    mode_q <= mode_i; xs_q <= x_signed_i; ws_q <= w_signed_i;
    x_q <= x_i; w_q <= w_i; acc_q <= acc_i; acc_o <= res;
  end
  jack_unit #(.ACC_W(32), .FP_W(42)) i_unit (
    .mode_i(mode_q), .x_signed_i(xs_q), .w_signed_i(ws_q),
    .x_i({112'b0, x_q}), .w_i({112'b0, w_q}), .acc_i(acc_q), .acc_o(res)
  );
endmodule

// The earlier INT8/INT4-only unit: 4 INT8 or 16 INT4 products (64-bit inputs).
module jack_int_unit_reg (
  input  logic        clk_i,
  input  logic        mode_int4_i,
  input  logic        x_signed_i,
  input  logic        w_signed_i,
  input  logic [63:0] x_i,
  input  logic [63:0] w_i,
  input  logic [31:0] acc_i,
  output logic [31:0] acc_o
);
  logic        m4_q, xs_q, ws_q;
  logic [63:0] x_q, w_q;
  logic [31:0] acc_q, res;
  always_ff @(posedge clk_i) begin
    m4_q <= mode_int4_i; xs_q <= x_signed_i; ws_q <= w_signed_i;
    x_q <= x_i; w_q <= w_i; acc_q <= acc_i; acc_o <= res;
  end
  jack_int_unit #(.ACC_W(32)) i_unit (
    .mode_int4_i(m4_q), .x_signed_i(xs_q), .w_signed_i(ws_q),
    .x_i(x_q), .w_i(w_q), .acc_i(acc_q), .acc_o(res)
  );
endmodule
