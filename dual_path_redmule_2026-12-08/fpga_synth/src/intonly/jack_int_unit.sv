// Jack-style precision-scalable integer MAC unit.
//
// Reproduces the integer datapath of the Jack Unit (Noh et al., "Jack Unit: An
// Area- and Energy-Efficient Multiply-Accumulate (MAC) Unit Supporting Diverse
// Data Formats", ISLPED 2025):
//   * Sec. III-A1: an 8x8 product is built from four 4x4 sub-multipliers; in
//     4-bit mode the same sub-multipliers compute independent 4x4 products.
//   * Sec. III-A3, "2D sub-word parallelism": sub-products in the same position
//     across the four products need the same shift, so they are summed first and
//     shifted once (4 shift points instead of one per sub-product).
// Not reproduced: the floating-point modes (in-multiplier significand alignment,
// Sec. III-A2) and the MX formats. FP16 stays on RedMulE's FPnew datapath.
// Deviations needed for RedMulE: INT32 accumulation, and an accumulation input
// acc_i for the partial sum arriving from the previous compute element in a row.
//
// Per evaluation: acc_o = acc_i + sum_k x_k * w_k, wrapped to ACC_W bits, with
//   mode_int4_i = 0: 4 products of 8-bit operands  (bytes 0..3 of x_i / w_i)
//   mode_int4_i = 1: 16 products of 4-bit operands (nibbles 0..15)
// x_signed_i / w_signed_i select two's-complement or unsigned operands.
// Bit-exact reference: model/jack_int_model.py.

module jack_int_unit #(
  parameter int unsigned ACC_W = 32
) (
  input  logic                    mode_int4_i,
  input  logic                    x_signed_i,
  input  logic                    w_signed_i,
  input  logic        [63:0]      x_i,
  input  logic        [63:0]      w_i,
  input  logic signed [ACC_W-1:0] acc_i,
  output logic signed [ACC_W-1:0] acc_o
);

  // ------------------------------------------------------------------------
  // 16 sub-multipliers, 5-bit signed x 5-bit signed, index i = 4*p + q.
  // INT8 mode: p = product (byte) index, q = position class
  //   q = 0: xH*wH (weight 2^8)   q = 1: xH*wL (2^4)
  //   q = 2: xL*wH (2^4)          q = 3: xL*wL (2^0)
  // INT4 mode: sub-multiplier i multiplies nibble i of x by nibble i of w.
  // ------------------------------------------------------------------------
  logic signed [9:0] pp [16];

  for (genvar p = 0; p < 4; p++) begin : gen_prod
    for (genvar q = 0; q < 4; q++) begin : gen_sub
      localparam int unsigned I  = 4*p + q;
      localparam bit          XHi = (q == 0) || (q == 1);
      localparam bit          WHi = (q == 0) || (q == 2);
      localparam int unsigned X8 = 8*p + (XHi ? 4 : 0);
      localparam int unsigned W8 = 8*p + (WHi ? 4 : 0);

      logic [3:0] xn, wn;
      logic       xs, ws;

      assign xn = mode_int4_i ? x_i[4*I +: 4] : x_i[X8 +: 4];
      assign wn = mode_int4_i ? w_i[4*I +: 4] : w_i[W8 +: 4];
      // Only the high nibble of a signed byte carries the sign; low nibbles of
      // bytes are always unsigned. In INT4 mode every nibble is a full operand.
      assign xs = x_signed_i & (mode_int4_i | XHi);
      assign ws = w_signed_i & (mode_int4_i | WHi);

      assign pp[I] = $signed({xs & xn[3], xn}) * $signed({ws & wn[3], wn});
    end
  end

  // ------------------------------------------------------------------------
  // 2D sub-word parallelism: add the same position class q of all four
  // products first. Range per group: |sum| <= 4 * 225, fits 12 bits signed.
  // ------------------------------------------------------------------------
  logic signed [11:0] grp [4];

  for (genvar q = 0; q < 4; q++) begin : gen_grp
    assign grp[q] = 12'(pp[q]) + 12'(pp[4+q]) + 12'(pp[8+q]) + 12'(pp[12+q]);
  end

  // ------------------------------------------------------------------------
  // One shared shift per position class in INT8 mode (<<8, <<4, none);
  // no shifts in INT4 mode, where every sub-product is a full product.
  // ------------------------------------------------------------------------
  logic signed [ACC_W-1:0] g0, g1, g2, g3, dot;

  assign g0 = ACC_W'(grp[0]);
  assign g1 = ACC_W'(grp[1]);
  assign g2 = ACC_W'(grp[2]);
  assign g3 = ACC_W'(grp[3]);

  assign dot   = mode_int4_i ? (g0 + g1 + g2 + g3)
                             : ((g0 <<< 8) + ((g1 + g2) <<< 4) + g3);
  assign acc_o = acc_i + dot;

endmodule
