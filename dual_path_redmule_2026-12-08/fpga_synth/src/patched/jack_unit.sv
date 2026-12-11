// Jack-style precision-scalable MAC unit: INT8, INT4, FP8 E4M3 and FP8 E5M2.
//
// Reproduces the Jack Unit (Noh et al., "Jack Unit: An Area- and Energy-Efficient
// Multiply-Accumulate (MAC) Unit Supporting Diverse Data Formats", ISLPED 2025):
//   * Sec. III-A1: an 8x8 product is built from four 4x4 sub-multipliers; in 4-bit
//     modes the same sub-multipliers compute independent 4x4 products.
//   * Sec. III-A3: in INT8 mode the sub-products in the same position across the four
//     products are summed first and shifted once (16 shift positions become 4).
//   * Sec. III-A2: in FP8 modes the 4-bit significands are multiplied on the same 16
//     sub-multipliers, each product is aligned to the largest exponent, the aligned
//     products are summed as integers, and the sum is normalized and rounded once.
// Not reproduced: bf16 and the MX formats.
// Deviations for RedMulE: an accumulation input (the partial sum from the previous
// compute element), INT32 accumulation in integer modes, FP16 accumulation with
// round-to-nearest-even in FP8 modes (Jack truncates), and a configurable alignment
// window FP_W (42 bits: E4M3 is then exact; narrower windows trade accuracy for area).
//
// Modes (mode_i):
//   0 INT8 : acc_o = acc_i + sum of 4 products   (bytes 0..3 of x_i / w_i), INT32
//   1 INT4 : acc_o = acc_i + sum of 16 products  (nibbles 0..15),           INT32
//   2 FP8 E4M3, 3 FP8 E5M2 : acc_o[15:0] = round_FP16(acc_i[15:0] + sum of 16 products)
//                            (bytes 0..15), acc_o[31:16] = 0
// x_signed_i / w_signed_i only apply to the integer modes.
// Bit-exact reference: model/jack_fp8_model.py (jack_unit_any).

module jack_unit #(
  parameter int unsigned ACC_W = 32,
  parameter int unsigned FP_W  = 42
) (
  input  logic [1:0]       mode_i,
  input  logic             x_signed_i,
  input  logic             w_signed_i,
  input  logic [127:0]     x_i,
  input  logic [127:0]     w_i,
  input  logic [ACC_W-1:0] acc_i,
  output logic [ACC_W-1:0] acc_o
);

  localparam int unsigned SUM_W = FP_W + 6;  // 17 addends below 2^FP_W, plus a sign bit

  logic fp_mode, int4_mode, e5m2;
  assign fp_mode   = mode_i[1];
  assign int4_mode = ~mode_i[1] & mode_i[0];
  assign e5m2      = mode_i[1] & mode_i[0];

  // ------------------------------------------------------------------------
  // FP8 decode: value = (-1)^sgn * sig * 2^(exp - 3), sig = 4-bit significand
  // with its hidden bit (E5M2's 3-bit significand gets a trailing zero).
  // ------------------------------------------------------------------------
  typedef struct packed {
    logic              sgn;
    logic              nan;
    logic              inf;
    logic [3:0]        sig;
    logic signed [7:0] exp;
  } fp8_t;

  function automatic fp8_t dec_fp8(input logic [7:0] b, input logic is_e5m2);
    fp8_t r;
    r.sgn = b[7];
    if (!is_e5m2) begin
      r.nan = (b[6:3] == 4'hF) && (b[2:0] == 3'h7);
      r.inf = 1'b0;
      r.sig = {(b[6:3] != 4'h0), b[2:0]};
      r.exp = (b[6:3] == 4'h0) ? -8'sd6 : $signed({4'b0000, b[6:3]}) - 8'sd7;
    end else begin
      r.nan = (b[6:2] == 5'h1F) && (b[1:0] != 2'b00);
      r.inf = (b[6:2] == 5'h1F) && (b[1:0] == 2'b00);
      r.sig = {(b[6:2] != 5'h00), b[1:0], 1'b0};
      r.exp = (b[6:2] == 5'h00) ? -8'sd14 : $signed({3'b000, b[6:2]}) - 8'sd15;
    end
    if (r.nan || r.inf) r.sig = 4'h0;
    return r;
  endfunction

  fp8_t xd [16];
  fp8_t wd [16];

  for (genvar k = 0; k < 16; k++) begin : gen_dec
    assign xd[k] = dec_fp8(x_i[8*k +: 8], e5m2);
    assign wd[k] = dec_fp8(w_i[8*k +: 8], e5m2);
  end

  // ------------------------------------------------------------------------
  // 16 sub-multipliers, 5-bit signed x 5-bit signed, index i = 4*p + q.
  // INT8: p = byte, q = position class (0: xH*wH, 1: xH*wL, 2: xL*wH, 3: xL*wL).
  // INT4: nibble i of x times nibble i of w.
  // FP8 : significand of element i of x times significand of element i of w.
  // ------------------------------------------------------------------------
  logic signed [9:0] pp [16];

  for (genvar p = 0; p < 4; p++) begin : gen_prod
    for (genvar q = 0; q < 4; q++) begin : gen_sub
      localparam int unsigned I   = 4*p + q;
      localparam bit          XHi = (q == 0) || (q == 1);
      localparam bit          WHi = (q == 0) || (q == 2);
      localparam int unsigned X8  = 8*p + (XHi ? 4 : 0);
      localparam int unsigned W8  = 8*p + (WHi ? 4 : 0);

      logic [3:0] xn, wn;
      logic       xs, ws;

      assign xn = fp_mode ? xd[I].sig : (int4_mode ? x_i[4*I +: 4] : x_i[X8 +: 4]);
      assign wn = fp_mode ? wd[I].sig : (int4_mode ? w_i[4*I +: 4] : w_i[W8 +: 4]);
      // Only the high nibble of a signed byte carries the sign; FP significands are unsigned.
      assign xs = ~fp_mode & x_signed_i & (int4_mode | XHi);
      assign ws = ~fp_mode & w_signed_i & (int4_mode | WHi);

      assign pp[I] = $signed({xs & xn[3], xn}) * $signed({ws & wn[3], wn});
    end
  end

  // ------------------------------------------------------------------------
  // Integer modes: add each position class first, then one shift per class.
  // ------------------------------------------------------------------------
  logic signed [11:0]      grp [4];
  logic signed [ACC_W-1:0] g0, g1, g2, g3, dot, int_acc;

  for (genvar q = 0; q < 4; q++) begin : gen_grp
    assign grp[q] = 12'(pp[q]) + 12'(pp[4+q]) + 12'(pp[8+q]) + 12'(pp[12+q]);
  end

  assign g0      = ACC_W'(grp[0]);
  assign g1      = ACC_W'(grp[1]);
  assign g2      = ACC_W'(grp[2]);
  assign g3      = ACC_W'(grp[3]);
  assign dot     = int4_mode ? (g0 + g1 + g2 + g3)
                             : ((g0 <<< 8) + ((g1 + g2) <<< 4) + g3);
  assign int_acc = $signed(acc_i) + dot;

  // ------------------------------------------------------------------------
  // FP8 modes: FP16 partial sum, value = (-1)^a_sgn * a_sig * 2^(a_exp - 10).
  // ------------------------------------------------------------------------
  logic              a_sgn, a_nan, a_inf;
  logic [10:0]       a_sig;
  logic signed [7:0] a_exp;

  assign a_sgn = acc_i[15];
  assign a_nan = (acc_i[14:10] == 5'h1F) && (acc_i[9:0] != 10'h0);
  assign a_inf = (acc_i[14:10] == 5'h1F) && (acc_i[9:0] == 10'h0);
  assign a_sig = (a_nan | a_inf) ? 11'h0 : {(acc_i[14:10] != 5'h00), acc_i[9:0]};
  assign a_exp = (acc_i[14:10] == 5'h00) ? -8'sd14 : $signed({3'b000, acc_i[14:10]}) - 8'sd15;

  logic [15:0] fp_res;

  always_comb begin : fp_path
    logic                    nan, inf_p, inf_n, any_nz, all_neg, sgn;
    int                      top, lsb, sh, lead, e_r, drop;
    logic signed [SUM_W-1:0] total;
    logic        [SUM_W-1:0] al, mag, kept, rem, half;

    // Special values.
    nan   = a_nan;
    inf_p = a_inf & ~a_sgn;
    inf_n = a_inf &  a_sgn;
    for (int k = 0; k < 16; k++) begin
      if (xd[k].nan || wd[k].nan) begin
        nan = 1'b1;
      end else if (xd[k].inf || wd[k].inf) begin
        if ((!xd[k].inf && xd[k].sig == 4'h0) || (!wd[k].inf && wd[k].sig == 4'h0)) nan = 1'b1;
        else if (xd[k].sgn ^ wd[k].sgn) inf_n = 1'b1;
        else inf_p = 1'b1;
      end
    end

    // Exponent extractor: top of the largest nonzero addend (product field 8 bits,
    // FP16 significand 11 bits).
    any_nz  = (a_sig != 11'h0);
    all_neg = a_sgn;
    top     = int'(a_exp) + 1;
    for (int k = 0; k < 16; k++) begin
      all_neg = all_neg & (xd[k].sgn ^ wd[k].sgn);
      if (pp[k] != 10'sd0) begin
        if (!any_nz || int'(xd[k].exp) + int'(wd[k].exp) + 2 > top)
          top = int'(xd[k].exp) + int'(wd[k].exp) + 2;
        any_nz = 1'b1;
      end
    end
    lsb = top - int'(FP_W);

    // Alignment shift of every product (bits below the window are dropped), then an
    // integer sum with no rounding in between.
    sh = int'(a_exp) - 10 - lsb;
    if (sh >= 0) al = SUM_W'(a_sig) << sh;
    else         al = (-sh >= 11) ? '0 : SUM_W'(a_sig >> (-sh));
    total = a_sgn ? -$signed(al) : $signed(al);
    for (int k = 0; k < 16; k++) begin
      sh = int'(xd[k].exp) + int'(wd[k].exp) - 6 - lsb;
      if (sh >= 0) al = SUM_W'(pp[k][7:0]) << sh;
      else         al = (-sh >= 8) ? '0 : SUM_W'(pp[k][7:0] >> (-sh));
      total = (xd[k].sgn ^ wd[k].sgn) ? total - $signed(al) : total + $signed(al);
    end

    // Normalize and round to FP16, ties to even.
    sgn  = total[SUM_W-1];
    mag  = sgn ? SUM_W'(-total) : SUM_W'(total);
    lead = -1;
    for (int i = 0; i < int'(SUM_W); i++) if (mag[i]) lead = i;
    e_r  = (lead + lsb < -14) ? -14 : lead + lsb;
    drop = e_r - 10 - lsb;
    if (drop > 0) begin
      kept = mag >> drop;
      rem  = mag & ((SUM_W'(1) << drop) - SUM_W'(1));
      half = SUM_W'(1) << (drop - 1);
      if (rem > half || (rem == half && kept[0])) kept = kept + SUM_W'(1);
    end else begin
      kept = mag << (-drop);
      rem  = '0;
      half = '0;
    end
    if (kept == SUM_W'(2048)) begin
      kept = SUM_W'(1024);
      e_r  = e_r + 1;
    end

    if (nan || (inf_p && inf_n))    fp_res = 16'h7E00;
    else if (inf_p)                 fp_res = 16'h7C00;
    else if (inf_n)                 fp_res = 16'hFC00;
    else if (!any_nz)               fp_res = all_neg ? 16'h8000 : 16'h0000;
    else if (total == '0)           fp_res = 16'h0000;
    else if (e_r > 15)              fp_res = {sgn, 5'h1F, 10'h000};
    else if (kept >= SUM_W'(1024))  fp_res = {sgn, 5'(e_r + 15), kept[9:0]};
    else                            fp_res = {sgn, 5'h00, kept[9:0]};
  end

  assign acc_o = fp_mode ? {{(ACC_W-16){1'b0}}, fp_res} : int_acc;

endmodule
