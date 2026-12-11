// Verilator testbench for jack_unit: replays the vectors written by
// model/check_and_vectors.py and compares acc_o bit for bit.
//
// usage: Vjack_unit [vector_file]

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "Vjack_unit.h"
#include "verilated.h"

// Parse a 32-digit hex string into four 32-bit words, least significant first.
static void parse128(const char *hex, uint32_t out[4]) {
  for (int w = 0; w < 4; w++) {
    char part[9];
    std::memcpy(part, hex + 24 - 8 * w, 8);
    part[8] = '\0';
    out[w] = static_cast<uint32_t>(std::strtoul(part, nullptr, 16));
  }
}

int main(int argc, char **argv) {
  const char *path = (argc > 1) ? argv[1] : "vectors/jack_vectors.txt";
  FILE *f = std::fopen(path, "r");
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path);
    return 2;
  }

  VerilatedContext ctx;
  Vjack_unit dut{&ctx};

  static const char *names[4] = {"INT8", "INT4", "FP8 E4M3", "FP8 E5M2"};
  unsigned mode, xs, ws;
  char xh[33], wh[33];
  uint32_t acc, exp, xw[4], ww[4];
  long n = 0, bad = 0, per_mode[4] = {0, 0, 0, 0};

  while (std::fscanf(f, "%u %u %u %32s %32s %" SCNx32 " %" SCNx32, &mode, &xs, &ws, xh, wh,
                     &acc, &exp) == 7) {
    if (std::strlen(xh) != 32 || std::strlen(wh) != 32 || mode > 3) {
      std::fprintf(stderr, "bad vector on line %ld\n", n + 1);
      return 2;
    }
    parse128(xh, xw);
    parse128(wh, ww);
    dut.mode_i = mode;
    dut.x_signed_i = xs;
    dut.w_signed_i = ws;
    for (int w = 0; w < 4; w++) {
      dut.x_i[w] = xw[w];
      dut.w_i[w] = ww[w];
    }
    dut.acc_i = acc;
    dut.eval();
    const uint32_t got = static_cast<uint32_t>(dut.acc_o);
    if (got != exp) {
      if (bad < 10)
        std::fprintf(stderr, "MISMATCH line %ld (%s): x=%s w=%s acc=%08x got=%08x exp=%08x\n",
                     n + 1, names[mode], xh, wh, acc, got, exp);
      bad++;
    }
    per_mode[mode]++;
    n++;
  }
  std::fclose(f);
  dut.final();

  std::printf("%ld vectors (%ld INT8, %ld INT4, %ld FP8 E4M3, %ld FP8 E5M2), %ld mismatches\n", n,
              per_mode[0], per_mode[1], per_mode[2], per_mode[3], bad);
  return (bad || n == 0) ? 1 : 0;
}
