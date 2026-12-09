"""Install a passive RedMulE job monitor in an isolated MAGIA tile.

Every time a tile's RedMulE finishes a job, the simulator prints

    REDMULE_JOB tile=<mhartid> start=<tile cycle> cycles=<busy cycles>

where <busy cycles> counts the cycles with redmule_busy high, exactly like the
"hwpe cycles" counter of RedMulE's own testbench (target/sim/src/redmule_tb.sv).
The monitor only reads signals, so it does not change the DUT's timing.
"""
import argparse
from pathlib import Path

MARK = "REDMULE_JOB"
BLOCK = """
`ifdef VERILATOR   // MAGIA's Verilator build defines SYNTHESIS, so do not guard on it
  // Thesis timing monitor (install_redmule_monitor.py): RedMulE busy cycles per job.
  logic        rm_mon_busy_q;
  logic [63:0] rm_mon_cycle_q, rm_mon_start_q, rm_mon_busy_cnt_q;
  always_ff @(posedge sys_clk or negedge rst_ni) begin   // RedMulE's clock
    if (!rst_ni) begin
      rm_mon_busy_q     <= 1'b0;
      rm_mon_cycle_q    <= '0;
      rm_mon_start_q    <= '0;
      rm_mon_busy_cnt_q <= '0;
    end else begin
      rm_mon_cycle_q <= rm_mon_cycle_q + 64'd1;
      rm_mon_busy_q  <= redmule_busy;
      if (redmule_busy && !rm_mon_busy_q) begin
        rm_mon_start_q    <= rm_mon_cycle_q;
        rm_mon_busy_cnt_q <= 64'd1;
      end else if (redmule_busy) begin
        rm_mon_busy_cnt_q <= rm_mon_busy_cnt_q + 64'd1;
      end
      if (!redmule_busy && rm_mon_busy_q)
        $display("REDMULE_JOB tile=%0d start=%0d cycles=%0d", mhartid_i, rm_mon_start_q,
                 rm_mon_busy_cnt_q);
    end
  end
`endif
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rtl", type=Path)
    args = parser.parse_args()
    tile = args.rtl / "hw/tile/magia_tile.sv"
    text = tile.read_text(encoding="utf-8")
    old_guard = "`ifndef SYNTHESIS\n  // Thesis timing monitor"
    if old_guard in text:   # first version: compiled out by MAGIA's +define+SYNTHESIS
        text = text.replace(old_guard, BLOCK.split("\n", 2)[1] + "\n  // Thesis timing monitor")
        tile.write_text(text, encoding="utf-8", newline="\n")
    if MARK in text:
        return
    if text.count("endmodule") != 1 or text.count("logic                                  redmule_busy;") != 1:
        raise ValueError(f"Unexpected tile source: {tile}")
    at = text.rindex("endmodule")
    tile.write_text(text[:at] + BLOCK + "\n" + text[at:], encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
