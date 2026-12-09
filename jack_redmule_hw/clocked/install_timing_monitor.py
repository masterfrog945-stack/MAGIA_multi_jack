"""Install a clock-edge monitor in the isolated MAGIA Verilator testbench."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rtl", type=Path)
    args = parser.parse_args()
    vip = args.rtl / "target/verilator/src/magia_vip.sv"
    text = vip.read_text(encoding="utf-8")
    if "JACK_RTL_INTERVAL" in text:
        return
    anchor = "      bit stderr_ready = 0;\n"
    if text.count(anchor) != 1:
        raise ValueError("Could not locate MAGIA's simulation UART monitor")
    text = text.replace(anchor, anchor + "      time jack_start;\n      bit jack_running;\n")

    begin = "          if (tile_observe[i*magia_tb_pkg::N_TILES_X+j].axi_w_data[7:0] == 10)"
    end = "          stdio_ready = 1'b0;"
    start_at = text.index(begin)
    end_at = text.index(end, start_at)
    write_char = text[start_at:end_at]
    replacement = """          case (tile_observe[i*magia_tb_pkg::N_TILES_X+j].axi_w_data[7:0])
            8'h01: begin
              if (jack_running) $fatal(1, "Duplicate Jack timing start");
              jack_start = $time;
              jack_running = 1'b1;
              $display("JACK_RTL_START tile=%0d tick=%0d", i*magia_tb_pkg::N_TILES_X+j, $time);
            end
            8'h02: begin
              if (!jack_running) $fatal(1, "Jack timing end without start");
              $display("JACK_RTL_INTERVAL tile=%0d cycles=%0d", i*magia_tb_pkg::N_TILES_X+j,
                       ($time - jack_start) / CLK_PERIOD);
              jack_running = 1'b0;
            end
            default: begin
""" + "".join("    " + line for line in write_char.splitlines(keepends=True)) + """            end
          endcase
"""
    vip.write_text(text[:start_at] + replacement + text[end_at:], encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
