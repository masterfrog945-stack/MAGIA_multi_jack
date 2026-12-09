"""Bound the CV32E40P tracer queue in an isolated MAGIA Verilator tree.

Under Verilator 5.052, the tracer's retire loop stops at an early load
(`wait(trace_retire.retire != 0)` never wakes), while the EX stage keeps
pushing one instruction object per instruction. The queue then grows by about
3 KB per clock cycle (21.9 GB after the 37 ms W4A4 run) and several runs in
parallel exhaust WSL memory. The tracer is a passive monitor, so capping the
queue does not change DUT timing; it only drops trace lines after the stall.
"""
import argparse
from pathlib import Path

OLD = "trace_q.push_back(new_instr);"
NEW = "if (trace_q.size() < 64) trace_q.push_back(new_instr);  // MAGIA verilator: bounded"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rtl", type=Path)
    args = parser.parse_args()
    tracer = args.rtl / "target/verilator/src/cv32e40p_tracer.sv"
    text = tracer.read_text(encoding="utf-8")
    if NEW in text:
        return
    if text.count(OLD) != 2:
        raise ValueError(f"Unexpected tracer source: {tracer}")
    tracer.write_text(text.replace(OLD, NEW), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
