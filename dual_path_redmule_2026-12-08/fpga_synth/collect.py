"""Collect the results of synth.tcl runs (runs/<variant>_dsp<on|off>/) into one table.
Post-route numbers: LUTs, flip-flops, DSP slices, CARRY4, worst slack at the 10 ns clock
and the resulting maximum clock, and Vivado's power estimate (default switching activity).
Written with an AI assistant (Claude).

usage: python collect.py [runs_dir]
"""
import pathlib
import re
import sys

runs = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).with_name("runs"))
PERIOD = 10.0
ORDER = ["unit_int", "unit_full", "unit_16", "ce_fp16", "ce_int", "ce_dual"]
NAMES = {
    "unit_int": "INT8/INT4-only unit (64-bit inputs)",
    "unit_full": "Jack-style unit, 4 modes (128-bit inputs)",
    "unit_16": "Same unit, one 16-bit element (as in a CE)",
    "ce_fp16": "Compute element, FP16 FMA only (7fa9fbe8)",
    "ce_int": "Compute element, FP16 + INT8/INT4",
    "ce_dual": "Compute element, FP16 + INT8/INT4 + FP8",
}


def num(pattern, text, cast=float):
    m = re.search(pattern, text)
    return cast(m.group(1)) if m else None


def parse(d):
    util = (d / "util_route.rpt").read_text(errors="replace") if (d / "util_route.rpt").exists() else ""
    tim = (d / "timing_route.rpt").read_text(errors="replace") if (d / "timing_route.rpt").exists() else ""
    pwr = (d / "power_route.rpt").read_text(errors="replace") if (d / "power_route.rpt").exists() else ""
    r = {
        "lut": num(r"\|\s*Slice LUTs\*?\s*\|\s*(\d+)", util, int),
        "ff": num(r"\|\s*Slice Registers\s*\|\s*(\d+)", util, int),
        "dsp": num(r"\|\s*DSPs\s*\|\s*(\d+)", util, int),
        "carry": num(r"\|\s*CARRY4\s*\|\s*(\d+)", util, int),
        "power": num(r"\|\s*Total On-Chip Power \(W\)\s*\|\s*([\d.]+)", pwr),
        "dyn": num(r"\|\s*Dynamic \(W\)\s*\|\s*([\d.]+)", pwr),
    }
    m = re.search(r"WNS\(ns\)\s+TNS\(ns\).*?\n\s*-+.*?\n\s*(-?[\d.]+)", tim, re.S)
    r["wns"] = float(m.group(1)) if m else None
    r["fmax"] = 1000.0 / (PERIOD - r["wns"]) if r["wns"] is not None else None
    log = (d / "vivado.log").read_text(errors="replace") if (d / "vivado.log").exists() else ""
    r["done"] = "RUN_DONE" in log
    # errors after the script starts (a "Could not open 'C'" line at Vivado start-up is harmless)
    after = log.split("source {", 1)[1] if "source {" in log else log
    r["errors"] = len(re.findall(r"^ERROR:", after, re.M))
    return r


rows = []
for v in ORDER:
    for dsp in ("on", "off"):
        d = runs / f"{v}_dsp{dsp}"
        if d.exists():
            rows.append((v, dsp, parse(d)))

fmt = lambda x, f="{}": "-" if x is None else f.format(x)
print("| Variant | DSP slices | LUTs | Flip-flops | DSPs | CARRY4 | WNS at 10 ns | Max clock | Power (W), total / dynamic | Run |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for v, dsp, r in rows:
    print(f"| {NAMES[v]} | {'allowed' if dsp == 'on' else 'off'} | {fmt(r['lut'], '{:,}')} | {fmt(r['ff'], '{:,}')} | "
          f"{fmt(r['dsp'])} | {fmt(r['carry'])} | {fmt(r['wns'], '{:+.3f} ns')} | {fmt(r['fmax'], '{:.0f} MHz')} | "
          f"{fmt(r['power'], '{:.3f}')} / {fmt(r['dyn'], '{:.3f}')} | {'ok' if r['done'] and not r['errors'] else 'FAILED'} |")
