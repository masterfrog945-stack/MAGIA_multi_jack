"""Tables for the same-layer latency experiment (scripts/layer_latency_rtl.sh and
gvsoc_port/layer_latency_gvsoc.sh): RedMulE cycles of each ResNet-8 convolution GEMM in FP16,
FP8 E4M3, INT8 and INT4, in the RTL testbench and in GVSoC, plus consistency checks against the
ResNet-8 FP16 profile and the analytical estimate (estimate/int8_estimate.txt).

usage: python3 scripts/layer_latency_table.py [BUILD_DIR]     (default build/layer_latency)
"""

import csv
import os
import re
import sys

here = os.path.dirname(os.path.abspath(__file__))
build = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "build", "layer_latency")
FMTS = ["FP16", "FP8", "INT8", "INT4"]
RTL_FMT = {"FP16": "FP16", "E4M3x2": "FP8", "INT8x2": "INT8", "INT4x4": "INT4"}
GV_FMT = {"fp16": "FP16", "e4m3": "FP8", "int8": "INT8", "int4": "INT4"}
LANES = {"FP16": 1, "FP8": 2, "INT8": 2, "INT4": 4}
COUNT = {3: 2}  # node 6 has node 3's shape: it counts twice in the network totals


def read_rtl():
    res = {}
    with open(os.path.join(build, "rtl.csv")) as f:
        for r in csv.DictReader(f):
            key = (int(r["node"]), RTL_FMT[r["format"]])
            res[key] = (int(r["cycles"]) if r["cycles"].isdigit() else None, r["result"] == "PASS")
    return res


def read_gvsoc():
    text = open(os.path.join(build, "gvsoc_run.txt"), encoding="utf-8", errors="replace").read()
    cases = re.findall(r"\[jack\] case \d+ L(\d+) (\w+) (\d+)x(\d+)x(\d+): (\d+) of (\d+) outputs differ", text)
    jobs = re.findall(r"M-N-K \(elements\) (\d+)-(\d+)-(\d+): (\d+) cycles", text)
    assert len(cases) == len(jobs), f"{len(cases)} cases but {len(jobs)} RedMulE jobs in the trace"
    res = {}
    for (node, fmt, m, k, n, bad, _), (jm, jn, jk, cyc) in zip(cases, jobs):
        f = GV_FMT[fmt]
        assert (int(jm), int(jk)) == (int(m), int(n)), "case order and trace order differ"
        assert int(jn) == int(k) // LANES[f], "unexpected element count"
        res[(int(node), f)] = (int(cyc), int(bad) == 0)
    return res


def read_estimate():
    est = {}
    pat = re.compile(r"^\s*(\d+)\s+(\d+)x(\d+)x(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)")
    for line in open(os.path.join(here, "..", "estimate", "int8_estimate.txt")):
        m = pat.match(line)
        if m:
            g = [int(v) for v in m.groups()]
            est[g[0]] = {"shape": (g[1], g[2], g[3]), "RM": g[7], "RM_2": g[9], "RM_4": g[10]}
    return est


def table(title, res, est):
    nodes = sorted({n for n, _ in res})
    lines = [f"### {title}", "",
             "| Node | GEMM M x K x N | FP16 | FP8 E4M3 | INT8 | INT4 | Speedup FP8 / INT8 | Speedup INT4 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    tot = {f: 0 for f in FMTS}
    for n in nodes:
        m, k, nn = est[n]["shape"]
        c = {f: res[(n, f)][0] for f in FMTS}
        for f in FMTS:
            tot[f] += c[f] * COUNT.get(n, 1)
        name = "3 and 6" if n == 3 else str(n)
        lines.append(f"| {name} | {m} x {k} x {nn} | {c['FP16']:,} | {c['FP8']:,} | {c['INT8']:,} | "
                     f"{c['INT4']:,} | {c['FP16'] / c['INT8']:.2f}x | {c['FP16'] / c['INT4']:.2f}x |")
    lines.append(f"| **9 convolutions** | | **{tot['FP16']:,}** | **{tot['FP8']:,}** | **{tot['INT8']:,}** | "
                 f"**{tot['INT4']:,}** | **{tot['FP16'] / tot['INT8']:.2f}x** | **{tot['FP16'] / tot['INT4']:.2f}x** |")
    return lines, tot


def main():
    est = read_estimate()
    out = []
    for title, reader in (("RTL testbench, no memory stalls (cycles per GEMM)", read_rtl),
                          ("GVSoC, MAGIA tile 0 (cycles per GEMM, RedMulE trace)", read_gvsoc)):
        try:
            res = reader()
        except (OSError, AssertionError) as e:
            out += [f"### {title}", "", f"(not available: {e})", ""]
            continue
        lines, _ = table(title, res, est)
        out += lines + [""]
        ok = all(p for _, p in res.values())
        same = all(res[(n, "FP8")][0] == res[(n, "INT8")][0] for n, _ in res)
        out.append(f"- All outputs bit-exact: {'yes' if ok else 'NO'}; FP8 and INT8 take the same cycles "
                   f"in every layer: {'yes' if same else 'no'}")
        if reader is read_gvsoc:
            dprof = [res[(n, "FP16")][0] - est[n]["RM"] for n in est if (n, "FP16") in res]
            d2 = [res[(n, "INT8")][0] - est[n]["RM_2"] for n in est if (n, "INT8") in res]
            d4 = [res[(n, "INT4")][0] - est[n]["RM_4"] for n in est if (n, "INT4") in res]
            out.append(f"- FP16 against the RedMulE cycles in the ResNet-8 profile: differences {dprof}")
            out.append(f"- INT8 against the estimate (RM_2): differences {d2}")
            out.append(f"- INT4 against the estimate (RM_4): differences {d4}")
        out.append("")
    print("\n".join(out))


if __name__ == "__main__":
    main()
