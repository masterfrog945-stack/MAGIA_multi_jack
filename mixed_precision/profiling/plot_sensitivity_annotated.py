"""Annotated layer-sensitivity figure for reports.

Same data as results/layer_sensitivity.png, drawn with the table's sign (negative = accuracy lost)
and with callouts that explain the bars, the black lines and the bars that point right.

    python profiling/plot_sensitivity_annotated.py

Reads results/layer_sensitivity.csv and results/layer_info.json (no PyTorch needed).
Writes results/layer_sensitivity_annotated.png, .svg and .pdf.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.lines import Line2D                   # noqa: E402
from matplotlib.patches import Patch                  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LAYERS = [f"conv_{i}" for i in range(9)]
SERIES = [("FP8", "FP8 E4M3", "#2a78d6"), ("INT8", "INT8 (W8A8)", "#eb6834"), ("INT4", "INT4 (W4A4)", "#1baf7a")]
KIND = {"conv_0": "image input", "conv_3": "shortcut", "conv_6": "shortcut"}
INK, INK2, GRID, SURFACE, WHISKER = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#1f1f1f"
CAP = 6.0                                             # bars longer than this are cut and labelled
H, GAP = 0.24, 0.03                                   # bar height and gap inside a layer group


def minus(text: str) -> str:
    return text.replace("-", "−")


def main():
    rows = list(csv.DictReader((RESULTS / "layer_sensitivity.csv").open()))
    base = next(r for r in rows if r["study"] == "baseline")
    cell = {(r["layer"], r["column"]): r for r in rows if r["study"] == "main"}
    info = {l["layer"]: l for l in json.loads((RESULTS / "layer_info.json").read_text())["layers"]}
    total = sum(l["MACs"] for l in info.values())
    images = int(base["images"])
    base_top1 = float(base["top1_pct"])

    fig = plt.figure(figsize=(13, 8.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax = fig.add_axes([0.27, 0.17, 0.70, 0.66])
    ax.set_facecolor(SURFACE)

    pos = {}
    for j, (col, _, color) in enumerate(SERIES):
        for i, layer in enumerate(LAYERS):
            r = cell[(layer, col)]
            d, e = float(r["delta_pp"]), float(r["ci95_pp"])
            y = i + (j - 1) * (H + GAP)
            pos[(layer, col)] = (y, d, e)
            ax.barh(y, max(d, -CAP), height=H, color=color, zorder=3)
            if d < -CAP:                              # cut bar: value written inside it
                ax.text(-CAP + 0.12, y, minus(f"{d:.2f} pp  (bar cut at -{CAP:.0f} pp)"), va="center",
                        ha="left", fontsize=8, color="white", fontweight="bold", zorder=6)
                continue
            ax.errorbar(d, y, xerr=e, fmt="none", ecolor=WHISKER, elinewidth=1.0, capsize=2.5,
                        capthick=1.0, zorder=5)
            if abs(d) >= 0.5:                         # label only the changes that matter
                if d - e < -CAP + 1.0:                # no room left of the whisker: label inside the bar,
                    ax.text(-0.12, y, minus(f"{d:+.2f}"), va="center", ha="right", fontsize=7.5,
                            color="white", fontweight="bold", zorder=6)   # at the end away from it
                else:
                    ax.text(d - e - 0.08, y, minus(f"{d:+.2f}"), va="center", ha="right", fontsize=7.5,
                            color=INK2, zorder=6)

    # axes, grid, zero line
    ax.set_xlim(-CAP - 0.5, 4.2)
    ax.set_ylim(len(LAYERS) - 0.45, -1.15)
    ax.axvline(0, color=INK, linewidth=1.2, zorder=4)
    ticks = list(range(-6, 5))
    ax.set_xticks(ticks, [("0\n= all-FP16" if t == 0 else minus(f"{t:+d}")) for t in ticks])
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(axis="x", colors=INK2, labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    labels = []
    for layer in LAYERS:
        l = info[layer]
        kind = f" {KIND[layer]}" if layer in KIND else ""
        kernel = l["kernel"].replace("x", "×")
        dot = " · "
        labels.append(f"{layer}{dot}node {l['onnx_node']}{dot}{kernel}/{l['stride'][0]}{kind}"
                      f"{dot}{100 * l['MACs'] / total:.1f} % MACs")
    ax.set_yticks(range(len(LAYERS)), labels, color=INK, fontsize=8.5)
    ax.set_xlabel(f"Change in Top-1 accuracy vs all-FP16, in percentage points (pp).   "
                  f"1 image = {100 / images:.2f} pp", color=INK2, fontsize=9, labelpad=8)

    # direction header above the bars
    ax.text(-0.15, -0.8, "← accuracy lost (fewer images correct)", ha="right", va="center",
            fontsize=9, color=INK, fontweight="bold")
    ax.text(0.15, -0.8, "accuracy gained →", ha="left", va="center", fontsize=9, color=INK,
            fontweight="bold")

    # callouts in the empty space right of zero
    note = dict(fontsize=8.3, color=INK, va="top", ha="left", linespacing=1.35, zorder=7,
                bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor=GRID))
    arrow = dict(arrowstyle="-|>", color=INK2, lw=0.9, shrinkA=2, shrinkB=3)
    ax.text(0.95, -0.25,
            "What one bar means\n"
            "Top-1 of the network with ONLY this layer\n"
            "in this format (other eight layers FP16),\n"
            f"minus all-FP16 Top-1 ({base_top1:.2f} % on {images:,} val\n"
            "images). Negative = accuracy lost.", **note)

    y6, d6, e6 = pos[("conv_6", "INT4")]
    ax.annotate("What the black line means\n"
                "95 % confidence interval of the change\n"
                f"(paired comparison on the same {images:,} images).\n"
                "If it crosses the 0 line, the change may\n"
                "be chance: it is not significant.",
                xy=(d6 + e6, y6), xytext=(0.95, 3.85), arrowprops=arrow, **note)
    ax.annotate("Why some bars point right\n"
                "Rounding flips a few borderline images; for\n"
                "these layers slightly more flipped to the right\n"
                "class than to the wrong one. All such bars are\n"
                f"tiny (≤ +{max(d for _, d, _ in pos.values()):.2f} pp) and their black lines\n"
                "cross 0, so they are noise, not real gains.",
                xy=(d6, y6 + 0.05), xytext=(0.95, 6.55), arrowprops=arrow, **note)

    # title, legend, footnote
    fig.text(0.015, 0.965, "ResNet-8 on CIFAR-10: Top-1 change when one layer at a time is lowered "
             "(the other eight layers stay FP16)", fontsize=12.5, color=INK, fontweight="bold", va="top")
    fig.text(0.015, 0.925, f"Values relative to all-FP16 = {base_top1:.2f} % on {images:,} val images; "
             "same numbers as the sensitivity table (negative = accuracy lost).",
             fontsize=9.5, color=INK2, va="top")
    handles = [Patch(color=c, label=lab) for _, lab, c in SERIES]
    handles.append(Line2D([0], [0], color=WHISKER, lw=1.0, marker="|", markersize=6,
                          label="95 % confidence interval"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.27, 0.835), ncol=4, frameon=False,
               fontsize=9, labelcolor=INK, handlelength=1.6, columnspacing=1.6)
    fig.text(0.015, 0.035,
             "Layer label: name · ONNX node · kernel/stride · share of the network's "
             "multiply-accumulates (MACs).   FP8 E4M3 = 8-bit float with 1 sign, 4 exponent and 3 mantissa bits.\n"
             "W8A8 / W4A4 = 8-bit / 4-bit integer weights and activations.   Post-training fake quantization, "
             "no fine-tuning.   Source: results/layer_sensitivity.csv",
             fontsize=8, color=INK2, va="bottom", linespacing=1.5)

    for ext in ("png", "svg", "pdf"):
        fig.savefig(RESULTS / f"layer_sensitivity_annotated.{ext}", facecolor=SURFACE)
    plt.close(fig)
    print("wrote", RESULTS / "layer_sensitivity_annotated.png")


if __name__ == "__main__":
    main()
