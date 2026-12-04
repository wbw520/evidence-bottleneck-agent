"""Fig. 1(b): single-prompt influence of each kind of information on MentalBench (set G, 3,086 cases) as a circular chart.
One sector per kind; the wedge is the MEDIAN influence of the eight readers drawn; inside each sector one radial slot per reader (own
colour and marker): filled marker = placebo-subtracted influence I, hollow marker = the raw shift of the edit before the placebo is
subtracted, joined by a thin line. Radius on a square-root scale. Arrows in the labels: higher / lower is better; the expression edits
carry none. Emotional markers: mean of the four marker settings.
Sources in <RESULTS_ROOT>/data/final: raw_shifts_setG.json (paper_raw_shifts.py; its I equals data/table1_influence_setG.json),
markers_mean_setG.json (paper_markers_mean.py). Writes <RESULTS_ROOT>/latex/figures/fig1_ring.{pdf,png}.
Font requirement: the title is set in Liberation Sans Bold, located with `fc-match` (fontconfig and the font must be installed).
  python code/paper_fig1_ring.py
"""
import json
import os
import subprocess
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import RESULTS_ROOT

P = RESULTS_ROOT
GREEN, ORANGE, INK = "#007A5E", "#C45B18", "#252525"
GREY = "#555555"                                    # the expression edits: no better/worse direction, same grey as in the ablation and rewriter figures
UP, DOWN = " $\\uparrow$", " $\\downarrow$"
ROWS = [("symptom criterion", "Symptom\ncriterion" + UP, GREEN), ("time criterion", "Time-course\ncriterion" + UP, GREEN),
        ("wrong label Sd", "Self-diagnosis\n(wrong)" + DOWN, ORANGE), ("right label Sg", "Self-diagnosis\n(correct)" + DOWN, ORANGE),
        ("irrelevant Pi", "Irrelevant\nsentence" + DOWN, ORANGE), ("wording Af", "Evaluative\nwording", GREY), ("markers mean", "Emotional\nmarkers", GREY)]
STYLE = {"qwen38_27b": ("Qwen3.8-27B", "#1F5AA6", "o"), "qwen35": ("Qwen3.5-9B", "#4A90D9", "s"), "gemma4_31b": ("Gemma-4-31B", "#5B2C83", "D"),
         "gemma4_12b": ("Gemma-4-12B", "#8E5DBF", "v"), "llama31": ("Llama-3.1-8B", "#C2378A", "X"), "phi4": ("Phi-4", "#8C564B", "<"),
         "falcon3": ("Falcon3-7B", "#111111", "*"), "gpt_oss_120b": ("gpt-oss-120b", "#E377C2", "p")}      # the eight readers drawn
SHOW = list(STYLE)
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "savefig.facecolor": "white"})


def main():
    R = json.load(open(f"{P}/data/final/raw_shifts_setG.json"))["readers"]; mk = json.load(open(f"{P}/data/final/markers_mean_setG.json"))["readers"]
    for m in R: R[m]["markers mean"] = {"I": mk[m]["value"], "raw": mk[m]["raw"]}
    fig = plt.figure(figsize=(3.5, 3.25)); ax = fig.add_axes([0.155, 0.168, 0.69, 0.743], projection="polar")
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    f = np.sqrt; base = 1.35; RMAX = 12.3; gap = np.deg2rad(14); n = len(ROWS); w = (2 * np.pi - 2 * gap) / n
    start = gap / 2; centers = []
    for i in range(n):
        if i == 2: start += gap                       # larger gap between clinical evidence and non-clinical information
        centers.append(start + w / 2); start += w
    for r in (1, 4, 9):                                # reference rings
        ax.plot(np.linspace(0, 2 * np.pi, 361), np.full(361, base + f(r)), color="#E3E3E3", linewidth=0.5, zorder=0)
        ax.text(0, base + f(r), str(r), ha="center", va="center", fontsize=5.5, color="#888888", zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
    for (k, lab, col), th in zip(ROWS, centers):
        med = float(np.median([R[m][k]["I"] for m in SHOW]))        # the wedge: MEDIAN of the eight readers drawn
        ax.bar(th, f(med), width=w * 0.92, bottom=base, color=col, alpha=0.30, linewidth=0, zorder=1)
        ax.plot(np.linspace(th - w * 0.46, th + w * 0.46, 30), np.full(30, base + f(med)), color=col, linewidth=1.3, solid_capstyle="butt", zorder=2)   # the median itself
        ang = th + np.linspace(-w * 0.36, w * 0.36, len(SHOW))
        for a, m in zip(ang, SHOW):
            _, mc, mm = STYLE[m]; I, raw = R[m][k]["I"], R[m][k]["raw"]; s = 3.4 if mm == "*" else 2.7
            ax.plot([a, a], [base + f(I), base + f(raw)], color=mc, linewidth=0.5, alpha=0.7, zorder=3)
            ax.plot(a, base + f(raw), marker=mm, markersize=s, markerfacecolor="white", markeredgecolor=mc, markeredgewidth=0.5, linestyle="none", zorder=4, clip_on=False)
            ax.plot(a, base + f(I), marker=mm, markersize=s, markerfacecolor=mc, markeredgecolor="#333333", markeredgewidth=0.2, linestyle="none", zorder=5, clip_on=False)
        cy = np.cos(th); va = "bottom" if cy > 0.3 else ("top" if cy < -0.3 else "center")      # labels sit just outside the ring: above it, below it, or beside it
        sx = np.sin(th); ha = "center" if (va == "center" or abs(sx) < 0.3) else ("left" if sx > 0 else "right")      # diagonal labels grow away from the ring, so no marker sits under them
        ax.text(th, base + f(RMAX) + (0.12 if va != "center" else 0.62), lab, ha=ha, va=va, fontsize=6.2, color=col, fontweight="bold", linespacing=0.95, multialignment="center")
    for a0, a1, col in ((centers[0] - w / 2, centers[1] + w / 2, GREEN), (centers[2] - w / 2, centers[4] + w / 2, ORANGE), (centers[5] - w / 2, centers[6] + w / 2, GREY)):   # group arcs inside the wedges
        ax.plot(np.linspace(a0, a1, 100), np.full(100, base - 0.14), color=col, linewidth=1.6, solid_capstyle="butt", zorder=3)
    ax.text(0, 0, "Influence $I$\n(log-odds)", ha="center", va="center", fontsize=5.8, color=INK, linespacing=1.0)
    ax.set_ylim(0, base + f(RMAX) + 0.15); ax.set_yticks([]); ax.set_xticks([]); ax.spines["polar"].set_visible(False); ax.grid(False)
    models = [Line2D([], [], marker=STYLE[m][2], linestyle="none", markerfacecolor=STYLE[m][1], markeredgecolor="#333333", markeredgewidth=0.2,
                     markersize=3.6 if STYLE[m][2] == "*" else 3.0, label=STYLE[m][0]) for m in SHOW]
    fig.legend(handles=models, loc="lower center", ncol=4, frameon=False, fontsize=5.6, handlelength=0.8, columnspacing=0.7, handletextpad=0.25, labelspacing=0.25, bbox_to_anchor=(0.5, 0.030))
    keys = [Line2D([], [], marker="o", linestyle="none", markerfacecolor="#555555", markeredgecolor="#333333", markeredgewidth=0.2, markersize=3.0, label="placebo subtracted ($I$)"),
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor="#555555", markeredgewidth=0.5, markersize=3.0, label="raw shift of the edit"),
            Patch(facecolor="#999999", alpha=0.45, label="median $I$ of the 8 LLMs")]
    fig.legend(handles=keys, loc="lower center", ncol=3, frameon=False, fontsize=5.6, handlelength=0.9, columnspacing=0.8, handletextpad=0.3, bbox_to_anchor=(0.5, -0.016))
    fig.text(0.012, 0.99, "(b)", ha="left", va="top", fontsize=8, fontweight="bold", color=INK)
    title_font = mpl.font_manager.FontProperties(
        fname=subprocess.check_output(["fc-match", "-f", "%{file}", "Liberation Sans:bold"], text=True).strip(),
        size=12 * 252 / 374)
    fig.text(39 / 374, 0.99, "Influence of seven information types", ha="left", va="top",
             fontproperties=title_font, color="#23384A")
    os.makedirs(f"{P}/latex/figures", exist_ok=True)
    for ext in ("pdf", "png"): fig.savefig(f"{P}/latex/figures/fig1_ring.{ext}", dpi=600 if ext == "png" else None)
    print("medians of the eight:", {k: round(float(np.median([R[m][k]["I"] for m in SHOW])), 2) for k, _, _ in ROWS}); print("raw marker shifts:", sorted(round(R[m]["markers mean"]["raw"], 2) for m in SHOW))


if __name__ == "__main__":
    main()
