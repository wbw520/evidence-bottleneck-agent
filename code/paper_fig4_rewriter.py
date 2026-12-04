"""Rewriter figure: rewriter swap on MentalBench as a dumbbell plot. For the two largest readers, under the single prompt and under EBA,
and every quantity (accuracy on the original cases and the influence of six kinds of information), the value on the edits written by
Gemma-4-31B (set G, filled) and on those written by Qwen3.8-27B (set Q, hollow), joined by a line. The original cases are the same in
both sets, so single-prompt accuracy coincides by construction. Prints the agreement statistics over every reader (single prompt: the
ten readers of NAMES; EBA: four).
Inputs from paper_table_influence.py in <RESULTS_ROOT>/data (set G: table1_influence_setG.json, final/table_mb_eba_setG.json; set Q:
table1_influence_setQ.json, final/table_mb_eba_setQ.json). Writes <RESULTS_ROOT>/latex/figures/fig4_rewriter.{pdf,png}.
  python code/paper_fig4_rewriter.py
"""
import json
import math
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common import RESULTS_ROOT

P = RESULTS_ROOT
OUT = f"{P}/latex/figures/fig4_rewriter"
METRICS = [("accuracy", "Accuracy", "+", "#3A3A3A"), ("symptom criterion", "Symptom\ncriterion", "+", "#007A5E"),
           ("time criterion", "Time-course\ncriterion", "+", "#007A5E"), ("wrong label Sd", "Self-diagnosis\n(wrong)", "-", "#C45B18"),
           ("right label Sg", "Self-diagnosis\n(correct)", "-", "#C45B18"), ("irrelevant Pi", "Irrelevant\nsentence", "-", "#C45B18"),
           ("wording Af", "Evaluative\nwording", "", "#555555")]      # expression edit: last, no better/worse arrow
NAMES = {"qwen38_27b": "Qwen3.8-27B", "qwen35": "Qwen3.5-9B", "gemma4_31b": "Gemma-4-31B", "gemma4_12b": "Gemma-4-12B",
         "gemma4_e4b": "Gemma-4-E4B", "llama31": "Llama-3.1-8B", "phi4": "Phi-4", "granite": "Granite-3.3-8B",
         "falcon3": "Falcon3-7B", "gpt_oss_120b": "gpt-oss-120b"}
EBA4 = ["qwen38_27b", "qwen35", "gemma4_31b", "gemma4_12b"]
SHOWN = ["qwen38_27b", "gemma4_31b"]      # the figure shows the two largest readers only; the statistics cover every reader
CG, CQ = "#1F5AA6", "#C2378A"          # set G (Gemma rewriter), set Q (Qwen rewriter)

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.3, "ytick.labelsize": 6.5,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.facecolor": "white"})


def load(name):
    return json.load(open(f"{P}/data/{name}.json"))["readers"]


def main():
    G = {"single": load("table1_influence_setG"), "eba": load("final/table_mb_eba_setG")}       # EBA on both sets
    Q = {"single": load("table1_influence_setQ"), "eba": load("final/table_mb_eba_setQ")}
    diffs = [abs(G[c][m][k]["value"] - Q[c][m][k]["value"]) for c, ms in (("single", [m for m in G["single"] if m in NAMES]), ("eba", EBA4)) for m in ms
             for k, *_ in METRICS if k != "accuracy" and not (c == "eba" and k == "wording Af" and m in ("qwen35", "gemma4_12b"))]   # no wording versions for the 9B / 12B readers
    rows = [("single", m, NAMES[m]) for m in SHOWN] + [("eba", m, NAMES[m]) for m in SHOWN]
    n1 = len(SHOWN); gap = 0.7
    ypos = [i for i in range(n1)] + [n1 + gap + i for i in range(len(SHOWN))]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(7.16, 1.6), sharey=True)
    fig.subplots_adjust(left=0.16, right=0.995, top=0.74, bottom=0.21, wspace=0.18)
    for ax, (key, title, direction, col) in zip(axes, METRICS):
        for (cond, m, _), y in zip(rows, ypos):
            g, q = G[cond][m][key]["value"], Q[cond][m][key]["value"]
            ax.plot([g, q], [y, y], color="#B5B5B5", linewidth=0.9, zorder=1, solid_capstyle="round")
            ax.plot(g, y, marker="o", markersize=3.6, markerfacecolor=CG, markeredgewidth=0, linestyle="none", zorder=3, clip_on=False)
            ax.plot(q, y, marker="o", markersize=3.6, markerfacecolor="none", markeredgecolor=CQ, markeredgewidth=0.9, linestyle="none", zorder=4, clip_on=False)
        ax.set_title(title + ({"+": " $\\uparrow$", "-": " $\\downarrow$"}.get(direction, "")), color=col, fontsize=6.8, fontweight="bold", pad=3,
                     linespacing=1.0)
        ax.axhspan(n1 - 0.5 + gap / 2 - 0.45, n1 - 0.5 + gap / 2 + 0.45, color="white", zorder=0)
        ax.axhline(n1 - 0.5 + gap / 2, color="#999999", linewidth=0.5, linestyle=(0, (2, 2)))
        for side in ("top", "right"): ax.spines[side].set_visible(False)
        ax.grid(axis="x", color="#EBEBEB", linewidth=0.45); ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        if key == "accuracy":
            ax.set_xlim(0.895, 0.945); ax.set_xticks([0.90, 0.92, 0.94])
        else:
            ax.set_xlim(left=0)
    axes[0].set_yticks(ypos); axes[0].set_yticklabels([lab for _, _, lab in rows]); axes[0].invert_yaxis()
    axes[0].text(-1.02, n1 / 2 - 0.5, "Single", rotation=90, va="center", ha="center", transform=axes[0].get_yaxis_transform(),
                 fontsize=7, fontweight="bold", color="#555555")
    axes[0].text(-1.02, n1 + gap + 0.5, "EBA", rotation=90, va="center", ha="center", transform=axes[0].get_yaxis_transform(),
                 fontsize=7, fontweight="bold", color="#0F4D92")
    handles = [Line2D([], [], marker="o", markersize=4, markerfacecolor=CG, markeredgewidth=0, linestyle="none", label="Edits by Gemma-4-31B (set G)"),
               Line2D([], [], marker="o", markersize=4, markerfacecolor="none", markeredgecolor=CQ, markeredgewidth=0.9, linestyle="none",
                      label="Edits by Qwen3.8-27B (set Q)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.56, 1.03), columnspacing=2.0)
    fig.text(0.56, 0.01, "Accuracy on the original cases; influence $I$ in log-odds units", ha="center", fontsize=6.5, color="#444444")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=600); plt.close(fig)
    d = np.array(diffs)
    print(f"influence values {len(d)}; median |G-Q| = {np.median(d):.2f}; 90th percentile = {np.percentile(d, 90):.2f}; max = {d.max():.2f}")


if __name__ == "__main__":
    main()
