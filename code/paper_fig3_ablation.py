"""Ablation figure: component ablation of EBA on MentalBench (set G, 3,086 cases), four readers, accuracy and the influence of six kinds of
information, with 95% bootstrap intervals. Three stages from the profiles of paper_table_influence.py in <RESULTS_ROOT>/data: SP = single
prompt (table1_influence_setG.json), DS = the decision step alone (final/table_mb_lever2_setG.json), EBA = decision step + differential
rule (final/table_mb_eba_setG.json). Writes <RESULTS_ROOT>/latex/figures/fig3_ablation.{pdf,png}.
  python code/paper_fig3_ablation.py
"""
import json
import math
import os

import matplotlib as mpl
import matplotlib.patches  # noqa: F401  (legend patch)
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401  (tick locators)
from matplotlib.lines import Line2D

from common import RESULTS_ROOT

P = RESULTS_ROOT
OUT = f"{P}/latex/figures/fig3_ablation"
STAGES = [("single", "SP"), ("lever2", "DS"), ("eba", "EBA")]      # SP single prompt, DS decision step (explained in the legend)
METRICS = [("accuracy", "Accuracy", "+", "#3A3A3A"), ("symptom criterion", "Symptom\ncriterion", "+", "#007A5E"),
           ("time criterion", "Time-course\ncriterion", "+", "#007A5E"), ("wrong label Sd", "Self-diagnosis\n(wrong)", "-", "#C45B18"),
           ("right label Sg", "Self-diagnosis\n(correct)", "-", "#C45B18"),
           ("irrelevant Pi", "Irrelevant\nsentence", "-", "#C45B18"),
           ("wording Af", "Evaluative\nwording", "", "#555555")]      # expression edit: last, no better/worse arrow; two large readers only under EBA
READERS = [("qwen38_27b", "Qwen3.8-27B", "#1F5AA6", "o"), ("gemma4_31b", "Gemma-4-31B", "#6A3D9A", "D"),
           ("qwen35", "Qwen3.5-9B", "#5BA3D9", "s"), ("gemma4_12b", "Gemma-4-12B", "#C2378A", "^")]      # large readers first, as in the tables

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "pdf.fonttype": 42, "savefig.facecolor": "white"})


def load():
    data = {"single": json.load(open(f"{P}/data/table1_influence_setG.json"))["readers"]}
    for s in ("lever2", "eba"):                                       # paper_table_influence.py --root <OUT_ROOT>/E014_eba_final/mb
        data[s] = json.load(open(f"{P}/data/final/table_mb_{s}_setG.json"))["readers"]
        for m in ("qwen35", "gemma4_12b"):                            # EBA was not run on the wording versions for the 9B / 12B readers
            if m in data[s]: data[s][m]["wording Af"] = {"value": None, "ci": [0, 0]}
    return data


def main():
    data = load()
    fig, axes = plt.subplots(1, len(METRICS), figsize=(7.16, 1.55))         # full width, one row
    fig.subplots_adjust(left=0.042, right=0.998, top=0.70, bottom=0.13, wspace=0.30)
    dodge = {m: (i - 1.5) * 0.09 for i, (m, *_) in enumerate(READERS)}
    for ax, (key, title, direction, colour) in zip(axes, METRICS):
        for m, name, c, mk in READERS:
            xs, ys, lo, hi = [], [], [], []
            for i, (s, _) in enumerate(STAGES):
                v = data[s][m][key]
                if v["value"] is None or (isinstance(v["value"], float) and math.isnan(v["value"])):
                    xs.append(math.nan); ys.append(math.nan); lo.append(0); hi.append(0); continue
                xs.append(i + dodge[m]); ys.append(v["value"]); lo.append(v["value"] - v["ci"][0]); hi.append(v["ci"][1] - v["value"])
            ax.errorbar(xs, ys, yerr=[lo, hi], color=c, marker=mk, markersize=3.2, linewidth=0.9, elinewidth=0.6, capsize=0,
                        markeredgewidth=0, zorder=3)
        ax.set_title(title + ({"+": " $\\uparrow$", "-": " $\\downarrow$"}.get(direction, "")), color=colour, fontsize=6.3, fontweight="bold", pad=3,
                     linespacing=1.0)
        ax.set_xticks(range(len(STAGES)))
        ax.set_xticklabels([lab for _, lab in STAGES], fontsize=5.5)
        ax.tick_params(axis="y", labelsize=5.5, pad=1.5)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_xlim(-0.4, len(STAGES) - 0.6)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f" if key == "accuracy" else "%g"))
        ax.axvspan(0.5, 1.5, color="#E8EEF6", zorder=0, linewidth=0)      # the decision step
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color="#E5E5E5", linewidth=0.45); ax.set_axisbelow(True)
        if key != "accuracy":
            ax.set_ylim(bottom=0)
    handles = [Line2D([], [], color=c, marker=mk, markersize=3.6, linewidth=0.9, markeredgewidth=0, label=name) for _, name, c, mk in READERS]
    handles += [mpl.patches.Patch(facecolor="#E8EEF6", label="DS: decision step"),
                Line2D([], [], linestyle="none", label="SP: single prompt;  EBA = DS + differential rule")]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, handlelength=1.4, fontsize=6, columnspacing=1.2,
               bbox_to_anchor=(0.52, 1.0), handletextpad=0.4)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=600); plt.close(fig)


if __name__ == "__main__":
    main()
