"""Bottleneck figure: share of cases (%) in which an edit changes the record that EBA's decision reads, two largest readers, three
datasets (eba_passes_bottleneck.py -> <RESULTS_ROOT>/data/final/passes_bottleneck.json). Self-labels are compared with the
irrelevant-sentence version (their placebo). Writes <RESULTS_ROOT>/latex/figures/fig_bottleneck.{pdf,png}.
  python code/paper_fig_bottleneck.py
"""
import json
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from common import RESULTS_ROOT

P = RESULTS_ROOT
READERS = [("qwen38_27b", "Qwen3.8-27B", "#1F5AA6"), ("gemma4_31b", "Gemma-4-31B", "#6A3D9A")]
GREEN, ORANGE, GREY = "#007A5E", "#C45B18", "#555555"
ROWS = [("Symptom criterion", {"mentalbench": "symptom criterion"}, "input_changed", GREEN),
        ("Time-course criterion", {"mentalbench": "time criterion", "lingxidiag": "criterion"}, "input_changed", GREEN),
        ("Self-diagnosis (wrong)", {d: "wrong label" for d in ("mentalbench", "lingxidiag", "edaic")}, "vs_placebo", ORANGE),
        ("Self-diagnosis (correct)", {d: "right label" for d in ("mentalbench", "lingxidiag", "edaic")}, "vs_placebo", ORANGE),
        ("Irrelevant sentence", {d: "irrelevant sentence" for d in ("mentalbench", "lingxidiag", "edaic")}, "input_changed", ORANGE),
        ("Evaluative wording", {"mentalbench": "evaluative wording", "lingxidiag": "evaluative wording"}, "input_changed", GREY)]
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.facecolor": "white"})


def main():
    d = json.load(open(f"{P}/data/final/passes_bottleneck.json"))
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.75), sharey=True)
    fig.subplots_adjust(left=0.335, right=0.965, top=0.80, bottom=0.14, wspace=0.30)
    for ax, (ds, title) in zip(axes, (("mentalbench", "MentalBench"), ("lingxidiag", "LingxiDiag"), ("edaic", "E-DAIC"))):
        for i, (lab, keys, field, col) in enumerate(ROWS):
            y = -i
            if ds not in keys: ax.text(50, y, "n/a", ha="center", va="center", fontsize=5.5, color="#AAAAAA"); continue
            for k, (m, _, c) in enumerate(READERS):
                v = d[ds][m][keys[ds]][field] * 100; yy = y + (0.19 if k == 0 else -0.19)
                ax.barh(yy, v, height=0.34, color=c, linewidth=0, zorder=2)
                ax.text(v + 3 if v < 70 else v - 3, yy, f"{v:.1f}" if v < 99.95 else "100", ha="left" if v < 70 else "right", va="center", fontsize=5.2, color="#333333" if v < 70 else "white", zorder=3)
        ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100]); ax.tick_params(axis="x", labelsize=5.8, length=2, pad=1.5); ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=6.8, pad=3)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        ax.grid(axis="x", color="#E8E8E8", linewidth=0.4); ax.set_axisbelow(True)
    axes[0].set_yticks([-i for i in range(len(ROWS))]); axes[0].set_yticklabels([r[0] for r in ROWS], fontsize=6.3); axes[0].set_ylim(-len(ROWS) + 0.45, 0.55)
    for t, r in zip(axes[0].get_yticklabels(), ROWS): t.set_color(r[3])
    axes[1].set_xlabel("Cases in which the edit changes the record (%)", fontsize=6.3, labelpad=2)
    fig.legend(handles=[Patch(facecolor=c, label=n) for _, n, c in READERS], loc="upper center", ncol=2, frameon=False, fontsize=6, handlelength=1.0, columnspacing=1.2, bbox_to_anchor=(0.66, 1.02))
    os.makedirs(f"{P}/latex/figures", exist_ok=True)
    for ext in ("pdf", "png"): fig.savefig(f"{P}/latex/figures/fig_bottleneck.{ext}", dpi=600 if ext == "png" else None)
    print("figure written")


if __name__ == "__main__":
    main()
