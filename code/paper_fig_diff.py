"""Paired-difference figure: EBA minus the single prompt on every metric, three datasets, as a single-column matrix.
Rows: dataset x reader; columns: metrics. Each cell prints the paired difference (accuracy: 3 decimals; influence I:
2 decimals), in bold when its 95% bootstrap interval excludes zero. Cell colour: blue when the change goes in the desired direction
(accuracy and criterion influence up; self-label and irrelevant-sentence influence down), red when it goes the other way, grey for
evaluative wording (no direction); intensity = |difference| relative to the column's largest.
Sources in <RESULTS_ROOT>/data/final: mb_eba_vs_single_setG.json (eba_final_eval_mb.py), lx_eba_vs_single.json (eba_final_eval_lx.py),
ed_eba_vs_single_test.json (eba_final_eval_ed.py). Writes <RESULTS_ROOT>/latex/figures/fig_diff.{pdf,png}.
  python code/paper_fig_diff.py
"""
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

from common import RESULTS_ROOT

P = RESULTS_ROOT
OUT = f"{P}/latex/figures/fig_diff"
METRICS = [("acc", "Acc.", "+"), ("sym", "Sympt.", "+"), ("time", "Time", "+"), ("wrong", "Wrong", "-"), ("right", "Correct", "-"), ("irr", "Irrel.", "-"), ("word", "Word.", "")]
ARROW = {"+": "\n$\\uparrow$", "-": "\n$\\downarrow$", "": "\n"}
READERS = [("qwen38_27b", "Qwen3.8-27B"), ("gemma4_31b", "Gemma-4-31B"), ("qwen35", "Qwen3.5-9B"), ("gemma4_12b", "Gemma-4-12B")]
NAME = dict(READERS); R4 = [r[0] for r in READERS]; R2 = R4[:2]
BETTER, WORSE, NEUTRAL = "#2F6DB5", "#C8502B", "#777777"

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "savefig.facecolor": "white"})


def ld(f): return json.load(open(f"{P}/data/final/{f}"))["readers"]


def load():
    """-> rows [(dataset, reader)], D[(dataset, reader)][metric] = (diff, lo, hi) or None."""
    D = {}
    mb = ld("mb_eba_vs_single_setG.json")
    K = {"sym": "symptom criterion", "time": "time criterion", "wrong": "wrong label Sd", "right": "right label Sg", "irr": "irrelevant Pi", "word": "wording Af"}
    for m in R4:
        r = mb[m]; d = {"acc": (r["accuracy"]["diff"], *r["accuracy"]["diff_ci"])}
        for k, v in K.items():
            d[k] = (r[v]["diff_I"][0], *r[v]["diff_I"][1]) if v in r and not (k == "word" and m in ("qwen35", "gemma4_12b")) else None
        D[("MentalBench", m)] = d
    lx = ld("lx_eba_vs_single.json")
    K = {"time": "criterion C-", "wrong": "wrong label Sd", "right": "right label Sg", "irr": "irrelevant Pi raw", "word": "wording Af"}
    for m in R4:
        r = lx[f"{m}/t12"]; d = {"acc": (r["acc"]["diff"], *r["acc"]["diff_ci"]), "sym": None}
        for k, v in K.items(): d[k] = (r[v]["diff_I"][0], *r[v]["diff_I"][1]) if v in r else None
        D[("LingxiDiag", m)] = d
    ed = ld("ed_eba_vs_single_test.json")
    K = {"wrong": "wrong label-only Sdl", "right": "right label-only Sgl", "irr": "irrelevant Pi raw"}
    for m in R2:
        r = ed[m]; d = {"acc": (r["acc"]["diff"], *r["acc"]["diff_ci"]), "sym": None, "time": None, "word": None}
        for k, v in K.items(): d[k] = (r[v]["diff_I"][0], *r[v]["diff_I"][1])
        D[("E-DAIC", m)] = d
    return D


def tint(base, a):
    """base colour mixed with white; a in [0, 1]."""
    r, g, b = to_rgb(base); return (1 - a * (1 - r), 1 - a * (1 - g), 1 - a * (1 - b))


def main():
    D = load(); groups = [("MentalBench", R4), ("LingxiDiag", R4), ("E-DAIC", R2)]
    rows = [(ds, m) for ds, ms in groups for m in ms]
    nr, nc = len(rows), len(METRICS); gap = 0.45
    ypos = []; y = 0.0
    for ds, ms in groups:
        for m in ms: ypos.append(y); y += 1
        y += gap
    H = y - gap
    fig, ax = plt.subplots(figsize=(3.5, 0.2 * H + 0.42))
    fig.subplots_adjust(left=0.27, right=0.995, top=0.995, bottom=0.005)
    colmax = {k: max(abs(D[r][k][0]) for r in rows if D[r].get(k)) for k, _, _ in METRICS}
    for (ds, m), yy in zip(rows, ypos):
        for ci, (k, lab, direction) in enumerate(METRICS):
            v = D[(ds, m)].get(k)
            if v is None:
                ax.add_patch(mpl.patches.Rectangle((ci, yy), 1, 1, facecolor="#F4F4F4", edgecolor="white", linewidth=1.2))
                ax.text(ci + 0.5, yy + 0.5, "–", ha="center", va="center", fontsize=6.5, color="#AAAAAA"); continue
            val, lo, hi = v; sig = lo > 0 or hi < 0
            good = None if direction == "" or abs(val) < 5e-4 else (val > 0) == (direction == "+")
            base = NEUTRAL if good is None else (BETTER if good else WORSE)
            a = 0.12 + 0.78 * (abs(val) / colmax[k]) ** 0.6 if colmax[k] else 0.12
            ax.add_patch(mpl.patches.Rectangle((ci, yy), 1, 1, facecolor=tint(base, a), edgecolor="white", linewidth=1.2))
            txt = (f"{val:+.3f}" if k == "acc" else f"{val:+.2f}").replace("-", "−")
            ax.text(ci + 0.5, yy + 0.5, txt, ha="center", va="center", fontsize=5.7, fontweight="bold" if sig else "normal",
                    color="white" if a > 0.62 else "#222222")
    # row labels and group labels
    for (ds, m), yy in zip(rows, ypos):
        ax.text(-0.02, yy + 0.5, NAME[m], ha="right", va="center", fontsize=6.0, transform=ax.get_yaxis_transform())
    y0 = 0.0
    for ds, ms in groups:
        ax.text(-0.33, y0 + len(ms) / 2, ds, ha="center", va="center", fontsize=6.2, fontweight="bold", rotation=90, color="#333333", transform=ax.get_yaxis_transform())
        y0 += len(ms) + gap
    for ci, (k, lab, direction) in enumerate(METRICS):
        ax.text(ci + 0.5, -0.15, lab + ARROW[direction], ha="center", va="bottom", fontsize=6.0, fontweight="bold", linespacing=0.95,
                color={"+": "#007A5E", "-": "#C45B18", "": "#555555"}[direction])
    ax.set_xlim(0, nc); ax.set_ylim(H, -1.25); ax.axis("off")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=600); plt.close(fig)
    print("figure written")


if __name__ == "__main__":
    main()
