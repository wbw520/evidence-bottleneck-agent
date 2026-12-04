"""Emotion figure: the expression edits on MentalBench (set G) and LingxiDiag (12-class) under the single prompt and under EBA, four
readers. For every expression edit the figure shows the raw root-mean-square shift of the gold log-odds caused by the edit, the shift
caused by its matched placebo, and the placebo-subtracted influence I = sqrt(max(0, MS(edit) - MS(placebo))) with its 95% bootstrap
interval (1,000 resamples over cases, seed 20261004); the placebo-subtracted flip rate is written to the JSON for the text. Versions: MentalBench A-- (markers removed and emphatic phrasing
flattened) vs N, A- (markers removed) vs Ps, A+ (markers added) vs Ps, A++ (double dose) vs Ps2, Af (evaluative wording) vs Nl;
LingxiDiag the model-written A--r vs Nr, A-r vs Psr, A+r vs Psr, A++r vs Ps2r, Af vs Nl. EBA is shown for the wording edit only
(on MentalBench for the two largest readers).
Sources below <OUT_ROOT>: E003 (single prompt, set G), E014_eba_final/mb (EBA), E007_lingxi12/eval_mainG (single prompt),
E014_eba_final/lx (EBA). Writes <RESULTS_ROOT>/latex/figures/fig_emotion.{pdf,png} and <RESULTS_ROOT>/data/final/emotion_fig.json.
  python code/paper_fig_emotion.py [--boot 1000]
"""
import argparse, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_ROOT, RESULTS_ROOT, read_jsonl
import matplotlib as mpl
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

O = OUT_ROOT; P = RESULTS_ROOT
E3 = f"{O}/E003"; E14 = f"{O}/E014_eba_final"; LXV = f"{O}/E007_lingxi12/eval_mainG"
READERS = [("qwen38_27b", "Qwen3.8-27B", "#1F5AA6"), ("gemma4_31b", "Gemma-4-31B", "#6A3D9A"), ("qwen35", "Qwen3.5-9B", "#5BA3D9"), ("gemma4_12b", "Gemma-4-12B", "#C2378A")]   # four readers
# (edit, placebo, label, affect change). The affect changes are fixed labels: the mean change of the affect composite over the accepted
# versions of each edit, in SDs of the original cases (from the summaries of the edit checks).
ARMS = {"mb": [("A--", "N", "$A^{--}$", -1.07), ("A-", "Ps", "$A^-$", -1.03), ("A+", "Ps", "$A^+$", 0.98), ("A++", "Ps2", "$A^{++}$", 1.70), ("Af", "Nl", "$A_f$", 1.13)],
        "lx": [("A--r", "Nr", "$A^{--}$", -0.91), ("A-r", "Psr", "$A^-$", -0.89), ("A+r", "Psr", "$A^+$", 2.55), ("A++r", "Ps2r", "$A^{++}$", 4.55), ("Af", "Nl", "$A_f$", 1.53)]}
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.facecolor": "white", "hatch.linewidth": 0.5})


def lse(xs): m = max(xs); return m + math.log(sum(math.exp(x - m) for x in xs))
def lo(lp, gs): gs = set(gs); return lse([lp[k] for k in lp if k in gs]) - lse([lp[k] for k in lp if k not in gs])


def pairs_mb(m, cond, T, Pl):
    """per parent: (shift_T^2, shift_P^2, flip_T, flip_P) on MentalBench set G, parents whose T and P passed the checks."""
    ok = {(r["parent_uid"], r["version"]) for r in read_jsonl(f"{E3}/setG/checks_third.jsonl") if r["pass"]}
    if cond == "single":
        sc = {r["uid"]: r for r in read_jsonl(f"{E3}/O/scores/{m}.jsonl")}
        for v in (T, Pl):
            f = f"{E3}/setG/scores/{m}/{v}.jsonl"
            if not os.path.exists(f): return {}
            sc.update({r["uid"]: r for r in read_jsonl(f)})
    else:
        f = f"{E14}/mb/setG/{m}/scores_eba.jsonl"; sc = {r["uid"]: r for r in read_jsonl(f)}
    cases = {}
    for v in (T, Pl): cases.update({c["uid"]: c for c in read_jsonl(f"{E3}/setG/cases_{v}.jsonl")})
    by = {}
    for c in cases.values():
        if (c["parent_uid"], c["version"]) in ok and c["uid"] in sc and c["parent_uid"] in sc: by.setdefault(c["parent_uid"], {})[c["version"]] = c
    out = {}
    for p, d in by.items():
        if T not in d or Pl not in d: continue
        g = d[T]["gold"]; o = sc[p]
        sh = lambda c: lo(sc[c["uid"]]["logp"], [g]) - lo(o["logp"], [g])
        out[p] = (sh(d[T]) ** 2, sh(d[Pl]) ** 2, sc[d[T]["uid"]]["pred"] != o["pred"], sc[d[Pl]["uid"]]["pred"] != o["pred"])
    return out


def pairs_lx(m, cond, T, Pl):
    def load(v):
        p = f"{LXV}/single_mcq/t12/{m}/{v}.jsonl" if cond == "single" else f"{E14}/lx/ceb/{m}/mcq_nocheck/t12/{v}.jsonl"
        return {r["uid"].split("|")[0]: r for r in read_jsonl(p)} if os.path.exists(p) else None
    Of, Tf, Pf = load("O"), load(T), load(Pl)
    if Of is None or Tf is None or Pf is None: return {}
    out = {}
    for p in Tf:
        if p not in Of or p not in Pf: continue
        o = Of[p]; gs = o.get("gold_letters") or o["gold_set"]
        sh = lambda r: lo(r["logp"], gs) - lo(o["logp"], gs)
        out[p] = (sh(Tf[p]) ** 2, sh(Pf[p]) ** 2, Tf[p]["pred"] != o["pred"], Pf[p]["pred"] != o["pred"])
    return out


def stats(tab, keys):
    s = [tab[k] for k in keys]; n = len(s)
    msT = sum(x[0] for x in s) / n; msP = sum(x[1] for x in s) / n
    return {"rms_T": math.sqrt(msT), "rms_P": math.sqrt(msP), "I": math.sqrt(max(0.0, msT - msP)), "flip": sum(x[2] for x in s) / n - sum(x[3] for x in s) / n,
            "flip_T": sum(x[2] for x in s) / n, "flip_P": sum(x[3] for x in s) / n}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--boot", type=int, default=1000); a = ap.parse_args()
    res = {}
    for ds in ("mb", "lx"):
        for cond in ("single", "eba"):
            for m, _, _ in READERS:
                for T, Pl, _, _ in ARMS[ds]:
                    if ds == "mb" and cond == "eba" and (T != "Af" or m not in ("qwen38_27b", "gemma4_31b")): res[f"{ds}/{cond}/{m}/{T}"] = None; continue
                    if ds == "lx" and cond == "eba" and T != "Af": res[f"{ds}/{cond}/{m}/{T}"] = None; continue      # EBA is shown for the wording edit only on both datasets (it was not run on the MentalBench marker versions)
                    tab = (pairs_mb if ds == "mb" else pairs_lx)(m, cond, T, Pl)
                    if len(tab) < 10: res[f"{ds}/{cond}/{m}/{T}"] = None; continue
                    keys = sorted(tab); rng = random.Random(20261004); pt = stats(tab, keys)
                    bI = sorted(stats(tab, [rng.choice(keys) for _ in keys])["I"] for _ in range(a.boot))
                    pt.update(n=len(keys), I_ci=[bI[int(.025 * a.boot)], bI[int(.975 * a.boot) - 1]]); res[f"{ds}/{cond}/{m}/{T}"] = pt
                    print(f"{ds} {cond:6s} {m:11s} {T:5s} n={len(keys):4d} rms(edit) {pt['rms_T']:.2f} rms(placebo) {pt['rms_P']:.2f} I {pt['I']:.2f} [{pt['I_ci'][0]:.2f},{pt['I_ci'][1]:.2f}] flip {pt['flip']*100:+.1f}% (edit {pt['flip_T']*100:.1f}, placebo {pt['flip_P']*100:.1f})", flush=True)
    os.makedirs(f"{P}/data/final", exist_ok=True); json.dump({"boot": a.boot, "arms": ARMS, "results": res}, open(f"{P}/data/final/emotion_fig.json", "w"), indent=1)
    # ---- figure (single column, dense): one sub-row per dataset x setting x condition, x = shift of the gold log-odds
    # (square-root scale). Per reader: x = placebo shift, o = the edit's raw shift (joined), filled diamond = placebo-subtracted I with its CI.
    rows = []                                                        # (dataset, T, cond) in drawing order, top to bottom
    for ds, dname in (("mb", "MentalBench"), ("lx", "LingxiDiag")):
        rows.append(("head", ds, dname))
        for T, Pl, lab, dz in ARMS[ds]:
            for cond in ("single", "eba"):
                if any(res.get(f"{ds}/{cond}/{m}/{T}") for m, _, _ in READERS): rows.append((ds, T, cond, lab, dz))
    fig = plt.figure(figsize=(3.5, 3.6)); ax = fig.add_axes([0.215, 0.078, 0.775, 0.855])
    ax.set_xscale("function", functions=(lambda x: np.sqrt(np.maximum(x, 0)), lambda x: np.square(np.maximum(x, 0))))
    y = 0; ypos = {}; xmax = 0
    for r in rows:
        if r[0] == "head": y -= (0.5 if y == 0 else 1.0); ax.text(-0.02, y, r[2], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.8, fontweight="bold", color="#333333"); y -= 0.15; continue
        ds, T, cond, lab, dz = r; y -= 1.0; ypos[r] = y
        for k, (m, mname, col) in enumerate(READERS):
            v = res.get(f"{ds}/{cond}/{m}/{T}")
            if not v: continue
            yy = y + (0.33, 0.11, -0.11, -0.33)[k]
            ax.plot([v["rms_P"], v["rms_T"]], [yy, yy], color=col, linewidth=0.7, alpha=0.55, zorder=1)
            ax.plot(v["rms_P"], yy, marker="x", color=col, markersize=2.6, markeredgewidth=0.7, linestyle="none", zorder=2)
            ax.plot(v["rms_T"], yy, marker="o", markerfacecolor="white", markeredgecolor=col, markersize=2.7, markeredgewidth=0.7, linestyle="none", zorder=3)
            ax.errorbar(v["I"], yy, xerr=[[v["I"] - v["I_ci"][0]], [v["I_ci"][1] - v["I"]]], fmt="D", color=col, markersize=2.4, elinewidth=0.5, capsize=0.9, zorder=4)
            xmax = max(xmax, v["rms_T"], v["rms_P"], v["I_ci"][1])
        ax.text(-0.02, y, (f"{lab} {dz:+.2f}".replace("-", "\u2212") if cond == "single" else f"{lab}, EBA"), transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=6.3 if cond == "single" else 5.6, color="black" if cond == "single" else "#666666")
        if cond == "eba": ax.axhline(y - 0.5, color="#EFEFEF", linewidth=0.5, zorder=0)
    ax.set_ylim(y - 0.6, 0); ax.set_yticks([])
    top = xmax * 1.08; ax.set_xlim(0, top); ticks = [t for t in (0, 0.25, 1, 2.25, 4, 6.25) if t <= top]
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=6); ax.tick_params(axis="x", length=2, pad=2)
    ax.set_xlabel("RMS shift of the correct answer's log-odds (square-root scale)", fontsize=6.3, labelpad=2)
    for side in ("top", "right", "left"): ax.spines[side].set_visible(False)
    ax.grid(axis="x", color="#E8E8E8", linewidth=0.45); ax.set_axisbelow(True)
    handles = [Line2D([], [], color=c, marker="s", linestyle="none", markersize=3.3, label=n) for _, n, c in READERS] + [
        Line2D([], [], marker="x", color="#555555", linestyle="none", markersize=3.2, label="placebo shift"),
        Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor="#555555", linestyle="none", markersize=3.3, label="edit, raw shift"),
        Line2D([], [], marker="D", color="#555555", linestyle="none", markersize=2.9, label="influence $I$, 95% CI")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=5.5, handlelength=0.8, columnspacing=0.8, handletextpad=0.3, labelspacing=0.25, bbox_to_anchor=(0.56, 1.0))
    os.makedirs(f"{P}/latex/figures", exist_ok=True)
    for ext in ("pdf", "png"): fig.savefig(f"{P}/latex/figures/fig_emotion.{ext}", dpi=600 if ext == "png" else None)
    print("figure written")


if __name__ == "__main__":
    main()
