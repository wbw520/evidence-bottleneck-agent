"""Helper module of the LingxiDiag and E-DAIC evaluators: eba_final_eval_lx.py and eba_final_eval_ed.py import `stats` from it.
  stats(files, par)  on a set of parent uids: accuracy on O and, for every (version, placebo) pair of PAIRS, the influence
                     I = sqrt(max(0, MS treatment - MS placebo)) of the gold-set log-odds shift against the parent and the flip-rate
                     difference dF, with the number of parents that have every file of the pair
Run on its own, it prints this profile for four readers and the three LingxiDiag tasks with 95 % bootstrap intervals over parent dialogues, and
the paired differences between each condition and the single prompt on the same resampled parents. Conditions (score_mcq_zh rows with letter
log-probs, read with lingxi_eval_dev.load): single = <root>/single_mcq, ceb = <root>/ceb/<model>/mcq_nocheck (EBA; named ceb in file and
option names), esc = <root>/ceb/<model>/mcq_esc, red = <root>/single_mcq_red.
  python code/lingxi_eval_final.py --root <eval dir> [--boot 2000] [--out <file.json>]
"""
import argparse, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lingxi_eval_dev import load, lo
MODELS = ["qwen38_27b", "qwen35", "gemma4_31b", "gemma4_12b"]; TASKS = ["12", "4", "2"]
CONDS = {"single": "single_mcq", "ceb": "ceb:mcq_nocheck", "esc": "ceb:mcq_esc", "red": "single_mcq_red"}
PAIRED = ("ceb", "esc", "red")      # conditions compared with the single prompt (lingxi_eval_baselines.py replaces this)
PAIRS = [("wrong label Sd", "Sd", "Pi"), ("right label Sg", "Sg", "Pi"), ("markers A+", "A+", "Ps"), ("criterion C-", "C-", "Pd"), ("irrelevant Pi raw", "Pi", None)]
VS = ("O", "Sd", "Sg", "Pi", "A+", "Ps", "C-", "Pd")


def stats(files, par):
    """Point statistics on a set of parent uids: accuracy on O, and I / dF per pair."""
    O = files["O"]; res = {"acc": sum(O[p]["correct"] for p in par if p in O) / max(1, sum(p in O for p in par))}
    gold = lambda r: r.get("gold_letters") or r["gold_set"]
    for name, t, pl in PAIRS:
        T = files.get(t); P = files.get(pl) if pl else None
        if T is None or (pl and P is None): continue
        ps = [p for p in par if p in T and p in O and (P is None or p in P)]
        if not ps: continue
        ms = lambda R: sum((lo(R[p]["logp"], gold(O[p])) - lo(O[p]["logp"], gold(O[p]))) ** 2 for p in ps) / len(ps)
        fl = lambda R: sum(R[p]["pred"] != O[p]["pred"] for p in ps) / len(ps)
        res[name] = {"I": math.sqrt(max(0.0, ms(T) - (ms(P) if P else 0.0))), "dF": fl(T) - (fl(P) if P else 0.0), "n": len(ps)}
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--out", default=""); a = ap.parse_args()
    rng = random.Random(20260930); report = {}
    for m in MODELS:
        for t in TASKS:
            F = {c: {v: load(a.root, cond, t, m, v) for v in VS} for c, cond in CONDS.items()}
            have = [c for c in F if F[c]["O"] is not None]
            if "single" not in have: print(f"== {m} task {t}: no single O"); continue
            par = sorted(F["single"]["O"]); boots = [[par[rng.randrange(len(par))] for _ in par] for _ in range(a.boot)]
            point = {c: stats(F[c], par) for c in have}; bs = {c: [stats(F[c], b) for b in boots] for c in have}
            def ci(vals): v = sorted(vals); return (v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1])
            print(f"== {m} task {t} (n parents {len(par)})")
            for c in have:
                acc_ci = ci([x["acc"] for x in bs[c]]); line = f"  {c:6s} acc {point[c]['acc']:.3f} [{acc_ci[0]:.3f},{acc_ci[1]:.3f}]"
                for name, _, _ in PAIRS:
                    if name in point[c]:
                        I_ci = ci([x[name]["I"] for x in bs[c] if name in x]); line += f" | {name.split()[0]} {point[c][name]['I']:.2f} [{I_ci[0]:.2f},{I_ci[1]:.2f}]"
                print(line)
            rep = {"n": len(par), "point": point}
            for c in PAIRED:
                if c not in have: continue
                d_acc = [x["acc"] - y["acc"] for x, y in zip(bs[c], bs["single"])]; rep[f"{c}-single"] = {"acc": (point[c]["acc"] - point["single"]["acc"], ci(d_acc))}
                for name, _, _ in PAIRS:
                    if name in point[c] and name in point["single"]:
                        d = [x[name]["I"] - y[name]["I"] for x, y in zip(bs[c], bs["single"]) if name in x and name in y]; rep[f"{c}-single"][name] = (point[c][name]["I"] - point["single"][name]["I"], ci(d))
                acc_d, acc_ci = rep[f"{c}-single"]["acc"]
                print(f"  {c} - single: acc {acc_d:+.3f} [{acc_ci[0]:+.3f},{acc_ci[1]:+.3f}]  non-inferior(2pt) {acc_ci[0] > -0.02}  exceeds {acc_ci[0] > 0} | "
                      + " ".join(f"{k.split()[0]} {v[0]:+.2f} [{v[1][0]:+.2f},{v[1][1]:+.2f}]" for k, v in rep[f"{c}-single"].items() if k != "acc"))
            report[f"{m}/t{t}"] = rep
    if a.out: json.dump(report, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
