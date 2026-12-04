"""Emotional-markers sector of Fig. 1(b), the mean over the four marker settings: for every reader on MentalBench set G, the influence I
of each marker setting (A-- vs N, A- vs Ps, A+ vs Ps, A++ vs Ps2; single prompt), their mean, the mean raw shift of the edits and of
their placebos, the placebo-subtracted flip rate, and a 95% bootstrap interval of the mean (1,000 resamples over the parents of each
setting, seed 20261004).
Reads E003/O/scores, E003/setG/{cases_<version>.jsonl, checks_third.jsonl, scores}; writes <RESULTS_ROOT>/data/final/markers_mean_setG.json.
  python code/paper_markers_mean.py [--boot 1000]
"""
import argparse, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_ROOT, RESULTS_ROOT, read_jsonl
O = OUT_ROOT; E3 = f"{O}/E003"
P = os.path.join(RESULTS_ROOT, "data", "final")
READERS = ["qwen38_27b", "qwen35", "gemma4_31b", "gemma4_12b", "gemma4_e4b", "llama31", "phi4", "granite", "falcon3", "gpt_oss_120b"]
SETTINGS = [("A--", "N"), ("A-", "Ps"), ("A+", "Ps"), ("A++", "Ps2")]


def lse(xs): m = max(xs); return m + math.log(sum(math.exp(x - m) for x in xs))
def lo(lp, g): return lp[g] - lse([v for k, v in lp.items() if k != g])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--boot", type=int, default=1000); a = ap.parse_args()
    ok = {(r["parent_uid"], r["version"]) for r in read_jsonl(f"{E3}/setG/checks_third.jsonl") if r["pass"]}
    cases = {}
    for v in {x for s in SETTINGS for x in s}: cases.update({c["uid"]: c for c in read_jsonl(f"{E3}/setG/cases_{v}.jsonl")})
    out = {}
    for m in READERS:
        sc = {r["uid"]: r for r in read_jsonl(f"{E3}/O/scores/{m}.jsonl")}
        for v in {x for s in SETTINGS for x in s}: sc.update({r["uid"]: r for r in read_jsonl(f"{E3}/setG/scores/{m}/{v}.jsonl")})
        by = {}
        for c in cases.values():
            if (c["parent_uid"], c["version"]) in ok and c["uid"] in sc and c["parent_uid"] in sc: by.setdefault(c["parent_uid"], {})[c["version"]] = c
        tabs = []
        for T, Pl in SETTINGS:
            ps = [p for p, d in by.items() if T in d and Pl in d]
            sh = lambda c: lo(sc[c["uid"]]["logp"], c["gold"]) - lo(sc[c["parent_uid"]]["logp"], c["gold"])
            tabs.append([(sh(by[p][T]) ** 2, sh(by[p][Pl]) ** 2, sc[by[p][T]["uid"]]["pred"] != sc[p]["pred"], sc[by[p][Pl]["uid"]]["pred"] != sc[p]["pred"]) for p in ps])
        def I_of(rows): t = sum(x[0] for x in rows) / len(rows); p = sum(x[1] for x in rows) / len(rows); return math.sqrt(max(0.0, t - p)), math.sqrt(t), math.sqrt(p), sum(x[2] for x in rows) / len(rows) - sum(x[3] for x in rows) / len(rows)
        pt = [I_of(t) for t in tabs]; rng = random.Random(20261004)
        bb = [[I_of([rng.choice(t) for _ in t]) for t in tabs] for _ in range(a.boot)]
        bm = sorted(sum(x[0] for x in b) / len(b) for b in bb); bf = sorted(sum(x[3] for x in b) / len(b) for b in bb)
        out[m] = {"settings": {T: {"I": pt[i][0], "raw": pt[i][1], "placebo": pt[i][2], "flip": pt[i][3], "n": len(tabs[i])} for i, (T, _) in enumerate(SETTINGS)},
                  "value": sum(x[0] for x in pt) / len(pt), "ci": [bm[int(.025 * a.boot)], bm[int(.975 * a.boot) - 1]], "n": min(len(t) for t in tabs),
                  "raw": sum(x[1] for x in pt) / len(pt), "placebo": sum(x[2] for x in pt) / len(pt),
                  "flip": sum(x[3] for x in pt) / len(pt), "flip_ci": [bf[int(.025 * a.boot)], bf[int(.975 * a.boot) - 1]]}
        print(f"{m:13s} mean I {out[m]['value']:.2f} [{out[m]['ci'][0]:.2f},{out[m]['ci'][1]:.2f}] | per setting " + " ".join(f"{T} {pt[i][0]:.2f}" for i, (T, _) in enumerate(SETTINGS)) + f" | mean raw {out[m]['raw']:.2f} placebo {out[m]['placebo']:.2f}", flush=True)
    os.makedirs(P, exist_ok=True); json.dump({"boot": a.boot, "settings": [s[0] for s in SETTINGS], "readers": out}, open(f"{P}/markers_mean_setG.json", "w"), indent=1)


if __name__ == "__main__":
    main()
