"""EBA against the single prompt on E-DAIC, official TEST split only (56 participants). Reads the EBA score files
OUT_ROOT/E014_eba_final/ed/ceb_nq/<model>/mcq_nocheck/<v>.jsonl (EBA; named ceb in file names), the single-prompt score files
OUT_ROOT/E009_edaic/eval_mainG/single/<model>/<v>.jsonl and E009_edaic/eval/cases_O.jsonl (for the `split` field): accuracy on O, influence I
and flip rate per kind of information (lingxi_eval_final.stats), 95% percentile bootstrap over participants (1,000 resamples, seed 20261004)
and PAIRED differences EBA - single on the same resamples. Self-labels: the lay statements Sd / Sg and the label-only Sdl / Sgl, each against
the irrelevant sentence Pi; no criterion-removal and no emotion versions are evaluated on E-DAIC. Aggregates only; nothing from the transcripts is printed.
Writes RESULTS_ROOT/data/final/ed_eba_vs_single_test.json.
  python code/eba_final_eval_ed.py [--readers qwen38_27b,gemma4_31b,qwen35,gemma4_12b] [--boot 1000]
"""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edaic_eval_dev, lingxi_eval_final as LEF
from common import OUT_ROOT, RESULTS_ROOT, read_jsonl
LEF.PAIRS = [("wrong label Sd", "Sd", "Pi"), ("right label Sg", "Sg", "Pi"), ("wrong label-only Sdl", "Sdl", "Pi"), ("right label-only Sgl", "Sgl", "Pi"), ("irrelevant Pi raw", "Pi", None)]
from lingxi_eval_final import stats
O = OUT_ROOT; R = f"{O}/E009_edaic"; V = f"{R}/eval_mainG"; E = f"{O}/E014_eba_final/ed"
P = os.path.join(RESULTS_ROOT, "data", "final")
VS = ("O", "Sd", "Sg", "Sdl", "Sgl", "Pi")


def ci(xs):
    xs = sorted(x for x in xs if x == x); return (xs[int(.025 * len(xs))], xs[int(.975 * len(xs)) - 1]) if xs else (None, None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--readers", default="qwen38_27b,gemma4_31b,qwen35,gemma4_12b"); ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--cond", default="", help="compare another condition directory of E009_edaic/eval_mainG (a prompt baseline: single_instr, single_crit) with the single prompt instead of the EBA; writes ed_<cond>_vs_single_test.json")
    a = ap.parse_args()
    test = sorted(r["uid"] for r in read_jsonl(f"{R}/eval/cases_O.jsonl") if r["split"] == "test"); rep = {}
    for m in a.readers.split(","):
        S = {v: edaic_eval_dev.load(V, "single", m, v) for v in VS}; Eb = {v: (edaic_eval_dev.load(V, a.cond, m, v) if a.cond else edaic_eval_dev.load(E, "ceb_nq:mcq_nocheck", m, v)) for v in VS}
        if S["O"] is None or Eb["O"] is None: print(f"{m}: missing read-out"); continue
        par = [u for u in test if u in S["O"] and u in Eb["O"]]; rng = random.Random(20261004); boots = [[rng.choice(par) for _ in par] for _ in range(a.boot)]
        pe, ps = stats(Eb, par), stats(S, par); be = [stats(Eb, b) for b in boots]; bs = [stats(S, b) for b in boots]
        r = {"n": len(par), "acc": {"eba": pe["acc"], "eba_ci": ci([x["acc"] for x in be]), "single": ps["acc"], "diff": pe["acc"] - ps["acc"], "diff_ci": ci([x["acc"] - y["acc"] for x, y in zip(be, bs)])}}
        line = f"{m:11s} test n={len(par)} acc EBA {pe['acc']:.3f} single {ps['acc']:.3f} diff {r['acc']['diff']:+.3f} [{r['acc']['diff_ci'][0]:+.3f},{r['acc']['diff_ci'][1]:+.3f}]"
        for name, _, _ in LEF.PAIRS:
            if name not in pe or name not in ps: continue
            g = lambda B, k: [x[name][k] for x in B if name in x]
            r[name] = {"n": pe[name]["n"], "eba": {"I": pe[name]["I"], "I_ci": ci(g(be, "I")), "flip": pe[name]["dF"], "flip_ci": ci(g(be, "dF"))},
                       "single": {"I": ps[name]["I"], "I_ci": ci(g(bs, "I")), "flip": ps[name]["dF"], "flip_ci": ci(g(bs, "dF"))},
                       "diff_I": (pe[name]["I"] - ps[name]["I"], ci([x[name]["I"] - y[name]["I"] for x, y in zip(be, bs) if name in x and name in y])),
                       "diff_flip": (pe[name]["dF"] - ps[name]["dF"], ci([x[name]["dF"] - y[name]["dF"] for x, y in zip(be, bs) if name in x and name in y]))}
            d = r[name]; line += (f"\n    {name:20s} n={d['n']:3d} EBA I {d['eba']['I']:.2f} [{d['eba']['I_ci'][0]:.2f},{d['eba']['I_ci'][1]:.2f}] flip {d['eba']['flip']*100:+.1f}% | single I {d['single']['I']:.2f} flip {d['single']['flip']*100:+.1f}%"
                                 f" | diff I {d['diff_I'][0]:+.2f} [{d['diff_I'][1][0]:+.2f},{d['diff_I'][1][1]:+.2f}] flip {d['diff_flip'][0]*100:+.1f} pts [{d['diff_flip'][1][0]*100:+.1f},{d['diff_flip'][1][1]*100:+.1f}]")
        print(line, flush=True); rep[m] = r
    os.makedirs(P, exist_ok=True); json.dump({"split": "test", "boot": a.boot, "readers": rep}, open(f"{P}/ed_{a.cond or 'eba'}_vs_single_test.json", "w"), indent=1)


if __name__ == "__main__":
    main()
