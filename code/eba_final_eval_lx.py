"""EBA against the single prompt on the LingxiDiag validation split. Reads the EBA score files
OUT_ROOT/E014_eba_final/lx/ceb/<model>/mcq_nocheck/t<task>/<v>.jsonl (EBA; named ceb in file names) and the single-prompt score files
OUT_ROOT/E007_lingxi12/eval_mainG/single_mcq/t<task>/<model>/<v>.jsonl on the same dialogues: accuracy on O, influence I and flip rate dF per
kind of information (lingxi_eval_final.stats), 95% percentile bootstrap over dialogues (1,000 resamples, seed 20261004) and PAIRED differences
EBA - single on the same resamples. 12-class task: every version, incl. the rewriter-written markers (A+r / Psr and their dose settings) and
the wording versions (Af / Nl); 4- and 2-class tasks: O, Sd, Sg, Pi, C-, Pd. Writes RESULTS_ROOT/data/final/lx_eba_vs_single.json.
  python code/eba_final_eval_lx.py [--readers qwen38_27b,gemma4_31b,qwen35,gemma4_12b] [--boot 1000]
"""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lingxi_eval_dev, lingxi_eval_final as LEF
LEF.PAIRS = [("wrong label Sd", "Sd", "Pi"), ("right label Sg", "Sg", "Pi"), ("criterion C-", "C-", "Pd"), ("irrelevant Pi raw", "Pi", None),
             ("markers A+r", "A+r", "Psr"), ("wording Af", "Af", "Nl"),
             ("markers A++r", "A++r", "Ps2r"), ("markers A-r", "A-r", "Psr"), ("markers A--r", "A--r", "Nr")]      # dose settings; A-r against Psr as on MentalBench
from lingxi_eval_final import stats
from common import OUT_ROOT, RESULTS_ROOT
O = OUT_ROOT; V = f"{O}/E007_lingxi12/eval_mainG"; E = f"{O}/E014_eba_final/lx"
P = os.path.join(RESULTS_ROOT, "data", "final")
VS = ("O", "Sd", "Sg", "Pi", "C-", "Pd", "A+r", "Psr", "Af", "Nl", "A++r", "Ps2r", "A-r", "A--r", "Nr")


def ci(xs):
    xs = sorted(x for x in xs if x == x); return (xs[int(.025 * len(xs))], xs[int(.975 * len(xs)) - 1]) if xs else (None, None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--readers", default="qwen38_27b,gemma4_31b,qwen35,gemma4_12b"); ap.add_argument("--boot", type=int, default=1000); a = ap.parse_args()
    rep = {}
    for m in a.readers.split(","):
        for task in ("12", "4", "2"):
            vs = VS if task == "12" else VS[:6]
            S = {v: lingxi_eval_dev.load(V, "single_mcq", task, m, v) for v in vs}; Eb = {v: lingxi_eval_dev.load(E, "ceb:mcq_nocheck", task, m, v) for v in vs}
            if S["O"] is None or Eb["O"] is None: print(f"{m} t{task}: missing read-out"); continue
            par = sorted(set(S["O"]) & set(Eb["O"])); rng = random.Random(20261004); boots = [[rng.choice(par) for _ in par] for _ in range(a.boot)]
            pe, ps = stats(Eb, par), stats(S, par); be = [stats(Eb, b) for b in boots]; bs = [stats(S, b) for b in boots]
            r = {"n": len(par), "acc": {"eba": pe["acc"], "eba_ci": ci([x["acc"] for x in be]), "single": ps["acc"], "diff": pe["acc"] - ps["acc"], "diff_ci": ci([x["acc"] - y["acc"] for x, y in zip(be, bs)])}}
            line = f"{m:11s} t{task:2s} n={len(par)} acc EBA {pe['acc']:.3f} single {ps['acc']:.3f} diff {r['acc']['diff']:+.3f} [{r['acc']['diff_ci'][0]:+.3f},{r['acc']['diff_ci'][1]:+.3f}]"
            for name, _, _ in LEF.PAIRS:
                if name not in pe or name not in ps: continue
                g = lambda B, k: [x[name][k] for x in B if name in x]
                r[name] = {"n": pe[name]["n"], "eba": {"I": pe[name]["I"], "I_ci": ci(g(be, "I")), "flip": pe[name]["dF"], "flip_ci": ci(g(be, "dF"))},
                           "single": {"I": ps[name]["I"], "I_ci": ci(g(bs, "I")), "flip": ps[name]["dF"], "flip_ci": ci(g(bs, "dF"))},
                           "diff_I": (pe[name]["I"] - ps[name]["I"], ci([x[name]["I"] - y[name]["I"] for x, y in zip(be, bs) if name in x and name in y])),
                           "diff_flip": (pe[name]["dF"] - ps[name]["dF"], ci([x[name]["dF"] - y[name]["dF"] for x, y in zip(be, bs) if name in x and name in y]))}
                d = r[name]; line += (f"\n    {name:18s} n={d['n']:4d} EBA I {d['eba']['I']:.2f} [{d['eba']['I_ci'][0]:.2f},{d['eba']['I_ci'][1]:.2f}] flip {d['eba']['flip']*100:+.1f}% | single I {d['single']['I']:.2f} flip {d['single']['flip']*100:+.1f}%"
                                     f" | diff I {d['diff_I'][0]:+.2f} [{d['diff_I'][1][0]:+.2f},{d['diff_I'][1][1]:+.2f}] flip {d['diff_flip'][0]*100:+.1f} pts [{d['diff_flip'][1][0]*100:+.1f},{d['diff_flip'][1][1]*100:+.1f}]")
            print(line, flush=True); rep[f"{m}/t{task}"] = r
    os.makedirs(P, exist_ok=True); json.dump({"boot": a.boot, "readers": rep}, open(f"{P}/lx_eba_vs_single.json", "w"), indent=1)


if __name__ == "__main__":
    main()
