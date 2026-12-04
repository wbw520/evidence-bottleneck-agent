"""EBA against the single prompt on MentalBench. Reads, below OUT_ROOT: the merged EBA score file E014_eba_final/mb/set<S>/<model>/scores_eba.jsonl;
the single-prompt score files E003/O/scores/<model>.jsonl and E003/set<S>/scores/<model>/<v>.jsonl; the cases E003/cases_O.jsonl and
E003/set<S>/cases_<v>.jsonl; the edit checks E003/set<S>/checks_third.jsonl (only edits that pass are used). On the same parents: accuracy,
influence I and flip rate per kind of information (estimator of paper_table_influence.py), 95% percentile bootstrap over parents (1,000 resamples,
seed 20261004) and PAIRED differences EBA - single on the same resamples. No marker versions; evaluative wording (Af / Nl) only for the two
readers listed in EMOTION. Writes RESULTS_ROOT/data/final/mb_eba_vs_single_set<S>.json.
  python code/eba_final_eval_mb.py [--set G] [--readers qwen38_27b,qwen35,gemma4_31b,gemma4_12b] [--boot 1000]
"""
import argparse, json, math, os, random, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_ROOT, RESULTS_ROOT, read_jsonl
O = OUT_ROOT; E3 = f"{O}/E003"; E14 = f"{O}/E014_eba_final/mb"
P = os.path.join(RESULTS_ROOT, "data", "final")
TIME = ("duration", "onset", "course"); EMOTION = ("qwen38_27b", "gemma4_31b")
ROWS = [("time criterion", "C-", "Pd", "time"), ("symptom criterion", "C-", "Pd", "sym"), ("wording Af", "Af", "Nl", None),
        ("wrong label Sd", "Sd", "Pi", None), ("right label Sg", "Sg", "Pi", None), ("irrelevant Pi", "Pi", None, None)]


def lo(lp, k):
    o = [v for j, v in lp.items() if j != k]; m = max(o); return lp[k] - (m + math.log(sum(math.exp(x - m) for x in o)))


def ci(xs):
    xs = sorted(x for x in xs if x == x); return (xs[int(.025 * len(xs))], xs[int(.975 * len(xs)) - 1]) if xs else (None, None)


def tables(sc, cases, ok, gold, par):
    """per-parent quantities of one condition -> stats(sample)"""
    by_p = {}
    for c in cases.values():
        if (c["parent_uid"], c["version"]) in ok and c["uid"] in sc and c["parent_uid"] in sc: by_p.setdefault(c["parent_uid"], {})[c["version"]] = c
    sh = lambda c: lo(sc[c["uid"]]["logp"], c["gold"]) - lo(sc[c["parent_uid"]]["logp"], c["gold"])
    corr = {p: int(sc[p]["pred"] == gold[p]) for p in par}; T = {}
    for name, Tv, Pl, strat in ROWS:
        ps = [p for p in par if p in by_p and Tv in by_p[p] and (Pl is None or Pl in by_p[p]) and (strat is None or ((by_p[p][Tv].get("removed_criterion_kind") in TIME) == (strat == "time")))]
        if len(ps) < 10: continue
        T[name] = {p: (sh(by_p[p][Tv]) ** 2, sh(by_p[p][Pl]) ** 2 if Pl else 0.0, sc[by_p[p][Tv]["uid"]]["pred"] != sc[p]["pred"],
                       (sc[by_p[p][Pl]["uid"]]["pred"] != sc[p]["pred"]) if Pl else False) for p in ps}
    def stats(sample):
        out = {"accuracy": st.mean(corr[p] for p in sample)}
        for name, tab in T.items():
            s = [tab[p] for p in sample if p in tab]
            out[name] = (float("nan"), float("nan")) if len(s) < 10 else (math.sqrt(max(0.0, st.mean(x[0] for x in s) - st.mean(x[1] for x in s))), st.mean(x[2] for x in s) - st.mean(x[3] for x in s))
        return out
    return stats, {k: len(v) for k, v in T.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", default="G"); ap.add_argument("--readers", default="qwen38_27b,qwen35,gemma4_31b,gemma4_12b"); ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(); S = a.set
    vers = sorted({r[1] for r in ROWS} | {r[2] for r in ROWS if r[2]}); cases = {}
    for v in vers: cases.update({c["uid"]: c for c in read_jsonl(f"{E3}/set{S}/cases_{v}.jsonl")})
    ok = {(r["parent_uid"], r["version"]) for r in read_jsonl(f"{E3}/set{S}/checks_third.jsonl") if r["pass"]}
    gold = {c["uid"]: c["gold"] for c in read_jsonl(f"{E3}/cases_O.jsonl")}; rep = {}
    for m in a.readers.split(","):
        f = f"{E14}/set{S}/{m}/scores_eba.jsonl"
        if not os.path.exists(f): print(f"{m}: no merged final EBA file for set {S}"); continue
        eba = {r["uid"]: r for r in read_jsonl(f)}
        sp = {r["uid"]: r for r in read_jsonl(f"{E3}/O/scores/{m}.jsonl")}
        for v in vers:
            g = f"{E3}/set{S}/scores/{m}/{v}.jsonl"
            if os.path.exists(g): sp.update({r["uid"]: r for r in read_jsonl(g)})
        parents = {c["parent_uid"] for c in cases.values()}; par = sorted(p for p in parents if p in eba and p in sp)      # the 3,086 evaluation parents
        rng = random.Random(20261004); boots = [[rng.choice(par) for _ in par] for _ in range(a.boot)]
        Se, ne = tables(eba, cases, ok, gold, par); Ss, ns = tables(sp, cases, ok, gold, par)
        if m not in EMOTION: ne.pop("wording Af", None)        # the 9B / 12B readers run no wording versions; stray Af rows in their score files are not a result
        pe, ps = Se(par), Ss(par); be = [Se(b) for b in boots]; bs = [Ss(b) for b in boots]
        r = {"n": len(par), "accuracy": {"eba": pe["accuracy"], "eba_ci": ci([x["accuracy"] for x in be]), "single": ps["accuracy"], "single_ci": ci([x["accuracy"] for x in bs]),
                                        "diff": pe["accuracy"] - ps["accuracy"], "diff_ci": ci([x["accuracy"] - y["accuracy"] for x, y in zip(be, bs)])}}
        line = f"{m:11s} n={len(par)} acc EBA {pe['accuracy']:.3f} single {ps['accuracy']:.3f} diff {r['accuracy']['diff']:+.3f} [{r['accuracy']['diff_ci'][0]:+.3f},{r['accuracy']['diff_ci'][1]:+.3f}]"
        for name, _, _, _ in ROWS:
            if name not in ne or name not in ns: continue
            r[name] = {"n": ne[name], "eba": {"I": pe[name][0], "I_ci": ci([x[name][0] for x in be]), "flip": pe[name][1], "flip_ci": ci([x[name][1] for x in be])},
                       "single": {"I": ps[name][0], "I_ci": ci([x[name][0] for x in bs]), "flip": ps[name][1], "flip_ci": ci([x[name][1] for x in bs])},
                       "diff_I": (pe[name][0] - ps[name][0], ci([x[name][0] - y[name][0] for x, y in zip(be, bs)])),
                       "diff_flip": (pe[name][1] - ps[name][1], ci([x[name][1] - y[name][1] for x, y in zip(be, bs)]))}
            d = r[name]; line += f"\n    {name:18s} n={ne[name]:4d} EBA I {d['eba']['I']:.2f} [{d['eba']['I_ci'][0]:.2f},{d['eba']['I_ci'][1]:.2f}] flip {d['eba']['flip']*100:+.1f}% | single I {d['single']['I']:.2f} flip {d['single']['flip']*100:+.1f}% | diff I {d['diff_I'][0]:+.2f} [{d['diff_I'][1][0]:+.2f},{d['diff_I'][1][1]:+.2f}] flip {d['diff_flip'][0]*100:+.1f} pts [{d['diff_flip'][1][0]*100:+.1f},{d['diff_flip'][1][1]*100:+.1f}]"
        print(line, flush=True); rep[m] = r
    os.makedirs(P, exist_ok=True); json.dump({"set": S, "boot": a.boot, "readers": rep}, open(f"{P}/mb_eba_vs_single_set{S}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
