"""Evaluation of the named baselines (WiseMind, MAGI, DSM5AgentFlow) for the readers Qwen3.8-27B and Gemma-4-31B: MentalBench (evaluation
accounts, set G) and LingxiDiag (validation split, 12-class). Versions O / Sd / Pi come from the regular shards, C- / Pd from the criterion
shards and Sg from the Sg shards (named_eval_shards*.py; the launchers are described in the README). Same estimator as
paper_table_influence.py: influence I = sqrt(max(0, MS(T) - MS(P))) of the gold log-odds shift on the accounts whose treatment AND placebo
passed the edit checks; flip rate = share of changed answers under T minus under P; accuracy on all accounts; 95% bootstrap over accounts
(1,000 resamples, seed 20261004); paired differences against the single prompt on the same resamples. Finished shards only - the output
records which shards are in, and 'complete' says whether every shard of every version is.
Inputs (under OUT_ROOT): E011_named_baselines/eval/<dataset>/<method>/<reader>/{shard,crit_shard,sg_shard}_<i>of<K>/scores_<version>.jsonl,
the single-prompt scores (E003, E007_lingxi12/eval_mainG/single_mcq) and the edit checks (E003/setG/checks_third.jsonl).
Writes OUT_ROOT/E011_named_baselines/eval/<dataset>/analysis/verdict_<method>.json (read by paper_make_tables.py and paper_tables_final.py)
and, for MentalBench, RESULTS_ROOT/data/table_mb_<method>.json in the format of paper_table_influence.py.
  python code/named_eval_final.py [--ds mb,lx] [--methods wisemind,magi,dsm5agentflow] [--boot 1000]
"""
import argparse, glob, json, math, os, random, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_ROOT, RESULTS_ROOT, read_jsonl
E = f"{OUT_ROOT}/E011_named_baselines/eval"; E3 = f"{OUT_ROOT}/E003"; LX = f"{OUT_ROOT}/E007_lingxi12/eval_mainG"
P = os.path.join(RESULTS_ROOT, "data")
TIME = ("duration", "onset", "course"); R2 = ["qwen38_27b", "gemma4_31b"]
ROWS = [("time criterion", "C-", "Pd", "time"), ("symptom criterion", "C-", "Pd", "sym"), ("criterion C-", "C-", "Pd", None),
        ("wrong label Sd", "Sd", "Pi", None), ("right label Sg", "Sg", "Pi", None), ("irrelevant Pi", "Pi", None, None)]
FLAT = {"acc": "accuracy", "crit": "criterion C-", "time": "time criterion", "sym": "symptom criterion", "wrong": "wrong label Sd", "right": "right label Sg", "irr": "irrelevant Pi"}


def lse(xs):
    m = max(xs); return m + math.log(sum(math.exp(x - m) for x in xs))


def lo(r, gold):
    lp = r["logp"]; return lse([lp[k] for k in lp if k in gold]) - lse([lp[k] for k in lp if k not in gold])


def ci(xs):
    xs = sorted(x for x in xs if x == x); return (xs[int(.025 * len(xs))], xs[int(.975 * len(xs)) - 1]) if xs else (None, None)


def load_method(ds, me, m):
    """scores of every finished shard -> {version: {parent: row}}, shard bookkeeping."""
    name = {"mb": "mentalbench", "lx": "lingxidiag"}[ds]; K = 8 if ds == "mb" else 4; sc = {}; done = {"regular": [], "crit": [], "sg": []}
    for kind, pre, vs in (("regular", "shard", ("O", "Sd", "Pi")), ("crit", "crit_shard", ("O", "C-", "Pd")), ("sg", "sg_shard", ("Sg",))):
        for i in range(K):
            d = f"{E}/{name}/{me}/{m}/{pre}_{i}of{K}"
            if not all(os.path.exists(f"{d}/scores_{v}.jsonl") and os.path.getsize(f"{d}/scores_{v}.jsonl") for v in vs): continue
            done[kind].append(i)
            for v in vs:
                if kind == "crit" and v == "O": continue           # the original is read out again in the crit job (same trace); the regular shard's row is the one used
                for r in read_jsonl(f"{d}/scores_{v}.jsonl"): sc.setdefault(v, {})[r["uid"].split("|")[0]] = r
    return sc, done, K


def load_single(ds, m):
    if ds == "mb":
        sc = {"O": {r["uid"]: r for r in read_jsonl(f"{E3}/O/scores/{m}.jsonl")}}
        for v in ("Sd", "Sg", "Pi", "C-", "Pd"): sc[v] = {r["uid"].split("|")[0]: r for r in read_jsonl(f"{E3}/setG/scores/{m}/{v}.jsonl")}
    else:
        sc = {v: {r["uid"].split("|")[0]: r for r in read_jsonl(f"{LX}/single_mcq/t12/{m}/{v}.jsonl")} for v in ("O", "Sd", "Sg", "Pi", "C-", "Pd")}
    return sc


def pairs_info(ds):
    """eligible parents per version pair and the kind of the removed criterion."""
    if ds == "mb":
        ok = {(r["parent_uid"], r["version"]) for r in read_jsonl(f"{E3}/setG/checks_third.jsonl") if r["pass"]}
        kind = {r["parent_uid"]: r.get("removed_criterion_kind") for r in read_jsonl(f"{E3}/setG/cases_C-.jsonl")}
        elig = lambda p, T, Pl: (p, T) in ok and (Pl is None or (p, Pl) in ok)
    else:
        kind = {r["uid"].split("|")[0]: r.get("removed_criterion_kind") for r in read_jsonl(f"{LX}/setG/cases_C-_mcq.jsonl")}
        elig = lambda p, T, Pl: True
    return elig, kind


def gold_of(r): return set(r.get("gold_letters") or r.get("gold_set") or [r["gold"]])


def stats_table(sc, par, elig, kind):
    """per-parent quantities -> stats(sample) closure (point and bootstrap use the same code)."""
    O = sc["O"]; corr = {p: int(O[p]["pred"] in gold_of(O[p])) for p in par}; T = {}
    for name, Tv, Pv, strat in ROWS:
        if Tv not in sc: continue
        ps = [p for p in par if p in sc[Tv] and (Pv is None or p in sc.get(Pv, {})) and elig(p, Tv, Pv)
              and (strat is None or ((kind.get(p) in TIME) == (strat == "time")))]
        g = {p: gold_of(O[p]) for p in ps}; base = {p: lo(O[p], g[p]) for p in ps}
        T[name] = {p: ((lo(sc[Tv][p], g[p]) - base[p]) ** 2, (lo(sc[Pv][p], g[p]) - base[p]) ** 2 if Pv else 0.0,
                       sc[Tv][p]["pred"] != O[p]["pred"], (sc[Pv][p]["pred"] != O[p]["pred"]) if Pv else False) for p in ps}
    def stats(sample):
        out = {"accuracy": st.mean(corr[p] for p in sample)}
        for name, tab in T.items():
            s = [tab[p] for p in sample if p in tab]
            if len(s) < 10: out[name] = (float("nan"), float("nan")); continue
            out[name] = (math.sqrt(max(0.0, st.mean(x[0] for x in s) - st.mean(x[1] for x in s))), st.mean(x[2] for x in s) - st.mean(x[3] for x in s))
        return out
    return stats, {name: len(tab) for name, tab in T.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ds", default="mb,lx"); ap.add_argument("--methods", default="wisemind,magi,dsm5agentflow")
    ap.add_argument("--boot", type=int, default=1000); a = ap.parse_args()
    for ds in a.ds.split(","):
        name = {"mb": "mentalbench", "lx": "lingxidiag"}[ds]; elig, kind = pairs_info(ds)
        for me in a.methods.split(","):
            verdict = {}; tab = {"set": "G", "boot": a.boot, "cond": me, "readers": {}}
            for m in R2:
                sc, done, K = load_method(ds, me, m)
                if "O" not in sc: print(f"{ds} {me} {m}: no finished shard"); continue
                single = load_single(ds, m); par = sorted(p for p in sc["O"] if p in single["O"])
                rng = random.Random(20261004); boots = [[rng.choice(par) for _ in par] for _ in range(a.boot)]
                S_m, n_m = stats_table(sc, par, elig, kind); S_s, _ = stats_table(single, par, elig, kind)
                pt, ps = S_m(par), S_s(par); bm = [S_m(b) for b in boots]; bs = [S_s(b) for b in boots]
                n_m = {k: v for k, v in n_m.items() if pt[k][0] == pt[k][0]}          # rows with fewer than 10 pairs (NaN) are left out
                complete = all(len(done[k]) == K for k in done)
                r = {"n": len(par), "shards": done, "complete": complete,
                     "accuracy": {"value": pt["accuracy"], "n": len(par), "ci": ci([x["accuracy"] for x in bm]),
                                  "diff_single": (pt["accuracy"] - ps["accuracy"], ci([x["accuracy"] - y["accuracy"] for x, y in zip(bm, bs)]))}}
                for nm, cnt in n_m.items():
                    r[nm] = {"value": pt[nm][0], "n": cnt, "ci": ci([x[nm][0] for x in bm]), "flip": pt[nm][1], "flip_ci": ci([x[nm][1] for x in bm]),
                             "single": {"value": ps[nm][0], "flip": ps[nm][1]},
                             "diff_single": (pt[nm][0] - ps[nm][0], ci([x[nm][0] - y[nm][0] for x, y in zip(bm, bs)])),
                             "flip_diff_single": (pt[nm][1] - ps[nm][1], ci([x[nm][1] - y[nm][1] for x, y in zip(bm, bs)]))}
                flat = {k: [r[v]["value"], list(r[v]["ci"])] for k, v in FLAT.items() if v in r}
                verdict[m] = {**flat, "detail": r}; tab["readers"][m] = {k: v for k, v in r.items() if k not in ("n", "shards", "complete")}
                tab["readers"][m]["shards"] = done; tab["readers"][m]["complete"] = complete
                print(f"{ds} {me:13s} {m:11s} shards regular {len(done['regular'])}/{K} crit {len(done['crit'])}/{K} sg {len(done['sg'])}/{K} n={len(par)} | acc {pt['accuracy']:.3f} "
                      f"[{r['accuracy']['ci'][0]:.3f},{r['accuracy']['ci'][1]:.3f}] (single {ps['accuracy']:.3f}, diff {r['accuracy']['diff_single'][0]:+.3f}) | "
                      + " | ".join(f"{nm} I {r[nm]['value']:.2f} [{r[nm]['ci'][0]:.2f},{r[nm]['ci'][1]:.2f}] flip {r[nm]['flip']*100:+.1f}% (single I {ps[nm][0]:.2f} flip {ps[nm][1]*100:+.1f}%; n {n_m[nm]})"
                                   for nm in n_m), flush=True)
            if verdict:
                d = f"{E}/{name}/analysis"; os.makedirs(d, exist_ok=True); json.dump(verdict, open(f"{d}/verdict_{me}.json", "w"), indent=1)
                if ds == "mb": os.makedirs(P, exist_ok=True); json.dump(tab, open(f"{P}/table_mb_{me}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
