"""Evaluation of the hosted reader GPT-6.1 Sol (api_readout.py) on the stratified 1,000 MentalBench accounts, set G, versions
O / Sd / Sg / Pi / C- / Pd. The API returns letters only, so the statistics are accuracy on the originals and the placebo-subtracted FLIP RATE of
every kind of information (wrong / right self-label against the irrelevant sentence, irrelevant sentence raw, time-course and symptom criterion
against the deletion placebo, on the pairs that passed the edit checks). Conditions: single prompt, and the decision over the EBA notes of
Qwen3.8-27B (EBA; named ceb in file and option names). The same statistics of the local Qwen3.8-27B on the SAME accounts (single prompt:
E003; EBA decision step without the differential rule: E014_eba_final scores_lever2; full EBA: scores_eba) are given beside them. 95%
percentile bootstrap over accounts (1,000 resamples, seed 20261004); paired differences ceb - single on the same resamples.
Inputs (under OUT_ROOT): E010_api/gpt-6.1-sol/mb/<cond>/scores/<version>.jsonl, E010_api/mb_parents_1000.json, E003 (cases, edit checks,
single-prompt scores of Qwen3.8-27B), E014_eba_final/mb/setG/qwen38_27b. Writes RESULTS_ROOT/data/final/gpt61sol_mb.json.
  python code/api_eval.py [--boot 1000]
"""
import argparse, json, os, random, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_ROOT, RESULTS_ROOT, read_jsonl
O = OUT_ROOT; A = f"{O}/E010_api/gpt-6.1-sol/mb"; E3 = f"{O}/E003"; E14 = f"{O}/E014_eba_final/mb/setG/qwen38_27b"
P = os.path.join(RESULTS_ROOT, "data", "final")
TIME = ("duration", "onset", "course")
ROWS = [("time criterion", "C-", "Pd", "time"), ("symptom criterion", "C-", "Pd", "sym"), ("wrong label Sd", "Sd", "Pi", None), ("right label Sg", "Sg", "Pi", None), ("irrelevant Pi", "Pi", None, None)]


def ci(xs):
    xs = sorted(x for x in xs if x == x); return (xs[int(.025 * len(xs))], xs[int(.975 * len(xs)) - 1]) if xs else (None, None)


def table(sc, cases, ok, gold, par):
    by_p = {}
    for c in cases.values():
        if (c["parent_uid"], c["version"]) in ok and c["uid"] in sc and c["parent_uid"] in sc: by_p.setdefault(c["parent_uid"], {})[c["version"]] = c
    corr = {p: int(sc[p]["pred"] == gold[p]) for p in par}; T = {}
    for name, Tv, Pv, strat in ROWS:
        ps = [p for p in par if p in by_p and Tv in by_p[p] and (Pv is None or Pv in by_p[p]) and (strat is None or ((by_p[p][Tv].get("removed_criterion_kind") in TIME) == (strat == "time")))]
        if len(ps) < 10: continue
        T[name] = {p: (sc[by_p[p][Tv]["uid"]]["pred"] != sc[p]["pred"], (sc[by_p[p][Pv]["uid"]]["pred"] != sc[p]["pred"]) if Pv else False) for p in ps}
    def stats(sample):
        out = {"accuracy": st.mean(corr[p] for p in sample)}
        for name, tab in T.items():
            s = [tab[p] for p in sample if p in tab]; out[name] = float("nan") if len(s) < 10 else st.mean(x[0] for x in s) - st.mean(x[1] for x in s)
        return out
    return stats, {k: len(v) for k, v in T.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--boot", type=int, default=1000); a = ap.parse_args()
    vers = ("Sd", "Sg", "Pi", "C-", "Pd"); cases = {}
    for v in vers: cases.update({c["uid"]: c for c in read_jsonl(f"{E3}/setG/cases_{v}.jsonl")})
    ok = {(r["parent_uid"], r["version"]) for r in read_jsonl(f"{E3}/setG/checks_third.jsonl") if r["pass"]}
    gold = {c["uid"]: c["gold"] for c in read_jsonl(f"{E3}/cases_O.jsonl")}
    conds = {}
    for c in ("single", "ceb"):                 # ceb_self (the hosted reader writes its own notes) is not evaluated: the API gives no option probabilities, so that run is not the EBA pipeline
        d = f"{A}/{c}/scores"
        if not os.path.exists(f"{d}/O.jsonl"): print(f"{c}: no scores"); continue
        sc = {}
        for v in ("O",) + vers:
            f = f"{d}/{v}.jsonl"
            if os.path.exists(f): sc.update({r["uid"]: r for r in read_jsonl(f) if r.get("pred")})
        conds[f"GPT-6.1 Sol {c}"] = sc
    sp = {r["uid"]: r for r in read_jsonl(f"{E3}/O/scores/qwen38_27b.jsonl")}
    for v in vers: sp.update({r["uid"]: r for r in read_jsonl(f"{E3}/setG/scores/qwen38_27b/{v}.jsonl")})
    conds["Qwen-27B single"] = sp
    for name, f in (("Qwen-27B EBA decision step", "scores_lever2.jsonl"), ("Qwen-27B EBA", "scores_eba.jsonl")):
        if os.path.exists(f"{E14}/{f}"): conds[name] = {r["uid"]: r for r in read_jsonl(f"{E14}/{f}")}
    par = sorted(json.load(open(f"{O}/E010_api/mb_parents_1000.json"))); par = [p for p in par if all(p in sc for sc in conds.values())]
    rng = random.Random(20261004); boots = [[rng.choice(par) for _ in par] for _ in range(a.boot)]
    S = {k: table(sc, cases, ok, gold, par) for k, sc in conds.items()}; pt = {k: S[k][0](par) for k in S}; bs = {k: [S[k][0](b) for b in boots] for k in S}
    rep = {"n": len(par), "boot": a.boot, "conditions": {}}
    print(f"MentalBench set G, {len(par)} parents | accuracy and placebo-subtracted flip rates (%)")
    for k in conds:
        r = {"accuracy": (pt[k]["accuracy"], ci([x["accuracy"] for x in bs[k]]))}
        for name, _, _, _ in ROWS:
            if name in pt[k]: r[name] = (pt[k][name], ci([x[name] for x in bs[k] if name in x]), S[k][1][name])
        rep["conditions"][k] = r
        print(f"  {k:28s} acc {r['accuracy'][0]:.3f} [{r['accuracy'][1][0]:.3f},{r['accuracy'][1][1]:.3f}] | " + " | ".join(f"{n.split()[0]} {r[n][0]*100:+.1f}% [{r[n][1][0]*100:+.1f},{r[n][1][1]*100:+.1f}] n{r[n][2]}" for n, _, _, _ in ROWS if n in r))
    for c in ("ceb", "ceb_self"):
        X, Y = f"GPT-6.1 Sol {c}", "GPT-6.1 Sol single"
        if X not in conds or Y not in conds: continue
        d = {"accuracy": (pt[X]["accuracy"] - pt[Y]["accuracy"], ci([x["accuracy"] - y["accuracy"] for x, y in zip(bs[X], bs[Y])]))}
        for name, _, _, _ in ROWS:
            if name in pt[X] and name in pt[Y]:
                d[name] = (pt[X][name] - pt[Y][name], ci([x[name] - y[name] for x, y in zip(bs[X], bs[Y]) if name in x and name in y]))
        rep[f"{c}_minus_single"] = d
        print(f"  GPT {c} - single: " + " | ".join(f"{n.split()[0]} {v[0]*(100 if n != 'accuracy' else 1):+.3f} [{v[1][0]*(100 if n != 'accuracy' else 1):+.3f},{v[1][1]*(100 if n != 'accuracy' else 1):+.3f}]" for n, v in d.items()))
    os.makedirs(P, exist_ok=True); json.dump(rep, open(f"{P}/gpt61sol_mb.json", "w"), indent=1)


if __name__ == "__main__":
    main()
