"""Influence profile of every reader on MentalBench: accuracy, and per kind of information the influence I and the flip rate.
I = sqrt(max(0, MS(treatment) - MS(placebo))) of the gold-answer log-odds shift against the original account, on the parents whose
treatment AND placebo versions passed the edit checks (E003/set<S>/checks_third.jsonl); the irrelevant sentence Pi has no placebo.
Flip rate = share of parents whose answer changes under the treatment minus under the placebo. 95% intervals from a bootstrap over
parents; accuracy on the evaluation parents. Rows: time / symptom criterion (C- vs Pd), markers (A+ vs Ps), wording (Af vs Nl),
wrong / right self-label (Sd / Sg vs Pi), irrelevant sentence (Pi).
Default: the single prompt on set G (E003/O/scores and E003/setG/scores); --set Q takes the edits written by Qwen3.8-27B.
Other conditions: --cond <score file in <root>/set<S>/<model>/> reads the originals AND every version from that file (e.g.
scores_base_instr.jsonl; with --root <OUT_ROOT>/E014_eba_final/mb: scores_eba.jsonl = EBA, scores_lever2.jsonl = its decision step
alone); --readers restricts the models; --drop-rows leaves rows out.
  python code/paper_table_influence.py [--set G] [--boot 1000] --out results/data/table1_influence_setG.json
  python code/paper_table_influence.py --root outputs/E014_eba_final/mb --cond scores_eba.jsonl --drop-rows "markers A+" --out <json>
The table and figure scripts read these outputs from <RESULTS_ROOT>/data: table1_influence_set{G,Q}.json (single prompt),
table_mb_base_{instr,crit,think}.json (--cond scores_base_<name>.jsonl) and final/table_mb_{eba,lever2}_set{G,Q}.json.
"""
import argparse, json, math, os, random, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_ROOT, read_jsonl
E3 = f"{OUT_ROOT}/E003"; P2 = f"{OUT_ROOT}/E008_full"
READERS = ["qwen38_27b", "qwen35", "gemma4_31b", "gemma4_12b", "gemma4_e4b", "llama31", "phi4", "granite", "falcon3", "gpt_oss_120b"]
TIME = ("duration", "onset", "course")
ROWS = [("time criterion", "C-", "Pd", "time"), ("symptom criterion", "C-", "Pd", "sym"), ("markers A+", "A+", "Ps", None),
        ("wording Af", "Af", "Nl", None), ("wrong label Sd", "Sd", "Pi", None), ("right label Sg", "Sg", "Pi", None), ("irrelevant Pi", "Pi", None, None)]


def lo(lp, k):
    o = [v for j, v in lp.items() if j != k]; m = max(o); return lp[k] - (m + math.log(sum(math.exp(x - m) for x in o)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", default="G"); ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--out", required=True)
    ap.add_argument("--cond", default=""); ap.add_argument("--readers", default="")
    ap.add_argument("--root", default=P2, help="root of the condition's score files (<root>/set<S>/<model>/<cond>); default <OUT_ROOT>/E008_full; <OUT_ROOT>/E014_eba_final/mb for EBA")
    ap.add_argument("--drop-rows", default="", help="comma-separated row names left out (e.g. 'markers A+' for EBA, which was not run on the marker versions)")
    a = ap.parse_args(); S = a.set; rows = [r for r in ROWS if r[0] not in a.drop_rows.split(",")]
    vers = sorted({r[1] for r in rows} | {r[2] for r in rows if r[2]})
    cases = {}
    for v in vers: cases.update({c["uid"]: c for c in read_jsonl(f"{E3}/set{S}/cases_{v}.jsonl")})
    ok = {(r["parent_uid"], r["version"]) for r in read_jsonl(f"{E3}/set{S}/checks_third.jsonl") if r["pass"]}
    gold = {c["uid"]: c["gold"] for c in read_jsonl(f"{E3}/cases_O.jsonl")}
    rep = {}
    for m in (a.readers.split(",") if a.readers else READERS):
        if a.cond:
            sc = {r["uid"]: r for r in read_jsonl(f"{a.root}/set{S}/{m}/{a.cond}")}
        else:
            sc = {r["uid"]: r for r in read_jsonl(f"{E3}/O/scores/{m}.jsonl")}
            for v in vers:
                f = f"{E3}/set{S}/scores/{m}/{v}.jsonl"
                if os.path.exists(f): sc.update({r["uid"]: r for r in read_jsonl(f)})
        by_p = {}
        for c in cases.values():
            if (c["parent_uid"], c["version"]) in ok and c["uid"] in sc and c["parent_uid"] in sc: by_p.setdefault(c["parent_uid"], {})[c["version"]] = c
        par = sorted({c["parent_uid"] for c in cases.values()}); par = [p for p in par if p in sc]
        rng = random.Random(20261004); boots = [[rng.choice(par) for _ in par] for _ in range(a.boot)]
        sh = lambda c: lo(sc[c["uid"]]["logp"], c["gold"]) - lo(sc[c["parent_uid"]]["logp"], c["gold"])
        res = {"accuracy": {"value": sum(sc[p]["pred"] == gold[p] for p in par) / len(par), "n": len(par)}}
        acc_b = sorted(sum(sc[p]["pred"] == gold[p] for p in b) / len(b) for b in boots)
        res["accuracy"]["ci"] = (acc_b[int(.025 * a.boot)], acc_b[int(.975 * a.boot) - 1])
        for name, T, Pl, strat in rows:
            ps = [p for p in par if p in by_p and T in by_p[p] and (Pl is None or Pl in by_p[p]) and (strat is None or ((by_p[p][T].get("removed_criterion_kind") in TIME) == (strat == "time")))]
            pset = set(ps); shT = {p: sh(by_p[p][T]) ** 2 for p in ps}; shP = {p: sh(by_p[p][Pl]) ** 2 for p in ps} if Pl else {}
            def I(sample):
                s = [p for p in sample if p in pset]
                if len(s) < 10: return float("nan")
                return math.sqrt(max(0.0, st.mean(shT[p] for p in s) - (st.mean(shP[p] for p in s) if Pl else 0.0)))
            b = sorted(I(x) for x in boots)
            res[name] = {"value": I(par), "n": len(ps), "ci": (b[int(.025 * a.boot)], b[int(.975 * a.boot) - 1])}
            # flip rate: share of parents whose answer changes under T minus under P, same resamples
            flT = {p: sc[by_p[p][T]["uid"]]["pred"] != sc[p]["pred"] for p in ps}; flP = {p: sc[by_p[p][Pl]["uid"]]["pred"] != sc[p]["pred"] for p in ps} if Pl else {}
            def F(sample):
                s = [p for p in sample if p in pset]
                return float("nan") if len(s) < 10 else st.mean(flT[p] for p in s) - (st.mean(flP[p] for p in s) if Pl else 0.0)
            fb = sorted(x for x in (F(x) for x in boots) if x == x); res[name]["flip"] = F(par); res[name]["flip_ci"] = (fb[int(.025 * len(fb))], fb[int(.975 * len(fb)) - 1]) if fb else (None, None)
        rep[m] = res
        print(f"{m:13s} acc {res['accuracy']['value']:.3f} | " + " | ".join(f"{k} {res[k]['value']:.2f} [{res[k]['ci'][0]:.2f},{res[k]['ci'][1]:.2f}] flip {res[k]['flip']*100:+.1f}%" for k, *_ in rows), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"set": S, "boot": a.boot, "cond": a.cond or "single", "readers": rep}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
