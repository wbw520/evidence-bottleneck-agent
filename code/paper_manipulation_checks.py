"""Manipulation checks: affect change caused by each MentalBench edit, for the edits that passed the checks
(E003/set<S>/checks_third.jsonl, pass = True), both sets (G and Q). Measures, edited minus original, in SDs of the original cases:
dz (affect composite of check_perturbations.py), dz_indep (its VADER + emotion-classifier components, which do not count marker words),
nrc_int / nrc_ar (NRC emotion-intensity and NRC-VAD arousal, from E003/set<S>/affect.jsonl; not used by the checks).
Mean with a 95% percentile bootstrap interval over edits (1,000 resamples, seed 20261004). C- and Pd are also given separately for
time-course and symptom criteria (keys C-_time, C-_sym, Pd_time, Pd_sym).
  python code/paper_manipulation_checks.py   ->  <RESULTS_ROOT>/data/manipulation_checks.json
"""
import json, os, random, statistics as st
from common import OUT_ROOT, RESULTS_ROOT

E3 = f"{OUT_ROOT}/E003"
OUT = f"{RESULTS_ROOT}/data/manipulation_checks.json"
VERSIONS = ["C-", "Pd", "A+", "Ps", "Af", "Nl", "Sd", "Sg", "Pi", "A-", "A++", "Ps2", "A--", "N"]


def main():
    out = {}
    for S in ("G", "Q"):
        chk = {(r["parent_uid"], r["version"]): r for r in map(json.loads, open(f"{E3}/set{S}/checks_third.jsonl"))}
        aff = {(r["parent_uid"], r["version"]): r for r in map(json.loads, open(f"{E3}/set{S}/affect.jsonl"))}
        out[S] = {}
        TIME = ("duration", "onset", "course")       # C- and Pd split by the kind of the removed criterion (the rows of the edits table)
        kind = {r["parent_uid"]: ("time" if r.get("removed_criterion_kind") in TIME else "sym") for r in map(json.loads, open(f"{E3}/set{S}/cases_C-.jsonl"))}
        for v in VERSIONS + ["C-_time", "C-_sym", "Pd_time", "Pd_sym"]:
            base, _, strat = v.partition("_")
            rows = [r for (p, vv), r in chk.items() if vv == base and r.get("pass") and (not strat or kind.get(p) == strat)]
            if strat: v_ = v; v = base
            ps = [r["parent_uid"] for r in rows]
            lex = lambda k: [aff[(p, v)][k] - aff[(p, "O")][k] for p in ps
                             if (p, v) in aff and (p, "O") in aff and aff[(p, v)].get(k) is not None]
            series = {"dz": [r["dz_affect"] for r in rows], "dz_indep": [r.get("dz_affect_independent_components", 0) for r in rows],
                      "nrc_int": lex("nrc_emotion_intensity_z"), "nrc_ar": lex("nrc_arousal_z")}
            rng = random.Random(20261004)

            def ci(x):
                b = sorted(st.mean(rng.choice(x) for _ in x) for _ in range(1000)); return (b[24], b[974])
            key = v_ if strat else v
            out[S][key] = {"n": len(rows), **{k: (st.mean(x), ci(x)) for k, x in series.items()}}
            o = out[S][key]
            print(S, key, o["n"], " ".join(f"{k} {o[k][0]:+.2f} [{o[k][1][0]:+.2f},{o[k][1][1]:+.2f}]" for k in series))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
