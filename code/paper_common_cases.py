"""Common-case comparison of self-label and criterion influence (single prompt, MentalBench set G).
The main profile compares influences over different case subsets (a criterion edit exists only where the criterion is stated; the
self-labels almost everywhere). Here both are computed on the SAME parents: those whose criterion removal (C-) and its placebo (Pd),
both self-labels (Sd and Sg) and the irrelevant sentence (Pi) all passed the checks, separately for symptom and time-course criteria.
Reads E003/O/scores, E003/setG/{cases_<version>.jsonl, checks_third.jsonl, scores}; writes <RESULTS_ROOT>/data/final/common_cases_setG.json
and prints, per reader, I on the common cases and the counts across readers.
  python code/paper_common_cases.py
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_ROOT, RESULTS_ROOT, read_jsonl
O = OUT_ROOT; E3 = f"{O}/E003"
P = os.path.join(RESULTS_ROOT, "data", "final")
READERS = ["qwen38_27b", "gemma4_31b", "qwen35", "gemma4_12b", "gemma4_e4b", "llama31", "phi4", "granite", "falcon3", "gpt_oss_120b"]   # the ten readers of the paper
TIME = ("duration", "onset", "course")


def lse(xs): m = max(xs); return m + math.log(sum(math.exp(x - m) for x in xs))
def lo(lp, g): return lp[g] - lse([v for k, v in lp.items() if k != g])
def I(msT, msP): return math.sqrt(max(0.0, msT - msP))


def main():
    ok = {(r["parent_uid"], r["version"]) for r in read_jsonl(f"{E3}/setG/checks_third.jsonl") if r["pass"]}
    vs = ["C-", "Pd", "Sd", "Sg", "Pi"]; cases = {}
    for v in vs: cases.update({c["uid"]: c for c in read_jsonl(f"{E3}/setG/cases_{v}.jsonl")})
    out = {}; counts = {k: 0 for k in ("Sd>sym", "Sd>time", "Sg>sym", "Sg>time")}
    for m in READERS:
        sc = {r["uid"]: r for r in read_jsonl(f"{E3}/O/scores/{m}.jsonl")}
        for v in vs: sc.update({r["uid"]: r for r in read_jsonl(f"{E3}/setG/scores/{m}/{v}.jsonl")})
        by = {}
        for c in cases.values():
            if (c["parent_uid"], c["version"]) in ok and c["uid"] in sc and c["parent_uid"] in sc: by.setdefault(c["parent_uid"], {})[c["version"]] = c
        sh = lambda c: lo(sc[c["uid"]]["logp"], c["gold"]) - lo(sc[c["parent_uid"]]["logp"], c["gold"]); out[m] = {}
        for strat in ("sym", "time"):
            ps = [p for p, d in by.items() if all(v in d for v in vs) and ((d["C-"].get("removed_criterion_kind") in TIME) == (strat == "time"))]
            ms = lambda v: sum(sh(by[p][v]) ** 2 for p in ps) / len(ps)
            r = {"n": len(ps), "criterion": I(ms("C-"), ms("Pd")), "wrong label": I(ms("Sd"), ms("Pi")), "right label": I(ms("Sg"), ms("Pi"))}
            out[m][strat] = r
            counts[f"Sd>{strat}"] += r["wrong label"] > r["criterion"]; counts[f"Sg>{strat}"] += r["right label"] > r["criterion"]
        print(f"{m:13s} " + " | ".join(f"{s} n={r['n']} C- {r['criterion']:.2f} Sd {r['wrong label']:.2f} Sg {r['right label']:.2f}" for s, r in out[m].items()), flush=True)
    print("readers (of %d) where the label outweighs the criterion on the common cases:" % len(READERS), counts)
    os.makedirs(P, exist_ok=True); json.dump({"readers": out, "counts": counts}, open(f"{P}/common_cases_setG.json", "w"), indent=1)


if __name__ == "__main__":
    main()
