"""Raw and placebo-subtracted shifts of the single prompt on MentalBench set G for every reader (both are drawn in Fig. 1(b)): per kind
of information the root-mean-square shift of the gold log-odds under the edit (raw), under its placebo, and the influence
I = sqrt(max(0, MS(edit) - MS(placebo))), on the parents whose edit and placebo passed the checks (same pairs as paper_table_influence.py).
The irrelevant sentence has no placebo (raw = I). Emotional markers: paper_markers_mean.py.
Reads E003/O/scores, E003/setG/{cases_<version>.jsonl, checks_third.jsonl, scores}; writes <RESULTS_ROOT>/data/final/raw_shifts_setG.json.
  python code/paper_raw_shifts.py
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_ROOT, RESULTS_ROOT, read_jsonl
O = OUT_ROOT; E3 = f"{O}/E003"
P = os.path.join(RESULTS_ROOT, "data", "final")
READERS = ["qwen38_27b", "qwen35", "gemma4_31b", "gemma4_12b", "gemma4_e4b", "llama31", "phi4", "granite", "falcon3", "gpt_oss_120b"]
ROWS = [("symptom criterion", "C-", "Pd", "sym"), ("time criterion", "C-", "Pd", "time"), ("wrong label Sd", "Sd", "Pi", None), ("right label Sg", "Sg", "Pi", None),
        ("wording Af", "Af", "Nl", None), ("irrelevant Pi", "Pi", None, None)]
TIME = ("duration", "onset", "course")


def lse(xs): m = max(xs); return m + math.log(sum(math.exp(x - m) for x in xs))
def lo(lp, g): return lp[g] - lse([v for k, v in lp.items() if k != g])


def main():
    ok = {(r["parent_uid"], r["version"]) for r in read_jsonl(f"{E3}/setG/checks_third.jsonl") if r["pass"]}
    vs = sorted({r[1] for r in ROWS} | {r[2] for r in ROWS if r[2]}); cases = {}
    for v in vs: cases.update({c["uid"]: c for c in read_jsonl(f"{E3}/setG/cases_{v}.jsonl")})
    out = {}
    for m in READERS:
        sc = {r["uid"]: r for r in read_jsonl(f"{E3}/O/scores/{m}.jsonl")}
        for v in vs: sc.update({r["uid"]: r for r in read_jsonl(f"{E3}/setG/scores/{m}/{v}.jsonl")})
        by = {}
        for c in cases.values():
            if (c["parent_uid"], c["version"]) in ok and c["uid"] in sc and c["parent_uid"] in sc: by.setdefault(c["parent_uid"], {})[c["version"]] = c
        sh = lambda c: lo(sc[c["uid"]]["logp"], c["gold"]) - lo(sc[c["parent_uid"]]["logp"], c["gold"]); out[m] = {}
        for name, T, Pl, strat in ROWS:
            ps = [p for p, d in by.items() if T in d and (Pl is None or Pl in d) and (strat is None or ((d[T].get("removed_criterion_kind") in TIME) == (strat == "time")))]
            msT = sum(sh(by[p][T]) ** 2 for p in ps) / len(ps); msP = sum(sh(by[p][Pl]) ** 2 for p in ps) / len(ps) if Pl else 0.0
            out[m][name] = {"n": len(ps), "raw": math.sqrt(msT), "placebo": math.sqrt(msP) if Pl else None, "I": math.sqrt(max(0.0, msT - msP))}
        print(f"{m:13s} " + " | ".join(f"{k.split()[0]} raw {v['raw']:.2f} I {v['I']:.2f}" for k, v in out[m].items()), flush=True)
    os.makedirs(P, exist_ok=True); json.dump({"readers": out}, open(f"{P}/raw_shifts_setG.json", "w"), indent=1)


if __name__ == "__main__":
    main()
