"""Score the annotation files returned by the clinicians against the model outputs kept in key.json (clinician_annotation_build.py).
  python code/clinician_annotation_score.py <file of rater 1>.json <file of rater 2>.json
A: share of rated notes judged correct / partial / wrong; omission (none / minor / major) and leakage rates per dataset.
B: agreement of each rater's criterion marks with EBA's verifier (raw agreement, Cohen's kappa over MET / CONTRADICTED / NOT STATED).
C: share of criterion removals judged to remove all / part / none of the criterion's evidence, of placebos judged unrelated to it, and
   of versions judged to change other clinical information. With two raters, inter-rater agreement and kappa are printed for the A note
   labels, B and the C criterion judgements.
Raters are P1, P2 in the order of the files given. Reads RESULTS_ROOT/clinician-annotation/key.json; the aggregates go to
RESULTS_ROOT/data/final/clinician_eval.json.
"""
import collections, json, os, sys
from common import RESULTS_ROOT

KEY = f"{RESULTS_ROOT}/clinician-annotation/key.json"
OUT = f"{RESULTS_ROOT}/data/final/clinician_eval.json"


def kappa(pairs):
    pairs = [(a, b) for a, b in pairs if a and b]
    if not pairs: return float("nan"), float("nan"), 0
    cats = sorted({x for p in pairs for x in p}); n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, po, n


def share(c): t = sum(c.values()); return {k: f"{v} ({100 * v / t:.1f}%)" for k, v in sorted(c.items())} if t else {}
def frac(c, k): t = sum(c.values()); return c[k] / t if t else float("nan")
def note_labels(a): return {k: v for k, v in a.items() if k.startswith("n") and k[1:].isdigit()}


def score(r, key):
    out = {"A": {}}
    print(f"===== {r['rater']}  ({r.get('complete')})")
    for ds in ("MB", "LX"):
        notes, omit, leak = collections.Counter(), collections.Counter(), collections.Counter()
        for iid, a in r["A"].items():
            if f"-{ds}-" not in iid: continue
            notes.update(note_labels(a).values())
            if a.get("omit"): omit[a["omit"]] += 1
            if a.get("leak"): leak[a["leak"]] += 1
        print(f"A {ds}: notes {share(notes)} | omission {share(omit)} | label/irrelevant {share(leak)}")
        out["A"][ds] = {"notes": dict(notes), "omission": dict(omit), "leak": dict(leak), "accurate": frac(notes, "correct"),
                        "partial": frac(notes, "partial"), "wrong": frac(notes, "wrong"), "major_omission": frac(omit, "major"),
                        "label": frac(leak, "label"), "irrelevant": frac(leak, "irrelevant")}
    pairs = [(m, key["B"][iid]["model_marks"].get(cid)) for iid, b in r["B"].items() for cid, m in b.items() if cid != "note"]
    k, po, n = kappa(pairs); print(f"B: {n} criteria, agreement {po:.3f}, kappa vs EBA {k:.3f}")
    out["B"] = {"n": n, "agreement": po, "kappa": k}
    rem, pla, other = collections.Counter(), collections.Counter(), collections.Counter()
    for iid, c in r["C"].items():
        for v in ("X", "Y"):
            role = key["C"][iid][v]
            if c.get(v + "_crit"): (rem if role == "removal" else pla)[c[v + "_crit"]] += 1
            if c.get(v + "_other"): other[(role, c[v + "_other"])] += 1
    print(f"C: removals {share(rem)} | placebos {share(pla)} | other clinical change {dict(other)}")
    oc = lambda role: other[(role, "yes")] / (other[(role, "yes")] + other[(role, "no")])
    out["C"] = {"removal": dict(rem), "placebo": dict(pla), "removal_all": frac(rem, "all"), "placebo_none": frac(pla, "none"),
                "other_removal": oc("removal"), "other_placebo": oc("placebo")}
    return out


def main(files):
    key = json.load(open(KEY))["key"]; R = [json.load(open(f)) for f in files]
    res = {"raters": {f"P{i + 1}": score(r, key) for i, r in enumerate(R)}}
    if len(R) == 2:
        a, b = R
        pa = [(a["A"].get(i, {}).get(k), v) for i, x in b["A"].items() for k, v in note_labels(x).items()]
        pb = [(a["B"].get(i, {}).get(k), v) for i, x in b["B"].items() for k, v in x.items() if k != "note"]
        pc = [(a["C"].get(i, {}).get(f), x.get(f)) for i, x in b["C"].items() for f in ("X_crit", "Y_crit")]
        res["inter"] = {}
        for name, p in (("A_notes", pa), ("B_criteria", pb), ("C_criterion", pc)):
            k, po, n = kappa(p); res["inter"][name] = {"kappa": k, "agreement": po, "n": n}
            print(f"inter-rater {name}: kappa {k:.3f}, agreement {po:.3f} (n={n})")
    os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
