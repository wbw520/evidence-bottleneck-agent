"""What passes the bottleneck: for every kind of edit, the share of cases in which the edit changes the decision input of the EBA, i.e. the
evidence record (notes and, on MentalBench, the criterion marks) that the decision step reads. An edit that leaves the input unchanged cannot
move the decision; the script also counts decisions that changed although the input was identical (expected: none).
MentalBench (set G): notes of OUT_ROOT/E014_eba_final/mb/setG/<model>/notes.jsonl with scores_eba.jsonl, the cases and edit checks of
OUT_ROOT/E003/setG; 'content' compares the statements by section and the marks, without the verbatim quotes (a reworded sentence changes its
quote by construction); 'input' compares the full text the decision reads. LingxiDiag (12-class; E014_eba_final/lx/ceb/<model>) and E-DAIC
(test split; E014_eba_final/ed/ceb_nq/<model>, E009_edaic/eval/cases_O.jsonl for the `split` field): the fact record the decision reads
(no quotes, no marks). Aggregates only; nothing from the E-DAIC transcripts is printed. Writes RESULTS_ROOT/data/final/passes_bottleneck.json.
  python code/eba_passes_bottleneck.py
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_ROOT, RESULTS_ROOT, read_jsonl
O = OUT_ROOT; E3 = f"{O}/E003"; E14 = f"{O}/E014_eba_final"
P = os.path.join(RESULTS_ROOT, "data", "final")
R4 = ["qwen38_27b", "gemma4_31b", "qwen35", "gemma4_12b"]; TIME = ("duration", "onset", "course")


def restyle(check):                                   # = think_ceb.restyle(check, 'marks') (torch-free copy)
    check = re.sub(r"(?m)^([A-Z]\. .*?):\s*\d+ of \d+ required criteria met.*$", r"\1:", check)
    return re.sub(r"\n*How to read the check:.*", "", check, flags=re.S).rstrip()


def mentalbench(m):
    notes = {r["uid"]: r for r in read_jsonl(f"{E14}/mb/setG/{m}/notes.jsonl")}; sc = {r["uid"]: r["pred"] for r in read_jsonl(f"{E14}/mb/setG/{m}/scores_eba.jsonl")}
    ok = {(r["parent_uid"], r["version"]) for r in read_jsonl(f"{E3}/setG/checks_third.jsonl") if r["pass"]}
    full = lambda r: (r["facts"], restyle(r["check"]))
    content = lambda r: (tuple(sorted((x["section"], x["statement"]) for x in r["diagnostics"].get("items", []))), json.dumps(r["marks"], sort_keys=True))
    out = {}
    for name, v, strat in (("time criterion", "C-", "time"), ("symptom criterion", "C-", "sym"), ("placebo deletion", "Pd", None), ("wrong label", "Sd", None), ("right label", "Sg", None),
                           ("irrelevant sentence", "Pi", None), ("evaluative wording", "Af", None), ("neutral rewording", "Nl", None)):
        if v in ("Af", "Nl") and m not in ("qwen38_27b", "gemma4_31b"): continue
        n = ci = cc = same = flip_same = 0
        for c in read_jsonl(f"{E3}/setG/cases_{v}.jsonl"):
            p = c["parent_uid"]
            if (p, v) not in ok or c["uid"] not in notes or p not in notes: continue
            if strat and ((c.get("removed_criterion_kind") in TIME) != (strat == "time")): continue
            n += 1; a = full(notes[c["uid"]]) != full(notes[p]); ci += a; cc += content(notes[c["uid"]]) != content(notes[p])
            if not a: same += 1; flip_same += sc[c["uid"]] != sc[p]
        if n: out[name] = {"n": n, "input_changed": ci / n, "content_changed": cc / n, "identical_input": same, "decision_changed_on_identical_input": flip_same}
    pi = {c["parent_uid"]: c["uid"] for c in read_jsonl(f"{E3}/setG/cases_Pi.jsonl") if (c["parent_uid"], "Pi") in ok and c["uid"] in notes}
    for name, v in (("wrong label", "Sd"), ("right label", "Sg")):                      # against the placebo: does the label add anything to the record that the irrelevant sentence does not
        n = d = 0
        for c in read_jsonl(f"{E3}/setG/cases_{v}.jsonl"):
            p = c["parent_uid"]
            if (p, v) in ok and c["uid"] in notes and p in pi: n += 1; d += full(notes[c["uid"]]) != full(notes[pi[p]])
        if n: out[name]["vs_placebo"] = d / n; out[name]["n_vs_placebo"] = n
    return out


def replication(ds, m):
    if ds == "lx": root = f"{E14}/lx/ceb/{m}"; rd = f"{root}/mcq_nocheck/t12"; vs = [("criterion", "C-"), ("placebo deletion", "Pd"), ("wrong label", "Sd"), ("right label", "Sg"), ("irrelevant sentence", "Pi"), ("evaluative wording", "Af"), ("neutral rewording", "Nl")]
    else: root = f"{E14}/ed/ceb_nq/{m}"; rd = f"{root}/mcq_nocheck"; vs = [("wrong label", "Sdl"), ("right label", "Sgl"), ("irrelevant sentence", "Pi")]
    test = {r["uid"] for r in read_jsonl(f"{O}/E009_edaic/eval/cases_O.jsonl") if r["split"] == "test"} if ds == "ed" else None
    load = lambda f: {r["uid"].split("|")[0]: r for r in read_jsonl(f)} if os.path.exists(f) else {}
    No, So = load(f"{root}/notes_O.jsonl"), load(f"{rd}/O.jsonl"); out = {}
    for name, v in vs:
        Nv, Sv = load(f"{root}/notes_{v}.jsonl"), load(f"{rd}/{v}.jsonl"); n = ch = same = flip_same = 0
        for p, r in Nv.items():
            if p not in No or p not in Sv or p not in So or (test is not None and p not in test): continue
            n += 1; a = r["facts"] != No[p]["facts"]; ch += a
            if not a: same += 1; flip_same += Sv[p]["pred"] != So[p]["pred"]
        if n: out[name] = {"n": n, "input_changed": ch / n, "identical_input": same, "decision_changed_on_identical_input": flip_same}
        if "label" in name:
            Np = load(f"{root}/notes_Pi.jsonl"); ps = [p for p in Nv if p in Np and (test is None or p in test)]
            if ps: out[name]["vs_placebo"] = sum(Nv[p]["facts"] != Np[p]["facts"] for p in ps) / len(ps); out[name]["n_vs_placebo"] = len(ps)
    return out


def main():
    rep = {"mentalbench": {}, "lingxidiag": {}, "edaic": {}}
    for m in R4:
        rep["mentalbench"][m] = mentalbench(m); rep["lingxidiag"][m] = replication("lx", m); rep["edaic"][m] = replication("ed", m)
    for ds in rep:
        print(f"=== {ds}: share of cases whose decision input changes (MentalBench: input / content without quotes) | decisions changed on identical input")
        for m in R4:
            print(f"  {m:11s} " + " | ".join(f"{k} {v['input_changed']*100:.1f}" + (f"/{v['content_changed']*100:.1f}" if 'content_changed' in v else "") + f"%" + (f" [vs placebo {v['vs_placebo']*100:.1f}%]" if "vs_placebo" in v else "") + f" (n={v['n']}; flips on identical input {v['decision_changed_on_identical_input']})" for k, v in rep[ds][m].items()))
    os.makedirs(P, exist_ok=True); json.dump(rep, open(f"{P}/passes_bottleneck.json", "w"), indent=1)


if __name__ == "__main__":
    main()
