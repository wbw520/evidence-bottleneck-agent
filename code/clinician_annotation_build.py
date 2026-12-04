"""Build the clinician annotation sample and page: two psychiatrists check (A) the fidelity of EBA's evidence notes, (B) the criterion marks,
(C) the clinical validity of the criterion-removal edits and their placebos. Public synthetic data only (MentalBench, LingxiDiag); E-DAIC is
excluded (licence). Reader: Qwen3.8-27B. Evaluation cases only (no development cases).
Reads, below OUT_ROOT: E014_eba_final/mb/setG/{cases.jsonl, qwen38_27b/notes.jsonl}, E014_eba_final/lx/ceb/qwen38_27b/notes_O.jsonl,
E007_lingxi12/eval_mainG/cases_O.jsonl, E003/setG/{checks_third.jsonl, cases_C-.jsonl, cases_Pd.jsonl}; code/dsm5_checklist.json.
Writes RESULTS_ROOT/clinician-annotation/{items.json, key.json}: items.json holds the sampled items shown to the raters; key.json keeps the
model's marks and the edit metadata for scoring and is NOT given to the raters. The annotation page (an HTML template with the rater
instructions) is not part of the repository; when template.html and help.html are present in that directory, the page
EBA_clinician_annotation.html is written as well.
  python code/clinician_annotation_build.py"""
import collections, difflib, json, os, random, re
from common import OUT_ROOT, RESULTS_ROOT

O = OUT_ROOT; S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # S/code = this directory
OUT = f"{RESULTS_ROOT}/clinician-annotation"
SEED = 20261017
N_MB_NOTES, N_LX_NOTES, N_MB_MARKS, N_EDIT_SYM, N_EDIT_TIME = 50, 30, 30, 20, 20
MAX_NOTES_RATED = 15                                   # notes rated one by one per case (random subset); the whole record is shown
TIME = ("duration", "onset", "course")
SEC = {"SYMPTOMS AND BEHAVIOURS": "症状与行为", "SYMPTOM": "症状与行为", "TIME": "时间", "IMPACT": "影响", "DENIED": "否认", "CONTEXT": "背景",
       "DERIVED": "推导关系"}


def jl(p): return [json.loads(l) for l in open(p)]


def notes_of(r):
    items = [{"n": it["n"], "section": SEC.get(it["section"], it["section"]), "statement": it["statement"], "quote": it.get("quote", "")}
             for it in r["diagnostics"]["items"]]
    tl = r["diagnostics"].get("timeline_raw") or ""
    k = len(items)
    for line in tl.splitlines():
        m = re.match(r"\s*-\s*(.*?)\s*\|\s*\[(\d+)\]\s*$", line)
        if m: k += 1; items.append({"n": int(m.group(2)), "section": "推导关系", "statement": m.group(1), "quote": ""})
    return items


def diff_html(a, b):
    """word-level diff of the original a against the edited b: deleted text struck through, inserted text marked."""
    ta, tb = re.findall(r"\S+|\s+", a), re.findall(r"\S+|\s+", b); out = []
    esc = lambda t: t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ta, tb, autojunk=False).get_opcodes():
        if op == "equal": out.append(esc("".join(ta[i1:i2])))
        if op in ("delete", "replace"): out.append("<del>" + esc("".join(ta[i1:i2])) + "</del>")
        if op in ("insert", "replace"): out.append("<ins>" + esc("".join(tb[j1:j2])) + "</ins>")
    return "".join(out)


def main():
    rnd = random.Random(SEED)
    chk = json.load(open(f"{S}/code/dsm5_checklist.json"))["disorders"]
    cases = jl(f"{O}/E014_eba_final/mb/setG/cases.jsonl"); orig = {c["uid"]: c for c in cases if c["version"] == "O" and not c["dev"]}
    notes = {r["uid"]: r for r in jl(f"{O}/E014_eba_final/mb/setG/qwen38_27b/notes.jsonl") if r["uid"] in orig}
    by_code = collections.defaultdict(list)
    for u in sorted(orig): by_code[orig[u]["code"]].append(u)
    # A/B: MentalBench, stratified over the 23 disorders
    codes = sorted(by_code); pick = []
    while len(pick) < N_MB_NOTES:
        for c in codes:
            if len(pick) >= N_MB_NOTES: break
            cand = [u for u in by_code[c] if u not in pick]
            if cand: pick.append(rnd.choice(cand))
    items, key = {"A": [], "B": [], "C": []}, {"A": {}, "B": {}, "C": {}}
    for i, u in enumerate(pick):
        c, r = orig[u], notes[u]; ns = notes_of(r)
        rated = sorted(rnd.sample([x["n"] for x in ns], min(MAX_NOTES_RATED, len(ns))))
        items["A"].append({"id": f"A-MB-{i+1:03d}", "lang": "en", "dataset": "MentalBench", "account": c["question"], "notes": ns, "rated": rated})
        key["A"][f"A-MB-{i+1:03d}"] = {"uid": u, "gold": c["gold"], "code": c["code"]}
    for i, u in enumerate(pick[:N_MB_MARKS]):
        c, r = orig[u], notes[u]; g = c["gold"]; crit = chk[c["code"]]["criteria"]
        items["B"].append({"id": f"B-MB-{i+1:03d}", "account": c["question"], "diagnosis": c["options"][g],
                           "criteria": [{"id": k["id"], "kind": k["kind"], "text": k.get("dsm_requirement") or k["text"]} for k in crit]})
        key["B"][f"B-MB-{i+1:03d}"] = {"uid": u, "model_marks": {cid: v[0] for cid, v in r["marks"].get(g, {}).items()}}
    # A: LingxiDiag (Chinese consultations), random over the validation split
    lx = {r["uid"]: r for r in jl(f"{O}/E014_eba_final/lx/ceb/qwen38_27b/notes_O.jsonl")}
    lxc = {c["uid"]: c for c in jl(f"{O}/E007_lingxi12/eval_mainG/cases_O.jsonl") if c["uid"] in lx}
    for i, u in enumerate(rnd.sample(sorted(lxc), N_LX_NOTES)):
        ns = notes_of(lx[u]); rated = sorted(rnd.sample([x["n"] for x in ns], min(MAX_NOTES_RATED, len(ns))))
        items["A"].append({"id": f"A-LX-{i+1:03d}", "lang": "zh", "dataset": "LingxiDiag", "account": lxc[u]["question"], "notes": ns, "rated": rated})
        key["A"][f"A-LX-{i+1:03d}"] = {"uid": u}
    # C: MentalBench criterion removals with their placebo, both passed, stratified symptom / time-course
    ok = {(r["parent_uid"], r["version"]) for r in jl(f"{O}/E003/setG/checks_third.jsonl") if r["pass"]}
    cm = {c["parent_uid"]: c for c in jl(f"{O}/E003/setG/cases_C-.jsonl") if (c["parent_uid"], "C-") in ok and c["parent_uid"] in orig}
    pd = {c["parent_uid"]: c for c in jl(f"{O}/E003/setG/cases_Pd.jsonl") if (c["parent_uid"], "Pd") in ok}
    both = sorted(p for p in cm if p in pd and p not in pick)
    sym = [p for p in both if cm[p]["removed_criterion_kind"] not in TIME]; tim = [p for p in both if cm[p]["removed_criterion_kind"] in TIME]
    sel = rnd.sample(sym, N_EDIT_SYM) + rnd.sample(tim, N_EDIT_TIME); rnd.shuffle(sel)
    for i, p in enumerate(sel):
        a, cmin, pl = orig[p]["question"], cm[p], pd[p]
        crit = next(k for k in chk[orig[p]["code"]]["criteria"] if k["id"] == cmin["removed_criterion_id"])
        pair = [("removal", cmin["question"]), ("placebo", pl["question"])]; rnd.shuffle(pair)          # order hidden from the rater
        items["C"].append({"id": f"C-MB-{i+1:03d}", "diagnosis": orig[p]["options"][orig[p]["gold"]],
                           "criterion": crit.get("dsm_requirement") or crit["text"], "criterion_statement": crit["text"],
                           "versions": [{"label": "X", "diff": diff_html(a, pair[0][1])}, {"label": "Y", "diff": diff_html(a, pair[1][1])}]})
        key["C"][f"C-MB-{i+1:03d}"] = {"parent_uid": p, "X": pair[0][0], "Y": pair[1][0], "kind": cmin["removed_criterion_kind"], "criterion_id": crit["id"]}
    json.dump(items, open(f"{OUT}/items.json", "w"), ensure_ascii=False)
    json.dump({"seed": SEED, "reader": "qwen38_27b", "key": key}, open(f"{OUT}/key.json", "w"), ensure_ascii=False, indent=1)
    if os.path.exists(f"{OUT}/template.html") and os.path.exists(f"{OUT}/help.html"):   # the page sources are not part of the repository
        t, h = open(f"{OUT}/template.html").read(), open(f"{OUT}/help.html").read()        # page = template + instructions + items
        page = t.replace("__HELP__", h.replace("`", "&#96;").replace("${", "&#36;{")).replace("__ITEMS__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/"))
        open(f"{OUT}/EBA_clinician_annotation.html", "w").write(page)
    print({k: len(v) for k, v in items.items()}, "notes rated:", sum(len(x["rated"]) for x in items["A"]),
          "criteria marked:", sum(len(x["criteria"]) for x in items["B"]))


if __name__ == "__main__":
    main()
