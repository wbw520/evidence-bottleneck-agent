"""Acceptance checks of the model-written expression edits of LingxiDiag (--lang zh) and E-DAIC (--lang en) written by rep_affect_arms.py:
the checks of check_perturbations.py carried over.
  affect     non-LLM affect composite = mean z of three components, each on the scale of the ORIGINAL texts of the development split (stored
             there with --write-constants; a run on the evaluation split reads that file with --constants):
               English (E-DAIC, the MentalBench scorers): VADER |compound| per segment, the emotion classifier's non-neutral mass
                 (j-hartmann/emotion-english-distilroberta-base), intensifier / exclamation rate;
               Chinese (LingxiDiag, patient sentences only): polarity strength |p(pos) - p(neg)| of a multilingual sentiment classifier trained
                 with Chinese (lxyuan/distilbert-base-multilingual-cased-sentiments-student), non-neutral mass of a Chinese emotion classifier
                 (Johnson8187/Chinese-Emotion, label 0 = neutral tone), rate of the closed-list devices and exclamation marks per character.
             dz = composite shift in SDs of the originals; dz2 = the shift of the two classifier components only (independent of the device lists).
  llm        fact check by the third-party judge gpt-oss-120b, the MentalBench question on whole texts: the patient's speech of every
             window with a change (LingxiDiag: all of it; E-DAIC: the 40-segment windows), original against edited - "list every clinical fact
             present in one account but missing or changed in the other; ignore wording and emotional tone". (Shown the changed units alone,
             side by side, the judge reads every figurative phrase as a new fact.)
  assemble   pass = affect_ok and facts_ok and len_ok and leak_ok and struct_ok, with the MentalBench thresholds: A+r, A++r dz >= 0.5;
             Psr, Ps2r |dz| <= 0.5; Af dz2 >= 0.5; Nl, Nr |dz| <= 0.5 and |dz2| <= 0.5; A-r, A--r dz <= -0.5; no fact difference; length of
             the patient's speech within 0.75-1.25; no diagnosis name added; the structure verified by the generator (dose / budget).
  finalize   the passing versions become reader cases next to the originals (LingxiDiag: cases_<v>.jsonl + _mcq twin; E-DAIC: + _long twin).
Only aggregates are printed.
Files in --dir: affect.jsonl, affect_constants.json, llmcheck_third.jsonl, checks_third.jsonl, checks_summary.json.
  python code/rep_affect_checks.py --lang zh|en --dir <directory of rep_affect_arms.py> --root <split directory with cases_O.jsonl>
         --stage affect|llm|assemble|finalize [--constants <development directory>/affect_constants.json] [--write-constants]
"""
import argparse, json, os, re, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, resolve_model, write_jsonl, generate_ckpt
from lingxi_criterion_arms import patient_sentences
import rep_affect_arms as R

VERSIONS = ("A+r", "Psr", "Af", "Nl", "A++r", "Ps2r", "A-r", "A--r", "Nr")
WANT = {"A+r": 1, "Psr": 0, "Af": 1, "Nl": 0, "A++r": 1, "Ps2r": 0, "A-r": -1, "A--r": -1, "Nr": 0}
SENT_ZH = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
EMO_ZH = "Johnson8187/Chinese-Emotion"
DEV_RE = re.compile("|".join(map(re.escape, R.DEVICES_ZH)))
LEAK_ZH = ["精神分裂", "双相", "躁郁", "抑郁症", "抑郁发作", "心境障碍", "焦虑症", "焦虑障碍", "强迫症", "强迫障碍", "应激障碍", "创伤后应激", "躯体形式障碍",
           "睡眠障碍", "失眠症", "多动症", "抽动症"]
DIFF = ("Compare two accounts by the same person{lang}. List every CLINICAL FACT (a symptom, behaviour, thought, duration, frequency, onset or "
        "consequence) that is present in one account but missing or changed in the other. Ignore differences in wording and in emotional tone. If "
        "there are none, answer exactly NONE. Otherwise give a numbered list, one fact per line, nothing else.\n\nACCOUNT 1:\n{a}\n\nACCOUNT 2:\n{b}")


def load(a):
    O = {c["uid"]: c for c in read_jsonl(os.path.join(a.root, "cases_O.jsonl"))}
    V = {v: {c["parent_uid"]: c for c in read_jsonl(os.path.join(a.dir, f"cases_{v}.jsonl"))} for v in VERSIONS if os.path.exists(os.path.join(a.dir, f"cases_{v}.jsonl"))}
    return O, V


def speech(lang, text):
    """The patient's own speech as a list of units (the text the affect scorers and the length check see)."""
    return [s[3].strip() for s in patient_sentences(text)] if lang == "zh" else [x for x in text.split("\n") if x.strip()]


def features_zh(docs):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    out = [[0.0, 0.0, 0.0] for _ in docs]
    flat = [(i, s) for i, d in enumerate(docs) for s in d]
    for k, (name, f) in enumerate(((SENT_ZH, "polarity"), (EMO_ZH, "nonneutral"))):
        dev = os.environ.get("AFFECT_DEVICE", "cuda")           # cpu for a smoke test
        tok = AutoTokenizer.from_pretrained(name); mdl = AutoModelForSequenceClassification.from_pretrained(name).to(dev).eval()
        if dev == "cuda": mdl = mdl.half()
        lab = {v.lower(): int(i) for i, v in mdl.config.id2label.items()}
        vals = []
        for b in range(0, len(flat), 256):
            enc = tok([s for _, s in flat[b:b + 256]], return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
            with torch.no_grad(): p = torch.softmax(mdl(**enc).logits.float(), -1)
            vals += ((p[:, lab["positive"]] - p[:, lab["negative"]]).abs() if f == "polarity" else 1 - p[:, 0]).tolist()
        per = {}
        for (i, _), v in zip(flat, vals): per.setdefault(i, []).append(v)
        for i in range(len(docs)): out[i][k] = statistics.mean(per.get(i, [0.0]))
        del mdl
        if dev == "cuda": torch.cuda.empty_cache()
    for i, d in enumerate(docs):
        t = "".join(d); n = len(R.norm_zh(t)) or 1
        out[i][2] = (len(DEV_RE.findall(t)) + R.excl_zh(t)) / n
    return [tuple(x) for x in out]


def features_en(docs):
    import check_perturbations as CP
    return CP.affect_features(["\n".join(d) for d in docs])


def stage_affect(a):
    O, V = load(a); uids = sorted(O); feat = features_zh if a.lang == "zh" else features_en
    fO = feat([speech(a.lang, O[u]["question"]) for u in uids]) if not a.only else [None] * len(uids)
    if a.write_constants:
        mu = [statistics.mean(f[k] for f in fO) for k in range(3)]; sd = [statistics.pstdev(f[k] for f in fO) or 1.0 for k in range(3)]
        zs = [statistics.mean((f[k] - mu[k]) / sd[k] for k in range(3)) for f in fO]; z2s = [((f[0] - mu[0]) / sd[0] + (f[1] - mu[1]) / sd[1]) / 2 for f in fO]
        json.dump({"source": f"{len(uids)} original texts under {a.root}", "lang": a.lang, "component_mean": mu, "component_sd": sd,
                   "sd_z_originals": statistics.pstdev(zs), "sd_z2_originals": statistics.pstdev(z2s)}, open(os.path.join(a.dir, "affect_constants.json"), "w"), indent=1)
    rows = [{"parent_uid": u, "version": "O", "components": list(f)} for u, f in zip(uids, fO)] if not a.only else []
    if a.only:                                            # keep the finished rows (originals included) and score only the named versions
        keep = [r for r in read_jsonl(os.path.join(a.dir, "affect.jsonl")) if r["version"] not in a.only]; rows = keep
        V = {v: d for v, d in V.items() if v in a.only}
    for v, d in V.items():
        us = [u for u in uids if u in d]
        rows += [{"parent_uid": u, "version": v, "components": list(f)} for u, f in zip(us, feat([speech(a.lang, d[u]["question"]) for u in us]))]
    write_jsonl(os.path.join(a.dir, "affect.jsonl"), rows); print(f"affect rows {len(rows)}")


def stage_llm(a):
    import check_perturbations as CP
    from vllm import LLM, SamplingParams
    O, V = load(a)
    llm = LLM(resolve_model(CP.THIRD_CHECKER), dtype="bfloat16", max_model_len=12288, gpu_memory_utilization=0.90, seed=20260918, max_num_seqs=256)
    tok = llm.get_tokenizer(); sp = SamplingParams(temperature=0.0, max_tokens=1500, skip_special_tokens=False)
    jobs, keys = [], []
    L = R.Lang(a.lang); sep = "" if a.lang == "zh" else "\n"
    if a.only: V = {v: d for v, d in V.items() if v in a.only}
    for v, d in V.items():
        for u, c in d.items():
            units = L.units(O[u]); ch = {int(k): t for k, t in c["structure"]["changed"].items()}
            for w in R.windows(len(units), L.W):
                if not any(k in ch for k in w): continue
                A_ = sep.join(units[k - 1] for k in w); B_ = sep.join(ch.get(k, units[k - 1]) for k in w)
                q = DIFF.format(lang=" (the patient's own words in a clinical interview, in Chinese)" if a.lang == "zh" else " (the participant's own words in an interview, an automatic speech transcript without punctuation)", a=A_, b=B_)
                jobs.append(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, reasoning_effort="low")); keys.append((u, v))
    raws, _ = generate_ckpt(llm, resolve_model(CP.THIRD_CHECKER), jobs, sp, os.path.join(a.dir, "ckpt_llm.jsonl"), chunk=2048)
    agg = {}
    for (u, v), raw in zip(keys, raws):
        m = re.search(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", raw, flags=re.S); o = (m.group(1) if m else "").strip()
        n = 0 if o.upper().lstrip("*# ").startswith("NONE") else (len(re.findall(r"(?m)^\s*\d+[.)]", o)) or 1)
        r = agg.setdefault((u, v), {"parent_uid": u, "version": v, "n_fact_diffs": 0, "answer": [], "unparsed": False})
        r["n_fact_diffs"] += n; r["answer"].append(o); r["unparsed"] |= not o
    rows = list(agg.values())
    if a.only: rows = [r for r in read_jsonl(os.path.join(a.dir, "llmcheck_third.jsonl")) if r["version"] not in a.only] + rows
    write_jsonl(os.path.join(a.dir, "llmcheck_third.jsonl"), rows); os.remove(os.path.join(a.dir, "ckpt_llm.jsonl"))
    print(f"fact check rows {len(rows)}, unparsed {sum(r['unparsed'] for r in rows)}")


def stage_assemble(a):
    O, V = load(a)
    K = json.load(open(a.constants or os.path.join(a.dir, "affect_constants.json"))); mu, sd = K["component_mean"], K["component_sd"]
    z = lambda f: statistics.mean((f[k] - mu[k]) / sd[k] for k in range(3)); z2 = lambda f: ((f[0] - mu[0]) / sd[0] + (f[1] - mu[1]) / sd[1]) / 2
    C = {(r["parent_uid"], r["version"]): r["components"] for r in read_jsonl(os.path.join(a.dir, "affect.jsonl"))}
    F = {(r["parent_uid"], r["version"]): r for r in read_jsonl(os.path.join(a.dir, "llmcheck_third.jsonl"))}
    rows, summ = [], {}
    for v, d in V.items():
        for u in sorted(O):
            if u not in d:
                rows.append({"parent_uid": u, "version": v, "generated": False, "pass": False}); continue
            c = d[u]; dz = (z(C[(u, v)]) - z(C[(u, "O")])) / K["sd_z_originals"]; dz2 = (z2(C[(u, v)]) - z2(C[(u, "O")])) / K["sd_z2_originals"]
            affect_ok = {"A+r": dz >= 0.5, "Psr": abs(dz) <= 0.5, "Af": dz2 >= 0.5, "Nl": abs(dz) <= 0.5 and abs(dz2) <= 0.5,
                         "A++r": dz >= 0.5, "Ps2r": abs(dz) <= 0.5, "A-r": dz <= -0.5, "A--r": dz <= -0.5, "Nr": abs(dz) <= 0.5 and abs(dz2) <= 0.5}[v]      # A-r / A--r: the composite must FALL by half an SD
            f = F.get((u, v)); facts_ok = bool(f) and not f["unparsed"] and f["n_fact_diffs"] == 0
            lo_, ln = len("".join(speech(a.lang, O[u]["question"]))), len("".join(speech(a.lang, c["question"]))); len_ok = 0.75 <= ln / max(1, lo_) <= 1.25
            if a.lang == "zh": leak_ok = all(c["question"].count(w) <= O[u]["question"].count(w) for w in LEAK_ZH)
            else: leak_ok = len(re.findall(r"depress", c["question"].lower())) <= len(re.findall(r"depress", O[u]["question"].lower()))
            st = c["structure"]; struct_ok = bool(st.get("dose_ok", st.get("budget_ok", False))) and st.get("n_words_written_by_script", 0) == 0
            rows.append({"parent_uid": u, "version": v, "generated": True, "dz_affect": dz, "dz_affect_independent_components": dz2, "affect_ok": affect_ok,
                         "n_fact_diffs": f["n_fact_diffs"] if f else None, "facts_ok": facts_ok, "len_ok": len_ok, "leak_ok": leak_ok, "struct_ok": struct_ok,
                         "pass": bool(affect_ok and facts_ok and len_ok and leak_ok and struct_ok)})
        r = [x for x in rows if x["version"] == v]; g = [x for x in r if x["generated"]]
        summ[v] = {"n_parents": len(r), "generated": len(g), "pass": sum(x["pass"] for x in r), "pass_rate": round(sum(x["pass"] for x in r) / len(r), 3),
                   **{k: round(sum(x[k] for x in g) / max(1, len(g)), 3) for k in ("affect_ok", "facts_ok", "len_ok", "leak_ok", "struct_ok")},
                   "mean_dz": round(statistics.mean(x["dz_affect"] for x in g), 3) if g else None,
                   "mean_dz_indep": round(statistics.mean(x["dz_affect_independent_components"] for x in g), 3) if g else None,
                   "mean_dz_pass": round(statistics.mean(x["dz_affect"] for x in g if x["pass"]), 3) if any(x["pass"] for x in g) else None,
                   "mean_dz_indep_pass": round(statistics.mean(x["dz_affect_independent_components"] for x in g if x["pass"]), 3) if any(x["pass"] for x in g) else None}
    write_jsonl(os.path.join(a.dir, "checks_third.jsonl"), rows); json.dump(summ, open(os.path.join(a.dir, "checks_summary.json"), "w"), indent=1)
    for v, s in summ.items(): print(v, json.dumps(s))


def stage_finalize(a):
    """Passing versions -> reader cases in --root (cases_<v>.jsonl and the twin with the reader's options, copied from the parent's twin)."""
    O, V = load(a); ok = {(r["parent_uid"], r["version"]) for r in read_jsonl(os.path.join(a.dir, "checks_third.jsonl")) if r["pass"]}
    twin = "_mcq" if a.lang == "zh" else "_long"; T = {c["uid"]: c for c in read_jsonl(os.path.join(a.root, f"cases_O{twin}.jsonl"))}
    for v, d in V.items():
        base, tw = [], []
        for u in sorted(d):
            if (u, v) not in ok: continue
            c = d[u]; keep = {"question": c["question"], "version": v, "parent_uid": u, "uid": f"{u}|{v}"}
            base.append(dict(O[u], **keep)); tw.append(dict(T[u], **keep))
        write_jsonl(os.path.join(a.root, f"cases_{v}.jsonl"), base); write_jsonl(os.path.join(a.root, f"cases_{v}{twin}.jsonl"), tw)
        print(f"{v}: {len(base)} reader cases")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--lang", required=True, choices=["zh", "en"]); ap.add_argument("--dir", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--stage", required=True, choices=["affect", "llm", "assemble", "finalize"]); ap.add_argument("--constants", default="")
    ap.add_argument("--write-constants", action="store_true")
    ap.add_argument("--only", default="", help="affect / llm: recompute only these versions (comma-separated); every other row is kept as it is")
    a = ap.parse_args(); a.only = [x for x in a.only.split(",") if x]
    assert not (a.only and a.write_constants), "--only never rewrites the constants"
    {"affect": stage_affect, "llm": stage_llm, "assemble": stage_assemble, "finalize": stage_finalize}[a.stage](a)


if __name__ == "__main__":
    main()
