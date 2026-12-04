"""OPEN-ENDED read-out; not used for the results in the paper (other scripts reach it only through options that the paper's runs leave off).
No options are shown. The reader is asked for the DSM-5 diagnosis; the read-out scores the NAME of every one of the 23 benchmark diagnoses as the
reader's answer and normalises over the 23, so the gold diagnosis has a log-odds exactly as in the 4-option read-out and the influence I is
computed in the same way.

  - the prefix (the chat prompt up to the start of the assistant turn) is run once with a KV cache; each name is then scored as a continuation of that cache and the
    cache is cropped back - no padding, no batch effects (the same unpadded semantics as score_mcq.py);
  - score of a name = domain-conditional PMI (Holtzman et al. 2021, surface-form competition): the sum of the token log-probabilities of
    "<name><end of turn>" given the case, MINUS the same sum given the prompt with an empty case (the model's prior over the 23 names, computed once
    per model). Without this correction short names win regardless of the case. The PMI scores are normalised over the 23 -> logp;
    pred = argmax. The raw sum and the per-token mean are stored and their accuracies reported;
  - --gen additionally lets the model answer freely (greedy, up to 40 tokens) and maps the text to a diagnosis by name matching (else 'other'), as a
    check that the scored names are what the model would say;
  - with --aux + --mode agentB the read-out sees the agent's notes instead of the account (the open-ended decision of EBA; named ceb in file names).
Usage: python code/score_open.py --model M --cases cases.jsonl --names-from cases_O.jsonl --out scores.jsonl [--gen] [--aux notes.jsonl --mode agentB]
"""
import argparse, copy, hashlib, math, os, random, re, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ATTN_IMPL, LETTERS, MULTI_GPU, SYSTEM, read_jsonl, resolve_model, write_jsonl, write_manifest
from agent_ceb import RULE, apply_counts, render_check, render_facts, symbolic_score


def log_odds(lp, k):
    o = [v for j, v in lp.items() if j != k]; m = max(o); return lp[k] - (m + math.log(sum(math.exp(x - m) for x in o)))


def remove_items(marks, gone):
    out = {}
    for L in marks:
        out[L] = {}
        for cid, (st, ev) in marks[L].items():
            left = [n for n in ev if n not in gone]; out[L][cid] = ("NOT STATED", []) if (st != "NOT STATED" and ev and not left) else (st, left)
    return out

SYSTEM_OPEN = ("You are assisting with a psychiatric diagnostic reasoning benchmark. Read the case and give the single best DSM-5 diagnosis. "
               "Answer with the name of the diagnosis only.")
ASK = "What is the single best DSM-5 diagnosis? Answer with the name of the diagnosis only."


CASE_LABEL = "Case:"
ZH = {"system": "你在协助完成一项精神科诊断推理测评。阅读病例，给出最合适的一个ICD-10诊断。只回答诊断名称。",           # --lang zh (LingxiDiag)
      "ask": "最合适的一个ICD-10诊断是什么？只回答诊断名称。", "case": "病例：", "facts": "提取的临床事实：", "check": "判据核查：",
      "options": "候选诊断（只能从中选一个）：", "ask_options": "最合适的一个诊断是什么？只回答候选中的诊断名称。"}
OPTIONS = {"label": "Candidate diagnoses (choose exactly one):", "ask": "Which candidate is the single best diagnosis? Answer with its name only.", "list": None}   # --options
NOTES = {"facts": "Extracted clinical facts:", "check": "Criteria check:", "check_key": "check"}   # --lang zh / --check-key change these


def user_content_open(case, aux=None, mode="single"):
    opts = f"{OPTIONS['label']}\n" + "\n".join(f"- {n}" for n in OPTIONS["list"]) + "\n\n" if OPTIONS["list"] else ""
    ask = OPTIONS["ask"] if OPTIONS["list"] else ASK
    if mode == "single": return f"{opts}{CASE_LABEL}\n{case['question']}\n\n{ask}"
    notes = f"{NOTES['facts']}\n{aux['facts']}\n\n{NOTES['check']}\n{aux.get(NOTES['check_key'], aux['check'])}"
    head = f"{CASE_LABEL}\n{case['question']}\n\n" if mode == "agentS" else ""
    return f"{opts}{head}{notes}\n\n{ask}"


def prefix_text(tok, content):
    msgs = [{"role": "system", "content": SYSTEM_OPEN}, {"role": "user", "content": content}]; kw = dict(tokenize=False, add_generation_prompt=True)
    try: return tok.apply_chat_template(msgs, enable_thinking=False, **kw)
    except TypeError: return tok.apply_chat_template(msgs, **kw)
    except Exception: return tok.apply_chat_template([{"role": "user", "content": SYSTEM_OPEN + "\n\n" + content}], **kw)


def end_tokens(tok):
    """The tokens that close an assistant turn in this template (found from a rendered dummy turn), so that a name is scored as a COMPLETE answer."""
    try:
        full = tok.apply_chat_template([{"role": "user", "content": "x"}, {"role": "assistant", "content": "ZZQQ"}], tokenize=False)
        tail = full[full.index("ZZQQ") + 4:]; ids = tok.encode(tail, add_special_tokens=False)
        return ids[:3] if ids else [tok.eos_token_id]
    except Exception:
        return [tok.eos_token_id]


norm = lambda s: re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", s.lower()).strip()     # CJK kept for --lang zh (no effect on English text)


ALIASES = [  # abbreviations and short forms a model may answer with; checked in order, the first match wins (more specific first)
    (r"\badhd\b.*\bcombined|combined.*\badhd\b", "D001"), (r"\badhd\b.*inattentive|inattentive.*\badhd\b", "D002"), (r"\badhd\b.*hyperactiv|hyperactiv.*\badhd\b", "D003"),
    (r"schizoaffective.*bipolar", "D006"), (r"schizoaffective.*depress", "D007"), (r"bipolar i{2}\b|bipolar 2\b", "D009"), (r"bipolar i\b.*psychotic|bipolar 1\b.*psychotic", "D010"),
    (r"bipolar i\b|bipolar 1\b", "D008"), (r"\bmdd\b.*psychotic|major depress.*psychotic", "D015"), (r"\bmdd\b|major depress", "D013"), (r"persistent depress|dysthymi", "D014"),
    (r"\bgad\b|generali[sz]ed anxiety", "D011"), (r"\bocd\b", "D016"), (r"\bbdd\b|body dysmorphi", "D017"), (r"\bptsd\b", "D018"), (r"acute stress", "D019"), (r"adjustment disorder", "D020"),
    (r"anorexia", "D021"), (r"bulimia", "D022"), (r"\bbed\b|binge[- ]eating", "D023"), (r"delusional disorder", "D004"), (r"schizophreni", "D005"), (r"specific phobia|phobi[ac]", "D012")]


ZH_ALIASES = [  # --lang zh: how a model answers in Chinese (specific before general); ICD codes are parsed first
    (r"混合性焦虑|焦虑抑郁", "F41.2"), (r"双相|躁郁", "F31"), (r"精神分裂", "F20"), (r"强迫", "F42"), (r"适应障碍|应激", "F43"), (r"躯体形式|躯体化", "F45"),
    (r"失眠|睡眠障碍", "F51"), (r"多动|儿童|青少年|童年", "F98"), (r"心境障碍|情感障碍|情绪障碍", "F39"), (r"抑郁", "F32"), (r"焦虑|惊恐|恐惧", "F41")]
LANG = ["en"]


def map_answer_zh(text, names):
    m = re.search(r"\b[FZ](\d\d)(?:\.(\d))?", text.upper())
    if m:
        c3 = "F" + m.group(1); full = c3 + ("." + m.group(2) if m.group(2) else "")
        if full in names: return full
        if c3 in names: return c3
    for pat, code in ZH_ALIASES:
        if re.search(pat, text) and code in names: return code
    return "other"


def map_answer(text, names):
    if LANG[0] == "zh": return map_answer_zh(text, names)
    """Free answer -> disorder code: the full name (most specific match), then the name without its parenthesis, then the alias table; else 'other'."""
    t = norm(text); hits = [c for c, n in names.items() if norm(n) in t]
    if hits: return max(hits, key=lambda c: len(norm(names[c])))                  # the most specific name that matches (a subtype over its family)
    base = {c: norm(re.sub(r"\(.*?\)", "", n)) for c, n in names.items()}; hits = [c for c, b in base.items() if b and b in t]
    if len(hits) == 1: return hits[0]
    if len(hits) > 1: return "family:" + "/".join(sorted(hits))                    # a family named without its presentation (e.g. plain ADHD) maps to the family
    for pat, code in ALIASES:
        if re.search(pat, t) and code in names: return code
    return "other"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--cases", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--names-from", required=True, help="cases file whose gold options give the 23 diagnosis names and codes")
    ap.add_argument("--aux", default=""); ap.add_argument("--mode", default="single", choices=["single", "agentB", "agentS"]); ap.add_argument("--gen", action="store_true")
    ap.add_argument("--think", action="store_true", help="pre-fill the decision's native reasoning stored by agent_ceb --think (row 'thinking') before scoring the names")
    ap.add_argument("--audit", action="store_true", help="counterfactual self-audit in open mode (needs --aux with marks): leave-one-criterion-out attribution over the notes, smoothing over uncited items, certificate")
    ap.add_argument("--k", type=int, default=4, help="smoothing draws for --audit")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--options-desc", action="store_true", help="with --options: append each candidate's one-line description from the names file ('desc' field), as the benchmark prompt does")
    ap.add_argument("--options", action="store_true", help="list the candidate names in the prompt (closed set, as the LingxiDiagBench prompts do); the read-out is unchanged (PMI over the names)")
    ap.add_argument("--null", default="empty", choices=["empty", "blank"], help="prior for the PMI: 'empty' = the prompt with an empty case; 'blank' (agentB/agentS) = the same "
                    "notes template with no facts and every criterion 未提及 / NOT STATED, so that the candidate names listed in the check are in the prior too (otherwise the read-out copies "
                    "the last-listed name)")
    ap.add_argument("--check-key", default="check", help="which rendering of the check the agentB/agentS read-out sees (lingxi_ceb rows: 'check' = tallies + rule, 'check_marks' = marks only)")
    ap.add_argument("--lang", default="en", choices=["en", "zh"], help="zh: Chinese system prompt / question / case label (LingxiDiag); en: the English prompt (MentalBench)")
    a = ap.parse_args()
    if a.lang == "zh":
        global SYSTEM_OPEN, ASK, CASE_LABEL
        SYSTEM_OPEN, ASK, CASE_LABEL = ZH["system"], ZH["ask"], ZH["case"]; LANG[0] = "zh"; NOTES.update(facts=ZH["facts"], check=ZH["check"]); OPTIONS.update(label=ZH["options"], ask=ZH["ask_options"])
    NOTES["check_key"] = a.check_key
    case_files, out_files = a.cases.split(","), a.out.split(",")                     # several files with ONE model load (same configuration for every version of a model)
    assert len(case_files) == len(out_files), "--cases and --out must list the same number of files"
    if a.skip_existing:
        keep = [(c, o) for c, o in zip(case_files, out_files) if not os.path.exists(o)]; [print(f"skip {o}") for c, o in zip(case_files, out_files) if os.path.exists(o)]
        case_files, out_files = [c for c, _ in keep], [o for _, o in keep]
        if not case_files: return
    names, desc = {}, {}
    for c in read_jsonl(a.names_from): names.setdefault(c["code"], c["options"][c["gold"]]); desc[c["code"]] = c.get("desc", "")
    codes = sorted(names)
    if a.options: OPTIONS["list"] = [names[c] + (f"：{desc[c]}" if a.options_desc and desc[c] else "") for c in codes]
    aux = {r["uid"]: r for r in read_jsonl(a.aux)} if a.aux else {}
    name = resolve_model(a.model); tok = AutoTokenizer.from_pretrained(name, trust_remote_code=False)
    dtype = torch.bfloat16; attn = {"attn_implementation": ATTN_IMPL[a.model]} if a.model in ATTN_IMPL else {}
    if a.model in MULTI_GPU and torch.cuda.device_count() > 1: model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map="auto", **attn).eval()
    else: model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **attn).to("cuda").eval()
    dev = next(model.parameters()).device; END = end_tokens(tok)
    name_ids = {c: tok.encode(names[c], add_special_tokens=False) + END for c in codes}
    NULL = {"question": ""}                                                          # the prior of every name: the same prompt with an empty case (scored once per model)

    def read(case, content_aux, mode, thinking=None):
        """One prefix pass + 23 name continuations -> normalised log-probs over the 23 codes (and the prefix ids for generation)."""
        content = user_content_open(case, content_aux, mode); text = prefix_text(tok, content)
        if a.think and thinking:
            from common import chat_prompt
            text = chat_prompt(tok, a.model, [{"role": "system", "content": SYSTEM_OPEN}, {"role": "user", "content": content}], thinking=True, prefill=thinking)
        pre = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        res = model(input_ids=pre, use_cache=True); cache = res.past_key_values; last = torch.log_softmax(res.logits[0, -1].float(), -1)
        lp, nt = {}, {}
        for code in codes:
            ids = name_ids[code]; x = torch.tensor([ids], device=dev)
            o = model(input_ids=x, past_key_values=copy.deepcopy(cache), use_cache=True); logits = torch.log_softmax(o.logits[0].float(), -1)
            lp[code] = last[ids[0]].item() + sum(logits[i, ids[i + 1]].item() for i in range(len(ids) - 1)); nt[code] = len(ids)
        return lp, nt, pre

    def norm23(sc):
        z = max(sc.values()); logz = z + math.log(sum(math.exp(v - z) for v in sc.values())); return {k: v - logz for k, v in sc.items()}

    if a.null == "blank" and a.mode != "single":
        first = next(iter(aux.values())); blank = re.sub(r"(满足|否定|MET|CONTRADICTED)\s*(\[[^\]]*\])?", lambda m: "未提及" if not m.group(1).isascii() else "NOT STATED", first.get(NOTES["check_key"], first["check"]))
        blank = re.sub(r"(?m)^(\s*[A-Z]\. .*?|[A-Z]\d[\d.]* .*?)[:：]\s*\d+ .*$", r"\1：", blank)                       # tally headers -> bare headers
        NULL_AUX = {"facts": "（无）" if LANG[0] == "zh" else "(none)", NOTES["check_key"]: blank, "check": blank}
        null_lp, _, _ = read(NULL, NULL_AUX, a.mode)                                 # prior of every name under the same template with no evidence
    else:
        null_lp, _, _ = read(NULL, None, "single")                                   # prior scores of the 23 names
    print(f"[prior] most probable names under the empty case: {[names[k][:28] for k in sorted(codes, key=lambda k: -null_lp[k])[:3]]}", flush=True)

    def score(case, content_aux, mode, thinking=None):
        lp, nt, pre = read(case, content_aux, mode, thinking); pmi = {k: lp[k] - null_lp[k] for k in codes}
        return norm23(pmi), lp, nt, pre

    for cases_path, out_path in zip(case_files, out_files):
        cases = read_jsonl(cases_path)[: a.limit or None]
        if a.aux: cases = [c for c in cases if c["uid"] in aux]
        t0, out = time.time(), []
        for c in cases:
            x = aux.get(c["uid"]); logp, lp, nt, pre = score(c, x, a.mode, x.get("thinking") if x else None)
            pred = max(codes, key=lambda k: logp[k]); nrm = {k: lp[k] / nt[k] for k in codes}; pred_n = max(codes, key=lambda k: nrm[k]); pred_r = max(codes, key=lambda k: lp[k])
            gs = c.get("gold_set") or [c["code"]]
            row = {"uid": c["uid"], "code": c["code"], "gold": c["code"], "gold_set": gs, "pred": pred, "correct": int(pred in gs), "logp": logp, "score": "pmi", "logp_raw_sum": lp, "n_tokens": nt,
                   "pred_raw": pred_r, "correct_raw": int(pred_r in gs), "pred_norm": pred_n, "correct_norm": int(pred_n in gs), "mode": "open-" + a.mode + ("-think" if a.think else ""), "readout_batch_size": 1, "prefix_tokens": int(pre.shape[1]),
                   "symbolic_score": ({k: x["symbolic"][k]["score"] for k in x["symbolic"]} if x and x.get("symbolic") else None)}
            if a.gen:
                g = model.generate(input_ids=pre, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
                text = tok.decode(g[0, pre.shape[1]:], skip_special_tokens=True).strip(); row["generated_text"] = text; row["mapped_code"] = map_answer(text, names)
            if a.audit and x and x.get("marks") and x["diagnostics"].get("items") is not None:
                items, marks, crit = x["diagnostics"]["items"], x["marks"], x["criteria"]; keys = list(marks)
                if a.think and x.get("thinking"): logp, *_ = score(c, x, a.mode, None); pred = max(codes, key=lambda k: logp[k]); row["pred_plain"] = pred; row["logp_plain"] = logp   # the audit never thinks
                base = log_odds(logp, pred); attr = {}
                for cr in (crit.get(pred) or []):              # a chosen diagnosis outside the shortlist has no verified criteria: no attribution, certificate undefined
                    st, ev = marks[pred][cr["id"]]
                    if st != "MET": continue
                    m2 = remove_items(marks, ev); m2[pred][cr["id"]] = ("NOT STATED", [])
                    if x.get("counts"): apply_counts(m2, x["counts"], drop=set(ev)); m2[pred][cr["id"]] = ("NOT STATED", [])
                    sym2 = {L: symbolic_score(m2[L], crit[L]) for L in keys}
                    lp2, *_ = score(c, {"facts": render_facts(items, drop=set(ev), quotes=x.get("quotes_in_notes", True)), "check": render_check(c, m2, sym2, crit, x.get("counts"), drop=set(ev), keys=keys, names=x.get("candidate_names")) + "\n\n" + RULE}, a.mode)
                    attr[cr["id"]] = {"kind": cr["kind"], "items": ev, "drop_in_log_odds": base - log_odds(lp2, pred), "answer_changes": max(codes, key=lambda k: lp2[k]) != pred, "logp_after": lp2, "score_after": {L: sym2[L]["score"] for L in keys}}
                cited = {n for L in keys for (_, e_) in marks[L].values() for n in e_}; cited |= {s_ for it in items if it["n"] in cited for s_ in it.get("sources", [])}
                free = [it["n"] for it in items if it["n"] not in cited and not it.get("sources")]; rng = random.Random(int(hashlib.sha1(x["facts"].encode()).hexdigest()[:8], 16)); sm = []
                for _ in range(a.k if free else 0):
                    lp2, *_ = score(c, {"facts": render_facts(items, drop={n for n in free if rng.random() < 0.5}, quotes=x.get("quotes_in_notes", True)), "check": x["check"]}, a.mode); sm.append(lp2)
                smooth = {k: sum(r[k] for r in sm) / len(sm) for k in codes} if sm else dict(logp)
                row["audit"] = {"criterion_attribution": attr, "evidence_dependence": max([v["drop_in_log_odds"] for v in attr.values()] or [0.0]), "n_uncited_items": len(free), "smoothed_logp": smooth,
                                "smoothed_pred": max(codes, key=lambda k: smooth[k]), "stability": (sum(max(codes, key=lambda k: r[k]) == pred for r in sm) / len(sm)) if sm else 1.0,
                                "chosen_in_shortlist": pred in keys, "n_forward_passes": 1 + len(attr) + len(sm)}
            out.append(row)
        write_jsonl(out_path, out)
        write_manifest(os.path.dirname(out_path), "score_open:" + os.path.basename(out_path), vars(a), model=name, extra={"dtype": str(dtype), "attn": attn.get("attn_implementation", "default"),
                       "gpu": torch.cuda.get_device_name(0), "system": SYSTEM_OPEN, "ask": ASK, "options_listed": OPTIONS["list"], "end_tokens": END, "names": names, "cases": cases_path, "score": "domain-conditional PMI", "null": a.null, "null_logp_raw": null_lp})
        n = len(out); print(f"model={a.model} mode=open-{a.mode} file={os.path.basename(out_path)} n={n} accuracy_pmi={sum(r['correct'] for r in out)/n:.4f} accuracy_raw={sum(r['correct_raw'] for r in out)/n:.4f} accuracy_norm={sum(r['correct_norm'] for r in out)/n:.4f}"
              + (f" generated_mapped_agrees_with_raw={sum(r['mapped_code'] == r['pred'] for r in out)/n:.3f} generated_other={sum(r['mapped_code'] == 'other' for r in out)/n:.3f}" if a.gen else "")
              + (f" audited={sum('audit' in r for r in out)} chosen_in_shortlist={sum(r['audit']['chosen_in_shortlist'] for r in out if 'audit' in r)/max(1, sum('audit' in r for r in out)):.3f}" if a.audit else "")
              + f" seconds={time.time()-t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
