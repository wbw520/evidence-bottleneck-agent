"""Letter read-out with any number of options, for LingxiDiag (Chinese prompts) and E-DAIC (--lang en): the candidates of the task (LingxiDiag:
12 / 4 / 2) are listed as lettered options in the prompt and the decision is the next-token log-probability over the letters - the same
read-out as the 4-option English one of score_mcq.py.
Cases: options = {letter: name} for ALL candidates of the task (lingxi_mcq_cases.py), gold = the primary label's letter, gold_letters = letters of
the gold set (a prediction in the set is correct, as in the benchmark's scorer). Modes: single (the single prompt: the dialogue and the options),
agentB (the notes of the evidence record only, with --aux: the read-out of EBA, named ceb in file and option names), agentS (dialogue and
notes), think / think_single (agentB / single with the reasoning stored in --aux pre-filled, e.g. by think_ceb.py --mcq-zh / --mcq-zh-single).
Output rows carry logp over the letters, dist, pred, correct.
  python code/score_mcq_zh.py --model M --cases a.jsonl,b.jsonl --out oa.jsonl,ob.jsonl [--mode agentB --aux notes.jsonl --check-key check_marks] [--desc] [--lang en]
"""
import argparse, hashlib, math, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ATTN_IMPL, MULTI_GPU, chat_prompt, read_jsonl, resolve_model, write_jsonl, write_manifest

SYSTEM_ZH = "你在协助完成一项精神科诊断推理测评。阅读病例，从选项中选出最合适的一个诊断。只回答选项字母。"
ASK_ZH = "只回答选项字母。"
NOTES = {"facts": "提取的临床事实：", "check": "判据核查：", "check_key": "check"}
LANG = {"case": "病例：", "options": "选项：", "system": SYSTEM_ZH, "ask": ASK_ZH}
EN = {"system": "You are assisting with a mental-health screening benchmark. Read the account and choose the single best option. Answer with the letter only.",
      "ask": "Answer with the letter only.", "case": "Account:", "options": "Options:", "facts": "Extracted clinical facts:", "check": "Criteria check:"}   # --lang en (E-DAIC)


CRIT = {"file": None, "map": {}, "label": None}     # --criteria: checklist json; the criteria of every option are shown before the options


def criteria_block(case):
    if not CRIT["file"]: return ""
    codes = case.get("option_codes") or {}; out = []
    for L, name in case["options"].items():
        key = CRIT["map"].get(codes.get(L, ""), codes.get(L, ""))
        if key in CRIT["file"]: out.append(f"{L}. {name}" + "\n" + "\n".join(f"  - {c['text']}" for c in CRIT["file"][key]["criteria"]))
    return (CRIT["label"] + "\n" + "\n".join(out) + "\n\n") if out else ""


def option_lines(case, desc):
    return "\n".join(f"{k}. {v}" + (f"：{case['option_desc'][k]}" if desc and case.get("option_desc", {}).get(k) else "") for k, v in case["options"].items())


def user_content(case, aux=None, mode="single", desc=False):
    opts = f"{LANG['options']}\n{option_lines(case, desc)}"
    if mode == "single": return f"{LANG['case']}\n{case['question']}\n\n{criteria_block(case)}{opts}\n\n{LANG['ask']}"
    notes = f"{NOTES['facts']}\n{aux['facts']}\n\n{NOTES['check']}\n{aux.get(NOTES['check_key'], aux['check'])}"
    head = f"{LANG['case']}\n{case['question']}\n\n" if mode == "agentS" else ""            # agentS: the dialogue AND the notes
    return f"{head}{notes}\n\n{opts}\n\n{LANG['ask']}"


def build_prompt(tok, model_key, case, aux, mode, desc):
    content = user_content(case, aux, {"think": "agentB", "think_single": "single"}.get(mode, mode), desc); msgs = [{"role": "system", "content": LANG["system"]}, {"role": "user", "content": content}]
    if mode in ("think", "think_single"): return chat_prompt(tok, model_key, msgs, thinking=True, prefill=aux["thinking"])
    return chat_prompt(tok, model_key, msgs)


def letter_ids(tok, letters):
    ids = {}
    for L in letters:
        cand = {enc[0] for s in (L, " " + L) for enc in [tok.encode(s, add_special_tokens=False)] if len(enc) == 1}
        if not cand: raise RuntimeError(f"no single-token encoding for option letter {L}")
        ids[L] = sorted(cand)
    return ids


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--cases", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="single", choices=["single", "agentB", "agentS", "think", "think_single"]); ap.add_argument("--aux", default=""); ap.add_argument("--check-key", default="check")
    ap.add_argument("--desc", action="store_true", help="append each option's one-line description (case field option_desc)"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true"); ap.add_argument("--lang", default="zh", choices=["zh", "en"])
    ap.add_argument("--criteria", default="", help="comparison baseline: checklist json whose criteria are listed under every option ('criteria-guided' prompt)")
    ap.add_argument("--criteria-map", default="", help="code=KEY pairs when the option codes differ from the checklist keys (E-DAIC: pos=PHQ_POS,neg=PHQ_NEG)")
    ap.add_argument("--instruction", default="", help="comparison baseline: an extra sentence appended to the system prompt, e.g. an instruction to ignore any diagnosis the person names")
    a = ap.parse_args(); NOTES["check_key"] = a.check_key
    if a.lang == "en": LANG.update(system=EN["system"], ask=EN["ask"], case=EN["case"], options=EN["options"]); NOTES.update(facts=EN["facts"], check=EN["check"])
    if a.instruction: LANG["system"] = LANG["system"] + " " + a.instruction
    if a.criteria:
        import json as _j; d = _j.load(open(a.criteria)); CRIT["file"] = d.get("disorders") or d.get("categories"); CRIT["map"] = dict(x.split("=") for x in a.criteria_map.split(",")) if a.criteria_map else {}
        CRIT["label"] = "各选项的诊断判据（请对照判据判断）：" if a.lang == "zh" else "Diagnostic criteria of each option (judge against these criteria):"
    case_files, out_files = a.cases.split(","), a.out.split(","); assert len(case_files) == len(out_files)
    aux = {r["uid"]: r for r in read_jsonl(a.aux)} if a.aux else {}
    name = resolve_model(a.model); tok = AutoTokenizer.from_pretrained(name, trust_remote_code=False)
    dtype = torch.bfloat16; attn = {"attn_implementation": ATTN_IMPL[a.model]} if a.model in ATTN_IMPL else {}
    if a.model in MULTI_GPU and torch.cuda.device_count() > 1: model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map="auto", **attn).eval()
    else: model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **attn).to("cuda").eval()
    dev_ = next(model.parameters()).device; lids = None
    for cf, of in zip(case_files, out_files):
        if a.skip_existing and os.path.exists(of): print(f"skip (exists): {of}", flush=True); continue
        cases = read_jsonl(cf)[: a.limit or None]
        if a.mode not in ("single",): cases = [c for c in cases if c["uid"] in aux]
        letters = list(cases[0]["options"]); lids = lids or letter_ids(tok, letters); t0, out = time.time(), []
        for c in cases:
            p = build_prompt(tok, a.model, c, aux.get(c["uid"]), a.mode, a.desc)
            enc = tok(p, return_tensors="pt", add_special_tokens=False).to(dev_)
            logp = torch.log_softmax(model(**enc).logits[0, -1].float(), dim=-1)
            raw = {L: torch.logsumexp(logp[lids[L]], 0).item() for L in letters}; z = math.log(sum(math.exp(v) for v in raw.values()))
            dist = {L: math.exp(raw[L] - z) for L in letters}; pred = max(letters, key=lambda L: dist[L]); gl = c.get("gold_letters") or [c["gold"]]
            out.append({"uid": c["uid"], "code": c["code"], "gold": c["gold"], "gold_letters": gl, "gold_set": c.get("gold_set"), "pred": pred, "pred_code": c["option_codes"][pred] if c.get("option_codes") else None, "baseline": {"instruction": bool(a.instruction), "criteria": bool(a.criteria)},
                        "correct": int(pred in gl), "p_gold": sum(dist[L] for L in gl), "dist": dist, "logp": raw, "letter_mass": math.exp(z), "mode": "mcq-zh-" + a.mode,
                        "readout_batch_size": 1, "prompt_sha1": hashlib.sha1(p.encode()).hexdigest()[:12]})
        write_jsonl(of, out)
        write_manifest(os.path.dirname(of), "score_mcq_zh:" + os.path.basename(of), vars(a), model=name, extra={"dtype": str(dtype), "attn": attn.get("attn_implementation", "default"),
                       "gpu": torch.cuda.get_device_name(0), "system": LANG["system"], "lang": a.lang, "example_prompt": build_prompt(tok, a.model, cases[0], aux.get(cases[0]["uid"]), a.mode, a.desc)})
        print(f"model={a.model} mode=mcq-zh-{a.mode} file={os.path.basename(of)} n={len(out)} accuracy={sum(r['correct'] for r in out)/len(out):.4f} mean_letter_mass={sum(r['letter_mass'] for r in out)/len(out):.4f} seconds={time.time()-t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
