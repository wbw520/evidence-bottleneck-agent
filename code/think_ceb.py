"""Reasoning of the decision step of the Evidence-Bottleneck Agent (EBA; named ceb in file and option names): the decision prompt of
score_ceb.py (notes only, marks view) is run with the reader's native thinking ON and the reasoning is generated up to the model's
end-of-thinking marker (--budget tokens, default 2048; a reasoning that runs over is closed by a fixed sentence). The reasoning sees the
notes only, never the account. Output: a copy of the notes with the fields 'thinking' and 'thinking_cut'; score_ceb.py --think
--check-style marks then reads the options after it.
  python code/think_ceb.py --model M --cases cases.jsonl --notes notes.jsonl --out notes_think.jsonl [--check-style marks]
The same script generates the reasoning of the "Reasoning" baseline, in which the reader thinks over the ACCOUNT itself with the options and
no notes are used: --mcq-en-single (MentalBench; read out by score_mcq.py --mode think) and --mcq-zh-single (lettered cases; read out by
score_mcq_zh.py --mode think_single). The rows then carry uid + thinking only; --notes is still required but its rows are not used.
--mcq-zh and --open build the notes-only decision prompts of score_mcq_zh.py and score_open.py instead of the one of score_ceb.py.
"""
import argparse, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MULTI_GPU, SYSTEM, THINK_END, chat_prompt, generate_ckpt, read_jsonl, resolve_model, write_jsonl, write_manifest
from score_mcq import user_content


def restyle(check, style):
    if style != "marks": return check
    check = re.sub(r"(?m)^([A-Z]\. .*?):\s*\d+ of \d+ required criteria met.*$", r"\1:", check)
    return re.sub(r"\n*How to read the check:.*", "", check, flags=re.S).rstrip()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--cases", required=True); ap.add_argument("--notes", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--check-style", default="marks", choices=["tallies", "marks"]); ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keep-ckpt", action="store_true", help="keep <out>.ckpt.jsonl after the output is written: a later run over texts that share decision "
                    "prompts with this one (the same originals in the other rewriter set) starts from a copy and replays those reasonings instead of generating them again")
    ap.add_argument("--mcq-en-single", action="store_true", help="Reasoning baseline on MentalBench: native reasoning over the account with the 4 options, exactly the messages of score_mcq --mode think (--instruction / --criteria mirrored)")
    ap.add_argument("--instruction", default=""); ap.add_argument("--names-from", default="")
    ap.add_argument("--mcq-zh-single", action="store_true", help="Reasoning baseline on lettered cases (LingxiDiag): native reasoning over the ACCOUNT itself with the lettered options (score_mcq_zh single content); --cases = the lettered cases; the rows carry only uid + thinking")
    ap.add_argument("--criteria", default=""); ap.add_argument("--criteria-map", default="")
    ap.add_argument("--mcq-zh", action="store_true", help="LETTER decision prompt of score_mcq_zh.py --mode agentB (LingxiDiag 12/4/2-class); --cases must be the lettered (_mcq) cases of ONE task")
    ap.add_argument("--open", action="store_true", help="open-ended decision prompt of score_open.py --mode agentB; the reasoning is pre-filled by score_open --think")
    ap.add_argument("--lang", default="en", choices=["en", "zh"]); ap.add_argument("--check-key", default="check", help="--open: the check rendering the read-out will see (same as score_open --check-key)")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    cases = {c["uid"]: c for c in read_jsonl(a.cases)}; notes = [r for r in read_jsonl(a.notes) if r["uid"] in cases][: a.limit or None]
    kw = {"limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 0}} if a.model in MULTI_GPU or a.model.startswith(("gemma4", "qwen35")) else {}
    llm = LLM(resolve_model(a.model), dtype="bfloat16", max_model_len=12288, gpu_memory_utilization=0.90, seed=20260918, max_num_seqs=128, **kw); tok = llm.get_tokenizer()
    end = THINK_END[a.model]
    if a.mcq_en_single:
        import score_mcq as sm
        sm.BASE["instruction"] = a.instruction
        if a.criteria:
            import json as _j; sm.BASE["crit"] = _j.load(open(a.criteria))["disorders"]; sm.BASE["code_of"] = {c["options"][c["gold"]]: c["code"] for c in read_jsonl(a.names_from)}
        notes = [{"uid": u} for u in cases]
        prompts = [sm.build_prompt(tok, cases[r["uid"]], {"thinking": ""}, "think", a.model) for r in notes]
    elif a.mcq_zh_single:
        import score_mcq_zh as sz
        if a.lang == "en": sz.LANG.update(system=sz.EN["system"], ask=sz.EN["ask"], case=sz.EN["case"], options=sz.EN["options"])
        if a.criteria:
            import json as _j; d = _j.load(open(a.criteria)); sz.CRIT["file"] = d.get("disorders") or d.get("categories"); sz.CRIT["map"] = dict(x.split("=") for x in a.criteria_map.split(",")) if a.criteria_map else {}
            sz.CRIT["label"] = "各选项的诊断判据（请对照判据判断）：" if a.lang == "zh" else "Diagnostic criteria of each option (judge against these criteria):"
        notes = [{"uid": u} for u in cases]
        prompts = [chat_prompt(tok, a.model, [{"role": "system", "content": sz.LANG["system"]}, {"role": "user", "content": sz.user_content(cases[r["uid"]], None, "single")}], thinking=True) for r in notes]
    elif a.mcq_zh:
        import score_mcq_zh as sz; sz.NOTES["check_key"] = a.check_key
        if a.lang == "en": sz.LANG.update(system=sz.EN["system"], ask=sz.EN["ask"], case=sz.EN["case"], options=sz.EN["options"]); sz.NOTES.update(facts=sz.EN["facts"], check=sz.EN["check"])
        prompts = [chat_prompt(tok, a.model, [{"role": "system", "content": sz.LANG["system"]}, {"role": "user", "content": sz.user_content(cases[r["uid"]], r, "agentB")}], thinking=True) for r in notes]
    elif a.open:                                        # exactly the messages score_open.read() builds for --mode agentB --think (same language, same check rendering)
        import score_open as so
        if a.lang == "zh": so.SYSTEM_OPEN, so.ASK, so.CASE_LABEL = so.ZH["system"], so.ZH["ask"], so.ZH["case"]; so.NOTES.update(facts=so.ZH["facts"], check=so.ZH["check"])
        so.NOTES["check_key"] = a.check_key
        prompts = [chat_prompt(tok, a.model, [{"role": "system", "content": so.SYSTEM_OPEN}, {"role": "user", "content": so.user_content_open(cases[r["uid"]], r, "agentB")}], thinking=True) for r in notes]
    else:
        prompts = [chat_prompt(tok, a.model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_content(cases[r["uid"]], {"facts": r["facts"], "check": restyle(r["check"], a.check_style)}, "agentB")}], thinking=True) for r in notes]
    # ONE reasoning per unique decision prompt: texts whose notes are identical (e.g. the original and its irrelevant-sentence version) get
    # the identical reasoning. Batched vLLM generation is not bit-reproducible, so generating each copy separately makes identical notes reason
    # differently and turns generation noise into an apparent influence of the edit.
    uniq = list(dict.fromkeys(prompts))
    # checkpointed: a run over all accounts has tens of thousands of unique prompts; every finished chunk is saved to <out>.ckpt.jsonl and a
    # re-run replays it (common.generate_ckpt); removed once the output is written
    ck = a.out + ".ckpt.jsonl"
    texts, _ = generate_ckpt(llm, resolve_model(a.model), uniq, SamplingParams(temperature=0.0, max_tokens=a.budget, stop=[end], include_stop_str_in_output=True, skip_special_tokens=False), ck, chunk=2048)
    text_of = dict(zip(uniq, texts))
    rows = []
    for r, p_ in zip(notes, prompts):
        t = text_of[p_]; cut = not t.endswith(end); r = dict(r); r["thinking"] = t if not cut else t + "\n\nThat is enough thinking.\n" + end; r["thinking_cut"] = cut; rows.append(r)
    print(f"think_ceb: {len(uniq)} unique decision prompts for {len(prompts)} texts", flush=True)
    write_jsonl(a.out, rows)
    if os.path.exists(ck) and not a.keep_ckpt: os.remove(ck)
    write_manifest(os.path.dirname(a.out), "think_ceb:" + os.path.basename(a.out), vars(a), model=resolve_model(a.model))
    print(f"think_ceb model={a.model} n={len(rows)} cut_at_budget={sum(r['thinking_cut'] for r in rows) / len(rows):.3f}")


if __name__ == "__main__":
    main()
