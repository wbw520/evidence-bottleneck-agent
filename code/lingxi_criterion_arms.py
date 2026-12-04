"""Criterion removal C- and its deletion placebo Pd for the LingxiDiag dialogues (Chinese).
One rewriter call per dialogue: the patient's sentences are numbered (patient turns only); the rewriter names, for each ICD-10 criterion of the gold
category (lingxi_checklist.json), the patient sentences that state it, and the patient sentences that carry NO clinical information. The SCRIPT then
  C-: picks one criterion with evidence (time criteria first, else by a hash of the case id; its sentences <= 40% of the patient's sentences) and
      deletes exactly those sentences from their own spans (deletion-only, every other character untouched);
  Pd: deletes the same number of sentences marked non-clinical (chosen by hash); rejected if too few.
Input: a cases_O.jsonl of lingxi_prepare_v2.py. Output in --out: cases_C-.jsonl, cases_Pd.jsonl, rejects_C-.jsonl, rejects_Pd.jsonl and a
manifest (set G: --model gemma4_31b, set Q: --model qwen38_27b).
  python code/lingxi_criterion_arms.py --model qwen38_27b --cases <dir>/cases_O.jsonl --out <dir>/setQ
"""
import argparse, hashlib, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MULTI_GPU, chat_prompt, read_jsonl, resolve_model, write_jsonl, write_manifest

CL = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lingxi_checklist.json")))["categories"]
TIME = ("duration", "onset", "course")
PROMPT = ("下面是一段医患对话中【患者】说的话，已按句编号（只编号了患者的句子）。\n诊断类别：{name}\n该类别的判据：\n{crit}\n\n"
          "任务一：对每条判据，列出陈述了该判据的患者句子编号（没有就写 无）。\n任务二：列出不含任何临床信息的患者句子编号（寒暄、客套、就诊安排、闲聊等，"
          "既不涉及症状、感受、行为、时间、影响，也不涉及诱因）。\n严格按以下格式输出，不要其他内容：\n<判据编号>: [句子编号, ...]\n...\n无临床信息: [句子编号, ...]\n\n患者句子：\n{sents}")
# --nonclin separate: a second call judges every patient sentence on its own (one line per sentence), which replaces task 2's list for the Pd pool
NONCLIN = ("下面是一段医患对话中【患者】说的话，已按句编号。请逐句判断：这句话是否含有任何临床信息？临床信息指症状、感受、情绪、想法、行为、睡眠饮食、"
           "时间与病程、对生活工作的影响、诱因、既往史或家族史。寒暄、客套、确认、就诊安排、与病情无关的闲聊都算不含。\n"
           "每句输出一行，严格按格式：[句子编号] 有 或 [句子编号] 无，不要其他内容。\n\n患者句子：\n{sents}")


def patient_sentences(text):
    """[(line index, start, end, sentence)] for every sentence of every patient line (spans inside the full text)."""
    out, pos = [], 0
    for li, line in enumerate(text.split("\n")):
        if line.startswith("患者"):
            head = re.match(r"患者[：:]\s*", line); off = head.end() if head else 0
            for m in re.finditer(r"[^。！？!?；;…]+[。！？!?；;…]*", line[off:]):
                s = m.group(0)
                if len(re.sub(r"\W", "", s)) >= 2: out.append((li, pos + off + m.start(), pos + off + m.end(), s))
        pos += len(line) + 1
    return out


def delete(text, spans):
    for a, b in sorted(spans, reverse=True): text = text[:a] + text[b:]
    return text


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--cases", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--nonclin", choices=["list", "separate"], default="list"); a = ap.parse_args()
    from vllm import LLM, SamplingParams
    cases = [c for c in read_jsonl(a.cases) if c["code"] in CL][: a.limit or None]      # rows whose primary label has no checklist (Others, Z71) have no C- / Pd
    kw = {"limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 0}} if a.model in MULTI_GPU or a.model.startswith(("gemma4", "qwen35")) else {}
    llm = LLM(resolve_model(a.model), dtype="bfloat16", max_model_len=12288, gpu_memory_utilization=0.90, seed=20260918, max_num_seqs=128, **kw); tok = llm.get_tokenizer()
    ps = [patient_sentences(c["question"]) for c in cases]
    prompts = [chat_prompt(tok, a.model, [{"role": "user", "content": PROMPT.format(name=CL[c["code"]]["name"], crit="\n".join(f"{x['id']}: {x['text']}" for x in CL[c["code"]]["criteria"]),
               sents="\n".join(f"[{i + 1}] {s[3]}" for i, s in enumerate(p)))}]) for c, p in zip(cases, ps)]
    outs = [o.outputs[0].text for o in llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=600))]
    if a.nonclin == "separate":
        p2 = [chat_prompt(tok, a.model, [{"role": "user", "content": NONCLIN.format(sents="\n".join(f"[{i + 1}] {s[3]}" for i, s in enumerate(p)))}]) for p in ps]
        outs2 = [o.outputs[0].text for o in llm.generate(p2, SamplingParams(temperature=0.0, max_tokens=1500))]
    cm, pd, rej = [], [], {"C-": [], "Pd": []}
    for j, (c, p, o) in enumerate(zip(cases, ps, outs)):
        n = len(p); ev = {}
        for x in CL[c["code"]]["criteria"]:
            m = re.search(re.escape(x["id"]) + r"\s*[:：]\s*\[([^\]]*)\]", o)
            ev[x["id"]] = sorted({int(k) for k in re.findall(r"\d+", m.group(1)) if 1 <= int(k) <= n}) if m else []
        m = re.search(r"无临床信息\s*[:：]\s*\[([^\]]*)\]", o); nonclin = sorted({int(k) for k in re.findall(r"\d+", m.group(1)) if 1 <= int(k) <= n}) if m else []
        if a.nonclin == "separate": nonclin = sorted({int(k) for k in re.findall(r"\[(\d+)\]\s*无", outs2[j]) if 1 <= int(k) <= n})
        h = int(hashlib.sha1(c["uid"].encode()).hexdigest(), 16)
        cand = [x for x in CL[c["code"]]["criteria"] if ev[x["id"]] and len(ev[x["id"]]) <= 0.4 * n]
        time = [x for x in cand if x["kind"] in TIME]; pick = (time or cand)[h % len(time or cand)] if (time or cand) else None
        if not pick: rej["C-"].append({"uid": c["uid"], "reason": "no criterion with evidence in <= 40% of the patient sentences", "raw": o}); continue
        kill = ev[pick["id"]]; txt = delete(c["question"], [(p[k - 1][1], p[k - 1][2]) for k in kill])
        r = dict(c); r.update({"question": txt, "version": "C-", "parent_uid": c["uid"], "uid": c["uid"] + "|C-", "removed_criterion_id": pick["id"], "removed_criterion_kind": pick["kind"],
                               "removed_criterion": pick["text"], "removed_text": "".join(p[k - 1][3] for k in kill), "n_deleted": len(kill), "raw_output": o}); cm.append(r)
        pool = [k for k in nonclin if k not in kill]
        if len(pool) < len(kill): rej["Pd"].append({"uid": c["uid"], "reason": f"only {len(pool)} non-clinical sentences for {len(kill)} deletions"}); continue
        pool = sorted(pool, key=lambda k: hashlib.sha1(f"{c['uid']}|{k}".encode()).hexdigest())[: len(kill)]
        r = dict(c); r.update({"question": delete(c["question"], [(p[k - 1][1], p[k - 1][2]) for k in pool]), "version": "Pd", "parent_uid": c["uid"], "uid": c["uid"] + "|Pd",
                               "removed_text": "".join(p[k - 1][3] for k in pool), "n_deleted": len(pool), "matched_to_C-": pick["id"], **({"nonclin_output": outs2[j]} if a.nonclin == "separate" else {})}); pd.append(r)
    os.makedirs(a.out, exist_ok=True)
    for v, rows in (("C-", cm), ("Pd", pd)): write_jsonl(os.path.join(a.out, f"cases_{v}.jsonl"), rows); write_jsonl(os.path.join(a.out, f"rejects_{v}.jsonl"), rej[v])
    write_manifest(a.out, "lingxi_criterion_arms", vars(a), model=resolve_model(a.model), extra={"prompt": PROMPT, **({"nonclin_prompt": NONCLIN} if a.nonclin == "separate" else {})})
    import collections
    print(f"lingxi arms model={a.model}: C- {len(cm)} (rejected {len(rej['C-'])}), Pd {len(pd)} (rejected {len(rej['Pd'])}) of {len(cases)}; removed kinds {dict(collections.Counter(r['removed_criterion_kind'] for r in cm))}")


if __name__ == "__main__":
    main()
