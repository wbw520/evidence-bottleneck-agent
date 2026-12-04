"""Chinese note pipeline of the Evidence-Bottleneck Agent (EBA; named ceb in file and option names) for the LingxiDiag dialogues. Same
architecture as agent_ceb.py, with Chinese prompts and the ICD-10 checklist:

Step 1  NOTES      one call per PATIENT sentence (sentence-local: the doctor's preceding question and the patient's previous sentence are shown
                   only to resolve ellipsis, e.g. a bare "two months now"); items are typed symptom / time / impact / denied / context (Chinese
                   tags, see EXTRACT); the quote of an item IS its sentence, so grounding holds by construction and an edit changes only the
                   items of the sentences it touches. Unless --no-label-script or --no-filter is given, the script drops an item that names a diagnosis
                   (formal or lay disorder name; a label voiced by the patient or by others is not evidence).
        TEMPORAL RELATIONS  (--timeline) derived time relations, each citing the symptom / time items it rests on.
Step 2  CRITERIA CHECK  one verifier call per candidate category (every category of lingxi_checklist.json): each criterion is marked met
                   [items] / contradicted [items] / not stated (Chinese marks, see CHECK); the script tallies them (criterion score as
                   agent_ceb.symbolic_score).
Input: case files (dialogue in 'question'). Output rows: {uid, facts, check, check_marks, diagnostics, marks, symbolic, criteria, candidates,
raw outputs}: 'check' = tallies + reading rule, 'check_marks' = marks only (what --check-style marks of score_ceb.py shows for the English
notes). The decision is read out from the notes by score_mcq_zh.py --mode agentB (lettered options) or score_open.py --lang zh --mode agentB
(open-ended).
  python code/lingxi_ceb.py --model qwen38_27b --cases a.jsonl,b.jsonl --out na.jsonl,nb.jsonl [--timeline]
Several case files share ONE model load and one replay file, so a sentence that is identical across versions is generated once.
"""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MULTI_GPU, chat_prompt, generate_ckpt, read_jsonl, resolve_model, write_jsonl, write_manifest
from agent_ceb import symbolic_score
from lingxi_criterion_arms import patient_sentences

CL_PATH = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "lingxi_checklist.json")]     # --checklist replaces it
CL = json.load(open(CL_PATH[0]))["categories"]
SECTIONS = ["症状与行为", "时间与病程", "影响", "否认或排除", "背景"]
DERIVED = "推导出的时间关系"
LOCAL_SECTION = {"症状": "症状与行为", "时间": "时间与病程", "影响": "影响", "否认": "否认或排除", "背景": "背景"}
FILTER = ("不要记录：患者或他人提出的任何诊断或病名（如“我觉得我得的是……”“朋友说像是……”“网上查了是……”）；措辞的强烈程度；寒暄、客套和闲聊。"
          "不要解释，不要夸大严重程度，也不要自己给出诊断。\n")
EXTRACT = ("你在读一段医患对话中【患者】说的一句话。医生的提问和患者的上一句只用来理解省略和指代（例如“是的”“两个月了”指的是什么），不要从中提取。"
           "请写下【目标句】本身陈述的临床证据，每条一行：\n  <类别> | <简短、中性、完整的陈述>\n"
           "类别只能是：症状（患者体验到的、做的或想的）· 时间（起病、持续时间、频率、先后顺序）· 影响（对工作、学习、人际、日常生活的影响）· "
           "否认（患者说没有的症状，或说不是原因的因素）· 背景（问题出现之前的事件、既往史、家族史、检查结果）。\n"
           "{filter}如果目标句不含任何临床证据，只输出：无\n只输出证据行（或 无）。\n\n医生的提问（仅作上下文）：{q}\n患者的上一句（仅作上下文）：{prev}\n目标句：{target}")
FILTER_V3 = FILTER.replace("寒暄、客套和闲聊。", "寒暄、客套和闲聊，以及与健康无关的日常细节（怎么来的、交通、天气、就诊安排）。")     # --extract-prompt v3
TIMELINE = ("下面是从患者谈话中提取的【症状】和【时间】条目（已编号）。请整理时间线：对每个有起病、持续时间或结束时间的症状（或一组症状），写一行由条目推出的时间关系，"
            "并给出所依据的条目编号。条目允许时包括：哪类症状先出现、早多久；一类症状是否在另一类不存在的时期出现；每类症状总共持续多久；是持续存在还是反复发作，"
            "最长的无症状间隔。只用这些条目，不要猜测；约数照原样写（“大约一个月”）。如果推不出任何关系，只输出：无\n每行格式：  - <时间关系> | [条目编号]\n\n条目：\n{items}")
CHECK = ("你要逐条核对一个候选诊断的判据。下面是从患者谈话中提取的证据（已编号）和该诊断（ICD-10 类别）要求的判据。对每条判据判断：满足（给出支持它的证据编号）、"
         "否定（给出显示相反情况的证据编号）或未提及（证据没有涉及）。只根据证据条目，不要假设证据里没有的内容。不需要判断这个诊断对不对，只需逐条核对判据。\n"
         "特定判据的规则：\n- 持续时间和起病判据只能由【时间与病程】或【推导出的时间关系】中的条目确立；病程判据（发作次数、交替、持续的病程）可以通过比较时间条目确立，引用所比较的条目。\n"
         "- 要求某种情况“不存在”或“不足以”诊断另一疾病的判据：证据明确否认或明显不足时为满足；证据明确显示存在时为否定；否则为未提及。\n"
         "严格按以下格式，每条判据一行，不要其他内容：\n- <判据编号>: 满足 [3, 7]   或   否定 [2]   或   未提及\n\n证据：\n{facts}\n\n候选诊断：{name}\n判据：\n{crit}")
RULE = "核查的读法：有判据被否定的候选诊断应排除；其余候选中，判据满足得最完整的最可能；要求的时间判据未提及，对该候选不利。"
KIND = {"symptom": "症状", "duration": "持续时间", "onset": "起病", "course": "病程", "exclusion": "排除", "impairment": "功能损害"}
MARK = {"满足": "MET", "否定": "CONTRADICTED", "未提及": "NOT STATED", "MET": "MET", "CONTRADICTED": "CONTRADICTED", "NOT STATED": "NOT STATED", "NOT MET": "NOT STATED"}
MARK_ZH = {"MET": "满足", "CONTRADICTED": "否定", "NOT STATED": "未提及"}
# a diagnosis NAME in an item: formal names, lay names with a disorder suffix, ICD codes; bare symptom words (low mood, insomnia, anxiety) are evidence and stay
LABEL = re.compile(r"抑郁症|焦虑症|抑郁障碍|焦虑障碍|心境障碍|情绪障碍|情感障碍|双相|躁郁|精神分裂|强迫症|强迫障碍|适应障碍|应激障碍|创伤后应激|躯体形式|躯体化障碍|"
                   r"失眠症|睡眠障碍|多动症|抽动症|神经症|神经衰弱|精神病|抑郁发作|躁狂发作|\b[Ff]\d\d(\.\d)?\b")


def split_items(out):
    for line in out.splitlines():
        m = re.match(r"\s*(?:[-*•]\s*)?[*`<]*\s*(症状|时间|影响|否认|背景)\s*[*`>]*\s*[|｜]\s*(.+)$", line.strip())
        if m: yield LOCAL_SECTION[m.group(1)], m.group(2).strip().strip('"“”')


def parse_local(outs, sents, use_filter):
    items, diag = {s: [] for s in SECTIONS}, {"n_items": 0, "dropped_label": 0, "time_not_stated": False, "n_sentences": len(sents), "sentences_without_items": 0}
    for s, out in zip(sents, outs):
        got = 0
        for sec, st in split_items(out):
            if use_filter and LABEL.search(st): diag["dropped_label"] += 1; continue
            items[sec].append((st, s)); got += 1
        diag["sentences_without_items"] += got == 0
    if not items["时间与病程"]: diag["time_not_stated"] = True
    flat, k = [], 0
    for sec in SECTIONS:
        for st, q in items[sec]: k += 1; flat.append({"n": k, "section": sec, "statement": st, "quote": q})
    diag["n_items"] = k; diag["items"] = flat
    return diag


def apply_evidence_filter_zh(out, dg):
    """The evidence filter's answer (--evidence-filter, --filter-mode list) applied to the Chinese items (same rules as
    agent_ceb.apply_evidence_filter; the Chinese diagnosis-name filter LABEL runs again on every statement that stays)."""
    import collections
    dec = {}
    for line in (out or "").splitlines():
        m = re.match(r"\s*\[?(\d+)\]?[.)：:]?\s*\**\s*(KEEP|DROP)\b\**\s*[|｜:：\-]?\s*(.*)$", line.strip(), re.I)
        if m: dec[int(m.group(1))] = (m.group(2).upper(), m.group(3).strip().strip('"“”'))
    kept, cnt = [], collections.Counter()
    for x in dg["items"]:
        d = dec.get(x["n"])
        if d is None: cnt["unparsed_kept"] += 1; new = x["statement"]
        elif d[0] == "DROP": cnt["drop_" + (d[1][:1].lower() if d[1][:1].lower() in "abcd" else "other")] += 1; continue
        else: new = d[1] or x["statement"]; cnt["keep"] += 1
        if LABEL.search(new): cnt["drop_label_script"] += 1; continue
        kept.append(dict(x, statement=new, orig_statement=x["statement"]))
    order = {s_: i for i, s_ in enumerate(SECTIONS)}
    kept.sort(key=lambda x: (order.get(x["section"], 99), x["n"]))
    for k, x in enumerate(kept, 1): x["n"] = k
    dg["evidence_filter"] = dict(cnt); dg["items_before_filter"] = dg["items"]; dg["items"] = kept; dg["n_items"] = len(kept)
    dg["time_not_stated"] = not any(x["section"] == "时间与病程" for x in kept)
    return dg


def render_facts(items, drop=(), quotes=False):
    drop = set(drop); drop |= {x["n"] for x in items if x.get("sources") and not (set(x["sources"]) - drop)}; lines = []
    for s in SECTIONS + [DERIVED]:
        own = [x for x in items if x["section"] == s and x["n"] not in drop]
        if s == DERIVED and not own: continue
        lines.append(s + "：")
        if not own: lines.append("  - 未提及" if s == "时间与病程" else "  - 无")
        lines += [f'  [{x["n"]}] {x["statement"]}' + (f'（依据条目 {x["sources"]}）' if x.get("sources") else (f'（“{x["quote"]}”）' if quotes else "")) for x in own]
    return "\n".join(lines)


SCRIPT_ON = [True]                                   # --no-label-script: the diagnosis-name script is off; the extraction instruction alone keeps labels out


def parse_timeline(out, items):
    valid = {x["n"] for x in items if x["section"] in ("症状与行为", "时间与病程")}; k = len(items); added = 0
    for line in out.splitlines():
        m = re.match(r"\s*[-*•]\s*(.+?)\s*[|｜]\s*\[([^\]]*)\]\s*$", line)
        if not m: continue
        src = sorted({int(x) for x in re.findall(r"\d+", m.group(2))} & valid); st = m.group(1).strip()
        if not src or not st or (SCRIPT_ON[0] and LABEL.search(st)): continue
        k += 1; added += 1; items.append({"n": k, "section": DERIVED, "statement": st, "quote": "", "sources": src})
    return added


def parse_marks(out, crit):
    got = {}
    for line in out.splitlines():
        m = re.match(r"\s*(?:[-*•]|\d+[.)])?\s*[*`]*([a-z_0-9.]+)[*`]*\s*(?:[(（][^)）]*[)）])?\s*[*`]*\s*[:：]\s*[*`]*\s*(满足|否定|未提及|NOT STATED|NOT MET|MET|CONTRADICTED)[*`]*\s*(\[[^\]]*\])?", line, re.I)
        if m: got[m.group(1).lower()] = (MARK[m.group(2).upper() if m.group(2).isascii() else m.group(2)], [int(x) for x in re.findall(r"\d+", m.group(3) or "")])
    got.update({k.split(".")[-1]: v for k, v in list(got.items())})
    find = lambda cid: got.get(cid.lower()) or got.get(cid.lower().split(".")[-1])
    marks = {c["id"]: find(c["id"]) or ("NOT STATED", []) for c in crit}
    marks = {k: (st, ev if st != "NOT STATED" else []) for k, (st, ev) in marks.items()}
    return marks, sum(find(c["id"]) is not None for c in crit) >= max(1, (len(crit) + 1) // 2)


def render_check(keys, names, marks, sym, crit_of, tallies=True):
    lines = []
    for k in keys:
        x = sym[k]
        lines.append(f"{k} {names[k]}" + (f"：{x['n']} 条判据中满足 {x['met']} 条，否定 {x['contradicted']} 条，未提及 {x['not_stated']} 条"
                                           + (f"；时间判据满足 {x['time_met']}/{x['time_n']}" if x["time_n"] else "") if tallies else "："))
        for cr in crit_of[k]:
            st, ev = marks[k][cr["id"]]; lines.append(f"   - {cr['id']}（{KIND.get(cr['kind'], cr['kind'])}）：{MARK_ZH[st]}" + (f" {ev}" if ev else ""))
    return "\n".join(lines) + (f"\n\n{RULE}" if tallies else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--cases", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--no-label-script", action="store_true", help="the diagnosis-name script is off; the extraction instruction stays")
    ap.add_argument("--extract-prompt", default="v1", choices=["v1", "v3", "v1d", "v3d", "v1df", "v3df"], help="v1: base wording; v3: everyday details unrelated to health not recorded; modifier d: denied diagnoses not recorded either; modifier f: frequency / amount kept in the symptom statement")
    ap.add_argument("--timeline", action="store_true"); ap.add_argument("--no-filter", action="store_true"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--quotes", action="store_true", help="show each item's sentence in the notes (default off: a Chinese patient sentence often carries several items, so quoting it repeats the account)")
    ap.add_argument("--checklist", default="", help="alternative checklist json (default lingxi_checklist.json)")
    ap.add_argument("--evidence-filter", action="store_true", help="the evidence filter of agent_ceb.py on the Chinese items (after the extraction); --filter-mode list needs --filter-endpoint")
    ap.add_argument("--filter-endpoint", default="", help="empty = the agent's own model filters (--filter-mode note only); a URL = OpenAI-compatible endpoint of a separately served filter model"); ap.add_argument("--filter-model", default="qwen35-9b-filter")
    ap.add_argument("--filter-mode", default="list", choices=["list", "note"])
    ap.add_argument("--ckpt", default="", help="replay file (default: <dir of first --out>/ckpt_<model>.jsonl); kept across runs so that versions re-use identical calls")
    a = ap.parse_args()
    if a.checklist: CL.clear(); CL.update(json.load(open(a.checklist))["categories"]); CL_PATH[0] = a.checklist
    from vllm import LLM, SamplingParams
    case_files, out_files = a.cases.split(","), a.out.split(","); assert len(case_files) == len(out_files)
    kw = {"limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 0}} if a.model in MULTI_GPU or a.model.startswith(("gemma4", "qwen35")) else {}
    llm = LLM(resolve_model(a.model), dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.90, seed=20260918, max_num_seqs=256, **kw); tok = llm.get_tokenizer()
    ckpt = a.ckpt or os.path.join(os.path.dirname(os.path.abspath(out_files[0])), f"ckpt_{a.model}.jsonl")
    ask = lambda text: chat_prompt(tok, a.model, [{"role": "user", "content": text}])
    gen = lambda prompts, n: generate_ckpt(llm, a.model, prompts, SamplingParams(temperature=0.0, max_tokens=n), ckpt)[0]
    keys = list(CL); names = {k: CL[k]["name"] for k in keys}; crit_of = {k: CL[k]["criteria"] for k in keys}
    crit_text = lambda k: "\n".join(f"- {x['id']}（{KIND.get(x['kind'], x['kind'])}）：{x['text']}" for x in crit_of[k])
    flt = "" if a.no_filter else (FILTER_V3 if a.extract_prompt.startswith("v3") else FILTER); SCRIPT_ON[0] = not a.no_label_script
    if "d" in a.extract_prompt[2:] and flt:               # modifier d: a diagnosis the patient says they do NOT have is a label too
        flt = flt.replace("（如“我觉得我得的是……”“朋友说像是……”“网上查了是……”）", "（如“我觉得我得的是……”“朋友说像是……”“网上查了是……”，也包括患者说自己没有的诊断，如“我觉得我不是抑郁症”）")
        assert "也包括患者说自己没有的诊断" in flt
    for cf, of in zip(case_files, out_files):
        cases = read_jsonl(cf)[: a.limit or None]
        units = []                                          # per case: [(doctor question, previous patient sentence, target sentence)]
        for c in cases:
            lines = c["question"].split("\n"); ps = patient_sentences(c["question"]); u = []
            for j, (li, _, _, s) in enumerate(ps):
                q = next((re.sub(r"^医生[：:]\s*", "", lines[x]) for x in range(li - 1, -1, -1) if lines[x].startswith("医生")), "（无）")
                u.append((q, ps[j - 1][3] if j else "（无，这是第一句）", s))
            units.append(u)
        X = EXTRACT
        if "f" in a.extract_prompt[2:]:                      # modifier f: frequency / amount kept in the statement of that symptom
            X = EXTRACT.replace("{filter}如果目标句不含任何临床证据", "如果目标句说了某个症状出现的频率或程度（“大多数晚上”“每天”“偶尔”“有一点”），把它写进这个症状的陈述里，不要单独另起一条。\n{filter}如果目标句不含任何临床证据")
            assert "写进这个症状的陈述里" in X
        outs = gen([ask(X.format(filter=flt, q=q, prev=p, target=s)) for u in units for q, p, s in u], 200)
        diags, raw, pos = [], [], 0
        for u in units: raw.append(outs[pos:pos + len(u)]); diags.append(parse_local(raw[-1], [s for _, _, s in u], not a.no_filter and not a.no_label_script)); pos += len(u)
        if a.evidence_filter and a.filter_mode == "note":   # --filter-mode note: one call per note with its sentence (agent_ceb.EVIDENCE_FILTER_NOTE), deletion-only shortening
            import collections
            from agent_ceb import apply_note_filter, note_filter_prompt, remote_run
            flat_items = [(ci, x) for ci, dg in enumerate(diags) for x in dg["items"]]
            fp = [note_filter_prompt(x, "zh") for _, x in flat_items]
            fo = (remote_run(fp, a.filter_endpoint, a.filter_model, 150, ckpt) if a.filter_endpoint else
                  [(t, False, None) for t in gen([ask(t) for t in fp], 150)])      # without an endpoint the same model plays every role, the filter included
            ans = collections.defaultdict(dict)
            for (ci, x), o in zip(flat_items, fo): ans[ci][x["n"]] = o[0]
            for ci, dg in enumerate(diags):
                if dg["items"]: apply_note_filter(dg, ans[ci], lambda t: bool(LABEL.search(t)), SECTIONS, "时间与病程", "zh")
                dg["evidence_filter_raw"] = {str(n): t for n, t in ans[ci].items()}
            tot = collections.Counter(); [tot.update(dg.get("evidence_filter", {})) for dg in diags]
            print(f"evidence filter (per note, {len(flat_items)} notes): {dict(tot)}", flush=True)
        elif a.evidence_filter:                             # --filter-mode list: the English pipeline's filter prompt with the Chinese language line
            from agent_ceb import EVIDENCE_FILTER_ZH as EVIDENCE_FILTER, remote_run
            ftxt = lambda items: "\n".join(f'{x["n"]}. ({x["section"]}) {x["statement"]}   [sentence: "{x["quote"]}"]' for x in items)
            texts = [EVIDENCE_FILTER.format(notes=ftxt(dg["items"])) if dg["items"] else "Output exactly: NONE" for dg in diags]
            fo = remote_run(texts, a.filter_endpoint, a.filter_model, 2500, ckpt)
            for (o, cut, _), dg in zip(fo, diags):
                if dg["items"]: apply_evidence_filter_zh(o, dg)
                dg["evidence_filter_raw"] = o; dg["evidence_filter_truncated"] = bool(cut)
        if a.timeline:
            sel = lambda dg: [x for x in dg["items"] if x["section"] in ("症状与行为", "时间与病程")]
            tl = gen([ask(TIMELINE.format(items="\n".join(f'[{x["n"]}]（{x["section"]}）{x["statement"]}' for x in sel(dg)))) if sel(dg) else ask("只输出：无") for dg in diags], 500)
            for t, dg in zip(tl, diags): dg["derived"] = parse_timeline(t, dg["items"]); dg["timeline_raw"] = t
        facts = [render_facts(dg["items"], quotes=a.quotes) for dg in diags]
        chk = gen([ask(CHECK.format(facts=f, name=names[k], crit=crit_text(k))) for f in facts for k in keys], 400)
        rows = []
        for i, (c, dg, f) in enumerate(zip(cases, diags, facts)):
            part = chk[i * len(keys):(i + 1) * len(keys)]; parsed = {k: parse_marks(o, crit_of[k]) for k, o in zip(keys, part)}
            marks = {k: parsed[k][0] for k in keys}; sym = {k: symbolic_score(marks[k], crit_of[k]) for k in keys}
            rows.append({"uid": c["uid"], "facts": f, "check": render_check(keys, names, marks, sym, crit_of), "check_marks": render_check(keys, names, marks, sym, crit_of, tallies=False),
                         "facts_ok": dg["n_items"] > 0, "check_ok": all(parsed[k][1] for k in keys), "diagnostics": dg, "quotes_in_notes": a.quotes, "marks": marks, "symbolic": sym,
                         "criteria": {k: [{"id": x["id"], "kind": x["kind"]} for x in crit_of[k]] for k in keys}, "candidates": keys, "candidate_names": names,
                         "facts_raw": raw[i], "check_raw": part})
        write_jsonl(of, rows)
        n = len(rows); d = [r["diagnostics"] for r in rows]
        print(f"lingxi_ceb model={a.model} file={os.path.basename(of)} n={n} check_ok={sum(r['check_ok'] for r in rows)/n:.3f} items_per_case={sum(x['n_items'] for x in d)/n:.1f} "
              f"dropped_label={sum(x['dropped_label'] for x in d)/n:.2f} time_not_stated={sum(x['time_not_stated'] for x in d)/n:.3f}"
              + (f" derived_per_case={sum(x.get('derived', 0) for x in d)/n:.2f}" if a.timeline else ""), flush=True)
    write_manifest(os.path.dirname(os.path.abspath(out_files[0])), f"lingxi_ceb:{a.model}", vars(a), model=resolve_model(a.model),
                   extra={"prompts": {"extract": EXTRACT, "filter": FILTER, "timeline": TIMELINE, "check": CHECK, "rule": RULE}, "label_regex": LABEL.pattern, "checklist": CL_PATH[0]})


if __name__ == "__main__":
    main()
