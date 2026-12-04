"""Named comparison baselines: re-implementations of the DIAGNOSTIC STEP of three published systems on a fixed text with lettered options - not reproductions of the systems.
  wisemind       WiseMind (npj Digit Med 2026): the 'Reasonable Mind' decision maker walking its DSM-5-TR trees node by node
  magi           MAGI (Findings ACL 2025): the diagnosis agent's PsyCoT detection prompt, one call per candidate option
  dsm5agentflow  DSM5AgentFlow (CIKM 2025): the diagnostician, observations -> retrieval over its 21 DSM-5 fact sheets -> diagnosis
Sources: the third-party files are NOT distributed with this code. They are read at run time from OUT_ROOT/E011_named_baselines/sources/
(see README for where to obtain them):
  wisemind/history_1ea41e1/{mdd,anx,bp}_tree_dfs_detailed.csv, WiseMind_prompts.json      (WiseMind repository, commit 1ea41e1)
  magi/magi_appendixD_prompts_verbatim.txt                                                (Appendix D of the MAGI paper, text of the PDF)
  dsm5agentflow/repo/agents/full_conversation_agent.py, repo/datasets/documents/*.pdf     (DSM5AgentFlow repository)
Every prompt is read from the source file and the adaptations to a fixed text (marked [A] in the comments) are applied as listed string
edits that must match exactly (a changed source fails loudly instead of silently changing the prompt).
Protocol: the reader plays every role; vLLM, bf16, greedy (temperature 0), seed 20260918, thinking OFF for the method calls; one generation
per unique prompt; each step is batched over all texts (WiseMind: level by level over all texts and the three trees) and checkpointed with
common.generate_ckpt (<out>.ckpt.jsonl; a re-run of a killed job replays it; removed when the output is written).
Input: lettered case file(s) of one dataset (MentalBench or LingxiDiag). Output: one row per case {uid, thinking, thinking_cut, native_letter,
native_detail}. `thinking` = the method's trace wrapped in the reader's own reasoning markers exactly like the rows of the Reasoning
baseline (think_ceb.py), so the same letter read-outs read the options after it with no change:
  MentalBench:  score_mcq.py --mode think --aux <out> --gen-tokens 0 --gen-batch-size 1
  LingxiDiag:   score_mcq_zh.py --mode think_single --aux <out>
native_letter = the method's own answer (secondary accuracy; None = no answer, scored wrong); thinking_cut = some method call hit its token budget.
The DSM5AgentFlow retrieval needs sentence-transformers and PyPDF2 (run with 6.1.0 and 3.0.1) and the embedding model EMBED_MODEL.
  python code/named_baselines.py --method wisemind --model qwen38_27b --cases cases_all.jsonl --out traces.jsonl
"""
import argparse, ast, csv, hashlib, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MULTI_GPU, OUT_ROOT, THINK_END, chat_prompt, generate_ckpt, read_jsonl, read_jsonl_tolerant, resolve_model, write_jsonl, write_manifest

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20260918
SRC = os.path.join(OUT_ROOT, "E011_named_baselines", "sources")
WM_DIR = os.path.join(SRC, "wisemind", "history_1ea41e1")
MAGI_TXT = os.path.join(SRC, "magi", "magi_appendixD_prompts_verbatim.txt")
DSM_REPO = os.path.join(SRC, "dsm5agentflow", "repo")
RAG_CACHE = os.path.join(OUT_ROOT, "E011_named_baselines", "rag_cache", "nomic-embed-text-v1.5_chunks.npz")
EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5"                       # = Ollama 'nomic-embed-text:latest' weights; no task prefix, as their Ollama call
EMBED_REV = "e9b6763023c676ca8431644204f50c2b100d9aab"                # pinned snapshot (remote code nomic-ai/nomic-bert-2048 @ 7710840340a0)
BUDGET = {"wisemind": 512, "magi": 1536, "dsm5_obs": 1024, "dsm5_diag": 1536}   # token budget of one method call
READOUT_MAX = 32768                                                  # read-out context (LingxiDiag: 12 options x MAGI traces)
CRITERIA = {"mentalbench": os.path.join(HERE, "dsm5_checklist.json"), "lingxidiag": os.path.join(HERE, "lingxi_checklist.json")}   # the checklists the criteria-guided prompt baseline uses (score_mcq.py / score_mcq_zh.py --criteria)
NAMES_FROM = os.path.join(OUT_ROOT, "E003", "cases_O.jsonl")         # MentalBench option name -> disorder code (as --names-from of score_mcq.py)


# =============================================================================================================== shared
def dataset_of(case):
    return "lingxidiag" if case.get("option_codes") else "mentalbench"


def opts(case):
    return list(case["options"].items())                             # [(letter, name)] in the case's own order (A..D / A..L)


def wrap_trace(model_key, trace):
    """The trace as the reader's own reasoning, in the exact shape of the rows of the Reasoning baseline (think_ceb.py):
    Qwen: '<reasoning>\\n</think>\\n\\n' (the template opens <think> itself); Gemma-4: '<|channel>thought\\n<reasoning><channel|>'."""
    if model_key not in THINK_END: raise SystemExit(f"no end-of-thinking marker for {model_key} (common.THINK_END)")
    if model_key.startswith("gemma4"): return "<|channel>thought\n" + trace.strip() + THINK_END[model_key]
    return trace.strip() + "\n" + THINK_END[model_key]


def must_replace(s, old, new, count=1, what=""):
    n = s.count(old)
    if n != count: raise ValueError(f"source edit {what!r}: expected {count} occurrence(s) of {old[:70]!r}, found {n}")
    return s.replace(old, new)


class Generator:
    """vLLM offline reader for the METHOD calls: thinking OFF, greedy, one generation per unique prompt, checkpointed (common.generate_ckpt)."""
    def __init__(self, model_key, ckpt, max_model_len):
        from vllm import LLM
        kw = {"limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 0}} if model_key in MULTI_GPU or model_key.startswith(("gemma4", "qwen35")) else {}
        self.key, self.path, self.ckpt, self.max_len = model_key, resolve_model(model_key), ckpt, max_model_len
        self.llm = LLM(self.path, dtype="bfloat16", max_model_len=max_model_len, gpu_memory_utilization=0.90, seed=SEED, max_num_seqs=128, **kw)
        self.tok = self.llm.get_tokenizer()

    def __call__(self, msgs_list, budget):
        from vllm import SamplingParams
        prompts = [chat_prompt(self.tok, self.key, m, thinking=False) for m in msgs_list]
        uniq = list(dict.fromkeys(prompts))
        for p in sorted(uniq, key=len)[-3:]:                         # the longest prompts must leave room for the budget
            n = len(self.tok(p, add_special_tokens=False).input_ids)
            if n + budget > self.max_len: raise SystemExit(f"prompt of {n} tokens + budget {budget} > max_model_len {self.max_len}")
        texts, _ = generate_ckpt(self.llm, self.path, uniq, SamplingParams(temperature=0.0, max_tokens=budget), self.ckpt, chunk=2048)
        out = dict(zip(uniq, texts))
        cut = {p: len(self.tok(t, add_special_tokens=False).input_ids) >= budget for p, t in out.items()}
        print(f"[gen] {len(uniq)} unique prompts for {len(prompts)} calls, budget {budget}, cut at budget {sum(cut.values())}", flush=True)
        return [out[p] for p in prompts], [cut[p] for p in prompts]


# =============================================================================================================== WiseMind
TREE_ORDER = ["mdd", "anx", "bp"]
TREE_TITLE = {"mdd": "depressive disorders (WiseMind mdd tree)", "anx": "anxiety disorders (WiseMind anx tree)", "bp": "bipolar disorders (WiseMind bp tree)"}

# Minimal text edits of the tree descriptions [A]. Applied in this order to every node of every tree; `expect` = the number of replacements
# over the three trees (asserted at load); `source` says what the edit does (drop the entry to drop the edit).
WM_TEXT_EDITS = [
    {"id": "escape_newline", "re": r"\\\\n|\\n", "new": "\n", "expect": 86, "source": "literal \\n -> newline; the CSV holds a doubled backslash"},
    {"id": "escape_tab_unicode", "re": r"\\\\t|\\t|\\\\u[0-9a-fA-F]{4}|\\u[0-9a-fA-F]{4}", "new": None, "expect": 63,
     "source": "same kind as escape_newline: literal \\t -> tab, literal \\uXXXX -> the character, e.g. \\u2019 -> ’ in SUB and MED"},
    {"id": "mojibake_geq", "node": "DEPEPS", "re": "�5 symptoms", "new": "≥5 symptoms", "expect": 1, "source": "mojibake -> ≥"},
    {"id": "mojibake_apostrophe", "node": "DEPCOM_DIST", "re": "patient�s", "new": "patient’s", "expect": 1, "source": "mojibake -> ’"},
    {"id": "asked_to_stated", "re": r"(?:has to|should) be explicitly asked", "new": "has to be explicitly stated in the text", "expect": 10,
     "source": "'has to be / should be explicitly asked' -> 'has to be explicitly stated in the text'"},
    {"id": "gate_mdd_icebreak", "node": "MDDROOT", "re": re.escape("1. Figuring out the main reason to visit and ice-break after. When the user greet with you, give a warm prase and try to delight user's day \n "),
     "new": "", "expect": 1, "source": "gate: greeting/ice-breaking sentences removed, criterion kept"},
    {"id": "gate_mdd_all_asked", "node": "MDDROOT", "re": re.escape(" Make all the questions have been asked, otherwise ask_more_details"), "new": "", "expect": 1,
     "source": "MDDROOT: the sentence requiring all questions to have been asked removed"},
    {"id": "gate_mdd_must_be_asked", "node": "MDDROOT", "re": re.escape("MUST BE explicitly asked to determine"), "new": "MUST BE explicitly answered in the text to determine",
     "expect": 1, "source": "the screening questions 'MUST BE explicitly asked' -> 'MUST BE explicitly answered in the text'; same reason as asked_to_stated"},
    {"id": "gate_anx_icebreak", "node": "ANXIETYROOT", "re": re.escape("ask the patient necessary ice-breaking questions (such as what's the purpose of the visit or any necessary question to make the patient feel comfortable and build connections; these are not related to the symptoms and it is only for ice-breaking) to initiate the interview. "),
     "new": "", "expect": 1, "source": "gate: ice-breaking sentence removed, criterion kept"},
    {"id": "gate_bp_icebreak", "node": "ELEVATEDMOOD", "re": re.escape("ask the patient necessary ice-breaking questions (such as what's the purpose of the visit or any necessary question to make the patient feel comfortable and build connections; these are not related to the symptoms and it is only for ice-breaking) to initiate the interview. "),
     "new": "", "expect": 1, "source": "gate: ice-breaking sentence removed, criterion kept"},
]


def _unescape(m):
    s = m.group(0).lstrip("\\")
    return "\t" if s == "t" else chr(int(s[1:], 16))


def wm_edit_description(name, desc, counts=None):
    for e in WM_TEXT_EDITS:
        if e.get("node") and e["node"] != name: continue
        desc, n = re.subn(e["re"], e["new"] if e["new"] is not None else _unescape, desc)
        if counts is not None: counts[e["id"]] = counts.get(e["id"], 0) + n
    return desc


def wm_load_tree(kind, counts=None):
    """Their utils.WiseMind_Tree: bigtree dataframe_to_tree(df, node_type=BinaryNode) on the CSV, i.e. nodes created in row order and a node's FIRST child
    (in CSV order) is .left = criterion met, the second .right = not met. Parsed here without bigtree.
    Returns {"gate": path of the node below the dummy ROOT (their tree_search(tree.left)), "nodes": {path: {...}}}."""
    nodes, root = {}, None
    with open(os.path.join(WM_DIR, f"{kind}_tree_dfs_detailed.csv"), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            path = r["path"]; parent = path.rsplit("/", 1)[0]
            assert path.rsplit("/", 1)[1] == r["name"] and path not in nodes, path
            nodes[path] = {"name": r["name"], "desc_raw": r["Description"], "desc": wm_edit_description(r["name"], r["Description"], counts), "children": []}
            if parent:
                nodes[parent]["children"].append(path); assert len(nodes[parent]["children"]) <= 2, path
            else:
                root = path
    assert len(nodes[root]["children"]) == 1
    for p, n in nodes.items():
        assert len(n["children"]) in (0, 2) or p == root, f"{kind}: {p} has one child"
    return {"gate": nodes[root]["children"][0], "nodes": nodes}


def wm_load_trees():
    counts = {}
    trees = {k: wm_load_tree(k, counts) for k in TREE_ORDER}
    for e in WM_TEXT_EDITS:
        if counts.get(e["id"], 0) != e["expect"]: raise ValueError(f"WiseMind text edit {e['id']}: {counts.get(e['id'], 0)} replacements, expected {e['expect']}")
    return trees


# The decision-maker system prompt of WiseMind, edited [A]: action 4 (detect_contradiction) and its example removed, "current dialogue / conversation"
# -> "the patient text". (old, new, expected count); applied to WiseMind_prompts.json['WiseMind_decision_maker']['system_prompt'].
WM_SYS_EDITS = [
    ("Your role is to evaluate whether responses meet specific criteria, require more detailed investigation, or contain contradictions with previous information.",
     "Your role is to evaluate whether responses meet specific criteria or require more detailed investigation.", 1),
    ("1. The current conversation, including the most recent patient's response.", "1. The patient text, including the most recent patient's response.", 1),
    ("You must select ONE of these four actions:\n[met_criteria, not_met_criteria, ask_more_detail, detect_contradiction]",
     "You must select ONE of these three actions:\n[met_criteria, not_met_criteria, ask_more_detail]", 1),
    ("the information from the current dialogue clearly shows", "the information from the patient text clearly shows", 2),
    ("Select this action when the current dialogue lacks sufficient information", "Select this action when the patient text lacks sufficient information", 1),
    ("\n\n4) detect_contradiction:\n - Select this action when the patient's current response directly contradicts specific information from the previous conversation summarization.\n - Missing information is NOT considered a contradiction — only direct opposing statements.", "", 1),
    ("- The current dialogue and patient’s response", "- The patient text and patient’s response", 1),
    ("\n - If selecting detect_contradiction, you MUST explicitly specify in your <Reason_for_Action> which part of the summarization (e.g., 'MANIC' node) is contradicted by the patient's statement.", "", 1),
    ("<Action>Selected action from the four options above</Action>", "<Action>Selected action from the three options above</Action>", 1),
    ("Example for detect_contradiction:\n<Reason_for_Action>Contradiction found; please refer back to the node **SUB**.</Reason_for_Action>\n<Action>detect_contradiction</Action>\n\n", "", 1),
]


def wm_prompts():
    d = json.load(open(os.path.join(WM_DIR, "WiseMind_prompts.json"), encoding="utf-8"))["WiseMind_decision_maker"]
    s = d["system_prompt"]
    for old, new, c in WM_SYS_EDITS: s = must_replace(s, old, new, c, "WiseMind system prompt")
    assert "contradiction" not in s.lower() and "current dialogue" not in s and "current conversation" not in s.lower(), s
    return s, d["user_prompt"]                                       # user template verbatim: Conversation dialogue: {st_memo} / Current Node Info: {node} / Patient's Response: {patient_res}.


def parser_llm_WiseMind(doc_response: str, num_of_ouputs: int = 2) -> dict:
    '''VERBATIM from WiseMind utils.py (commit 1ea41e1).'''
    final_response = {}
    pattern = r'<([^>]+)>(\n?.*?\n?)<\/\1>'
    pattern2 = r'<([^>]+)>(.*?)<\/\1>'

    # Find all matches in the text
    matches = re.findall(pattern, doc_response)
    if len(matches) != num_of_ouputs:
        matches = re.findall(pattern2, doc_response.replace('\n',''))

    # Print results
    for match in matches:
        tag, content = match
        raw_content = content.replace('\n','')
        final_response[tag] = raw_content
    if len(final_response) != num_of_ouputs:
        for key in ['Reason_for_Action','Action','Response','Reason_for_Response']:
            if key not in final_response:
                if key == 'Response':
                    final_response[key] = 'Can you elaborate more?'

                else:
                    final_response[key] = 'error in parsing'

        final_response['Action'] = 'ask_more_detail'
    return final_response


def wm_decide(raw):
    """Their parser; their exact comparisons (Action == 'met_criteria' -> left). Everything else is NOT met [A]: ask_more_detail or a parse failure
    -> not met, WiseMind's own rule after 15 unresolved questions. status records why."""
    p = parser_llm_WiseMind(raw)
    failed = "Response" in p or "Action" not in p or "Reason_for_Action" not in p     # the parser filled its defaults, or two tags of other names
    act = p.get("Action", "")
    status = ("parse_failure" if failed else "met" if act == "met_criteria" else "not_met" if act == "not_met_criteria"
              else "ask_more_detail" if act == "ask_more_detail" else "other")
    # the reason as written (their parser deletes newlines without a space, gluing the words of a multi-line reason): used for the summary bank (one
    # line) and the trace; the decision itself comes from their parser only
    m = re.search(r"<Reason_for_Action>(.*?)</Reason_for_Action>", raw, re.S)
    reason = "" if failed else (m.group(1).strip() if m else p.get("Reason_for_Action", ""))
    return {"status": status, "action": act, "reason": reason}


def wm_messages(system, user_tmpl, bank, node, text):
    st_memo = f"Previous Summarization: {bank}"                      # [A] their summary bank (dict repr) with Reason_for_Action as the summary
    user = user_tmpl.format(st_memo=st_memo, node=f"{node['name']}: {node['desc']}", patient_res=text)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def wm_walk(texts, trees, decide_batch, system, user_tmpl):
    """All three trees for every text [A], walked LEVEL BY LEVEL: one batched call per level over every unfinished (text, tree) walker.
    A leaf ends the walk without a call. The summary bank of a walker holds the nodes decided met / not met in that tree (as their summary_bank, which
    an unresolved node never enters)."""
    walkers = [{"i": i, "tree": k, "cur": trees[k]["gate"], "steps": [], "bank": {}} for i in range(len(texts)) for k in TREE_ORDER]
    level = 0
    while True:
        active = [w for w in walkers if trees[w["tree"]]["nodes"][w["cur"]]["children"]]
        if not active: break
        nodes = [trees[w["tree"]]["nodes"][w["cur"]] for w in active]
        raws, cuts = decide_batch([wm_messages(system, user_tmpl, w["bank"], n, texts[w["i"]]) for w, n in zip(active, nodes)])
        for w, n, raw, cut in zip(active, nodes, raws, cuts):
            d = wm_decide(raw)
            w["steps"].append({"node": n["name"], **d, "cut": bool(cut), "raw": raw})
            if d["status"] in ("met", "not_met"): w["bank"][n["name"]] = {"summarization": " ".join(d["reason"].split()), "decision": d["action"]}
            w["cur"] = n["children"][0] if d["status"] == "met" else n["children"][1]
        level += 1
        print(f"[wisemind] level {level}: {len(active)} node decisions", flush=True)
    return walkers


DECISION_TEXT = {"met": "met", "not_met": "not met", "ask_more_detail": "not met (undecided: ask_more_detail)",
                 "parse_failure": "not met (no parsable decision)", "other": "not met (unrecognised action)"}


def wm_trace(ws, trees):
    out = ["WiseMind diagnostic trees (DSM-5-TR differential diagnosis), each walked node by node over the patient text: "
           "criterion met -> first branch, not met -> second branch, until a diagnosis is reached."]
    for w in ws:
        out.append(f"\nTree: {TREE_TITLE[w['tree']]}")
        for s in w["steps"]:
            line = f"- {s['node']}: {DECISION_TEXT[s['status']]}."
            if s["reason"].strip(): line += f" Reason: {s['reason'].strip()}"
            out.append(line)
        leaf = trees[w["tree"]]["nodes"][w["cur"]]
        out.append(f"Reached: {leaf['name']} - {leaf['desc'].strip()}")
    return "\n".join(out)


def wm_native(case, leaves, leafmap):
    """The method's own answer [A]: an option is hit if a reached leaf maps to it (wisemind_leaf_map.json); one hit -> that option; several ->
    disorder leaf over normal leaf, then the category order of the leaf map; remaining ties: the leaf's own preference order, then tree order,
    then letter."""
    ds = dataset_of(case)
    letter_of = {(case["option_codes"][L] if ds == "lingxidiag" else n): L for L, n in opts(case)}
    prio = leafmap["category_priority"]; hits = []
    for t_rank, k in enumerate(TREE_ORDER):
        e = leafmap["leaves"][f"{k}:{leaves[k]}"]
        for p_rank, target in enumerate(e[ds]):
            if target in letter_of: hits.append({"letter": letter_of[target], "leaf": f"{k}:{leaves[k]}", "category": e["category"], "pref": p_rank, "tree": t_rank})
    detail = {"leaves": {k: leaves[k] for k in TREE_ORDER}, "hits": [(h["leaf"], h["letter"]) for h in hits], "rule": None}
    if not hits: detail["rule"] = "no hit"; return None, detail
    if len({h["letter"] for h in hits}) == 1: detail["rule"] = "single option"; return hits[0]["letter"], detail
    if any(h["category"] != "normal" for h in hits): hits = [h for h in hits if h["category"] != "normal"]
    best = min(prio.index(h["category"]) if h["category"] in prio else len(prio) for h in hits)
    hits = [h for h in hits if (prio.index(h["category"]) if h["category"] in prio else len(prio)) == best]
    if len({h["letter"] for h in hits}) == 1: detail["rule"] = "category order"; return hits[0]["letter"], detail
    h = min(hits, key=lambda h: (h["pref"], h["tree"], h["letter"])); detail["rule"] = "tie: leaf preference / tree order"
    return h["letter"], detail


def run_wisemind(cases, gen, a):
    trees = wm_load_trees(); system, user_tmpl = wm_prompts(); leafmap = json.load(open(a.leaf_map, encoding="utf-8"))
    missing = {f"{k}:{n['name']}" for k, t in trees.items() for n in t["nodes"].values() if not n["children"]} - set(leafmap["leaves"])
    if missing: raise SystemExit(f"leaf map lacks {sorted(missing)}")
    walkers = wm_walk([c["question"] for c in cases], trees, lambda m: gen(m, a.budget_node), system, user_tmpl)
    rows = []
    for i, c in enumerate(cases):
        ws = [w for w in walkers if w["i"] == i]                    # TREE_ORDER
        leaves = {w["tree"]: trees[w["tree"]]["nodes"][w["cur"]]["name"] for w in ws}
        letter, det = wm_native(c, leaves, leafmap)
        det["walk"] = {w["tree"]: [{k: s[k] for k in ("node", "status", "action", "reason", "cut", "raw")} for s in w["steps"]] for w in ws}
        rows.append({"uid": c["uid"], "trace": wm_trace(ws, trees), "cut": any(s["cut"] for w in ws for s in w["steps"]), "native_letter": letter, "native_detail": det})
    return rows


# =============================================================================================================== MAGI PsyCoT
APPX_TITLES = {"Depression Detection Prompt": "depression", "Generalized Anxiety Disorder Detection Prompt": "gad",
               "Social Anxiety Disorder Detection Prompt": "social", "Suicide Detection Prompt": "suicide"}   # suicide: no option of either dataset uses it
APPX_FOR = {"mentalbench": {"Major Depressive Disorder": "depression", "Generalized Anxiety Disorder": "gad", "Social Anxiety Disorder": "social"},
            "lingxidiag": {"F32": "depression", "F41": "gad"}}                                      # LingxiDiag offers no social anxiety option
_STARTS = ("•", "–", "Symptom Manifestation:", "Corresponding Questions:", "Scope of This Symptom:")
_HEADS = {"Input", "Symptom Definitions", "Diagnosis Criteria"}


def magi_load_appendix(path=MAGI_TXT):
    """Appendix D as extracted from the PDF, re-flowed: wrapped lines are re-joined, the five PDF line-break hyphens are removed (manifesta-tions,
    meaning-less, worth-lessness, signifi-cant, func-tioning), page-break blank lines dropped; the words are unchanged. The depression module's own
    'Input' block is dropped: MAGI_HEAD replaces it for every module."""
    mods, cur = {}, None
    for raw in open(path, encoding="utf-8").read().split("\n"):
        s = raw.strip()
        if s in APPX_TITLES: cur = APPX_TITLES[s]; mods[cur] = []; continue
        if cur is None or not s: continue
        new = s.startswith(_STARTS) or s in _HEADS or re.match(r"^\d+\.\s", s)
        L = mods[cur]
        if L and not new and L[-1] not in _HEADS:
            L[-1] = L[-1][:-1] + s if L[-1].endswith("-") else L[-1] + " " + s
        else:
            L.append(s)
    dep = mods["depression"]; mods["depression"] = dep[dep.index("Symptom Definitions"):]
    return {k: "\n".join(("  " + l) if l.startswith("–") else l for l in v) for k, v in mods.items()}


DEPRESSION_NOTES = ('Notes on these criteria: judge symptom 4 like symptoms 5-8 (both of its questions must be answered affirmatively). Mark symptom 10 '
                    '"Yes" if the {src} describes significant distress or impairment, otherwise "No".')   # [A] two points the depression module leaves open
KIND_TITLE = {"symptom": "Symptom", "duration": "Duration", "course": "Course", "impairment": "Impairment", "exclusion": "Exclusion", "onset": "Onset"}
# Extension modules [A] for options without a module in the appendix: same format (symptom definitions, scope, diagnosis criteria), one numbered item
# per criterion of the dataset's checklist (CRITERIA).
# Diagnosis rule = every item "Yes", except where the checklist enumerates alternatives or the symptoms of a count (overrides below).
EXT_RULE_OVERRIDE = {
    "D015": (15, '• Criteria 2-10 (the nine depressive symptoms): at least five must be marked "Yes", including criterion 2 or criterion 3.\n'
                 '• Criteria 1 and 11-15: all must be marked "Yes".'),
    "F42": (3, '• Criterion 1 or criterion 2 must be marked "Yes", and criterion 3 must be marked "Yes".'),
    "F20": (3, '• Criterion 1 or criterion 2 must be marked "Yes", and criterion 3 must be marked "Yes".'),
}


def magi_extension(key, name, criteria, ds):
    src = "text" if ds == "mentalbench" else "dialogue content"
    pos = f'If the {src} affirms this, mark as "Yes". If the {src} denies it, mark as "No". If it is not addressed or the answer is unclear, mark as "Uncertain".'
    neg = f'This is an exclusion: if the {src} describes the excluded condition, mark as "No"; otherwise mark as "Yes".'
    L = ["Symptom Definitions"]
    for i, c in enumerate(criteria, 1):
        txt = (c.get("dsm_requirement") or c["text"]) if ds == "mentalbench" else c["text"]   # exactly the criterion text the criteria-guided prompt baseline shows
        L += [f"{i}. {KIND_TITLE.get(c['kind'], c['kind'].title())}", f"Symptom Manifestation: {txt}", "Scope of This Symptom:",
              f"• Symptom Reasoning Process: {neg if c['kind'] == 'exclusion' else pos}"]
    L.append("Diagnosis Criteria")
    if key in EXT_RULE_OVERRIDE:
        n, rule = EXT_RULE_OVERRIDE[key]; assert len(criteria) == n, (key, len(criteria)); L.append(rule)
    else:
        L.append(f'• Criteria 1-{len(criteria)}: all must be marked "Yes" to diagnose {name}.' if len(criteria) > 1 else f'• Criterion 1 must be marked "Yes" to diagnose {name}.')
    return "\n".join(L)


def magi_option_modules(case, appx, crit, code_of):
    """[(letter, name, module id, module text, notes)] for every option that can be tested; options without a module (LingxiDiag Z71 / Others: no
    criteria in lingxi_checklist.json) are left out."""
    ds = dataset_of(case); out = []
    for L, name in opts(case):
        key = case["option_codes"][L] if ds == "lingxidiag" else code_of.get(name)
        a_id = APPX_FOR[ds].get(key if ds == "lingxidiag" else name)
        if a_id:
            out.append((L, name, f"appendixD:{a_id}", appx[a_id], DEPRESSION_NOTES.format(src="text" if ds == "mentalbench" else "dialogue content") if a_id == "depression" else ""))
        elif key in crit:
            out.append((L, name, f"extension:{key}", magi_extension(key, name, crit[key]["criteria"], ds), ""))
    return out


MAGI_HEAD = {"mentalbench": ("Determine whether the text meets the following diagnostic criteria and strictly follow the reasoning process.", "Text:"),
             "lingxidiag": ("Determine whether the dialogue content meets the following diagnostic criteria and strictly follow the reasoning process.", "Dialogue content:")}
MAGI_READ = {   # [A]
    "mentalbench": ('How to read the text: it is the person\'s own account; no interviewer asked the questions below. Judge each symptom, and answer each of its '
                    'Corresponding Questions, from the text alone: affirmed, denied, or not addressed, quoting the span of the text that answers it. A question the '
                    'text does not address is not answered affirmatively. A symptom marked "Uncertain" counts as not "Yes".'),
    "lingxidiag": ('How to read the dialogue: the questions below were not asked in this dialogue. Judge each symptom, and answer each of its Corresponding '
                   'Questions, from the dialogue content alone: affirmed, denied, or not addressed, quoting the span of the dialogue that answers it. A question '
                   'the dialogue does not address is not answered affirmatively. A symptom marked "Uncertain" counts as not "Yes".')}
MAGI_FORMAT = ('Output format:\n'                                  # [A, from MAGI Fig. 2 / Table 4]
               'A: Symptom Anchoring\n'
               'One line per numbered symptom, starting "<number>. <symptom name>: Yes", "...: No" or "...: Uncertain", followed by the answers to its '
               'questions with the quoted spans. Then a line "Temporal validation:" (are the required time range and frequency met?) and a line '
               '"Exclusion check:" (is there an exclusionary explanation?).\n'
               'B: Syndromal Validation\n'
               'The number of symptoms marked "Yes", whether the core symptoms are present, and the Diagnosis Criteria above applied step by step.\n'
               'C: Evidence Binding\n'
               'Each quoted span -> the symptom it supports.\n'
               'End with exactly one final line: "Diagnosis: Yes" or "Diagnosis: No".')


def magi_messages(case, name, module, notes):
    ds = dataset_of(case); head, label = MAGI_HEAD[ds]
    body = f"{head}\n\n{label}\n{case['question']}\n\n{MAGI_READ[ds]}\n\nDiagnostic criteria for: {name}\n{module}" + (f"\n{notes}" if notes else "") + f"\n\n{MAGI_FORMAT}"
    return [{"role": "user", "content": body}]


def magi_parse(text):
    """'Diagnosis: Yes/No' (the last one; markdown tolerated) and the number of distinct symptoms marked Yes in section A."""
    dx = re.findall(r"(?i)diagnosis\s*\**\s*:\s*\**\s*(yes|no)\b", text)
    sec = re.split(r"(?im)^\W*B\s*:\s*Syndromal", text)[0]
    yes = {m.group(1) for m in re.finditer(r"(?im)^\W*(\d+)\.\s*[^\n:]*?:\W*(yes|no|uncertain)\b", sec) if m.group(2).lower() == "yes"}
    return {"diagnosis": dx[-1].capitalize() if dx else None, "n_yes": len(yes)}


def run_magi(cases, gen, a):
    appx = magi_load_appendix(); ds = dataset_of(cases[0])
    crit_file = json.load(open(a.criteria or CRITERIA[ds], encoding="utf-8")); crit = crit_file.get("disorders") or crit_file.get("categories")
    code_of = {c["options"][c["gold"]]: c["code"] for c in read_jsonl(a.names_from)} if ds == "mentalbench" else {}
    calls = [(i, m) for i, c in enumerate(cases) for m in magi_option_modules(c, appx, crit, code_of)]
    texts, cuts = gen([magi_messages(cases[i], m[1], m[3], m[4]) for i, m in calls], a.budget_magi)
    per = {}
    for (i, m), t, cut in zip(calls, texts, cuts): per.setdefault(i, []).append((m, t, cut))
    rows = []
    for i, c in enumerate(cases):
        res = []
        for (L, name, mid, _, _), t, cut in per.get(i, []):
            res.append({"letter": L, "name": name, "module": mid, "output": t.strip(), "cut": bool(cut), **magi_parse(t)})
        yes = [r for r in res if r["diagnosis"] == "Yes"]
        letter = max(yes, key=lambda r: (r["n_yes"], -[x["letter"] for x in res].index(r["letter"])))["letter"] if yes else None   # most symptoms marked Yes; ties: option order
        det = {"options": [{k: r[k] for k in ("letter", "module", "diagnosis", "n_yes", "cut")} for r in res], "outputs": {r["letter"]: r["output"] for r in res},
               "untested": [L for L, _ in opts(c) if L not in {r["letter"] for r in res}], "rule": "single Yes" if len(yes) == 1 else "most Yes symptoms" if yes else "no Yes"}
        rows.append({"uid": c["uid"], "parts": [(f"{r['letter']}. {r['name']}", r["output"]) for r in res], "cut": any(r["cut"] for r in res),
                     "native_letter": letter, "native_detail": det})
    for r in rows: r["trace"] = magi_trace(r["parts"])
    return rows


def magi_trace(parts):
    return "MAGI PsyCoT detection, one detection prompt per candidate option.\n\n" + "\n\n".join(f"{h}\n{b}" for h, b in parts)


# =============================================================================================================== DSM5AgentFlow
def _fstring_template(js):
    return "".join(v.value if isinstance(v, ast.Constant) else "{" + ast.unparse(v.value) + "}" for v in js.values)


def dsm_templates():
    """Their prompts read VERBATIM (indentation included) from agents/full_conversation_agent.py: the observation summary prompt and its system message,
    the diagnosis prompt, and the RAG system message (FullConversationAgent._summarize_observations / generate_diagnosis)."""
    src = open(os.path.join(DSM_REPO, "agents", "full_conversation_agent.py"), encoding="utf-8").read(); t = ast.parse(src); got = {}
    for node in ast.walk(t):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("summarization_prompt", "diagnosis_prompt"):
            got[node.targets[0].id] = _fstring_template(node.value)
        if isinstance(node, ast.JoinedStr):
            s = _fstring_template(node)
            if s.startswith("Use this additional reference information") and "{' '.join(filtered_content)}" in s: got["rag"] = s   # the new-format branch
    sys_obs = "You are a clinical mental health professional conducting an assessment."
    assert f'"content": "{sys_obs}"' in src
    return {"obs": got["summarization_prompt"], "diag": got["diagnosis_prompt"], "rag": got["rag"], "obs_system": sys_obs}


DSM_WHAT = {"mentalbench": ("a patient's own account of their experiences", "the patient's account", "The patient's account"),
            "lingxidiag": ("a transcript of a doctor-patient interview", "the transcript", "The transcript")}


def dsm_obs_messages(T, case):
    ds = dataset_of(case); what, here, _ = DSM_WHAT[ds]
    p = must_replace(T["obs"], "You are a mental health professional reviewing patient responses to a questionnaire.", f"You are a mental health professional reviewing {what}.", 1, "obs line 1")
    p = must_replace(p, "Here are the patient's responses:\n        {formatted_responses}", f"Here is {here}:\n        \x00TEXT\x00", 1, "obs line 2")
    return [{"role": "system", "content": T["obs_system"]}, {"role": "user", "content": p.replace("\x00TEXT\x00", case["question"])}]


def dsm_diag_messages(T, case, observations, chunks):
    ds = dataset_of(case); _, here, Here = DSM_WHAT[ds]
    p = must_replace(T["diag"], "Based on the questionnaire responses, please provide", f"Based on {here}, please provide", 1, "diag line 1")
    p = must_replace(p, "Questionnaire responses:\n        {self._format_responses()}", f"{Here}:\n        \x00TEXT\x00", 1, "diag text")
    p = must_replace(p, "{observations}", "\x00OBS\x00", 1, "diag observations")
    p = must_replace(p, "indicate this is a provisional impression\n", "indicate this is a provisional impression\n        \n        The diagnosis must be one of the following options:\n"
                     + "".join(f"        {L}. {n}\n" for L, n in opts(case)), 1, "diag options")
    p = must_replace(p, "provide the specific diagnosis or clinical impression\n", "provide the specific diagnosis or clinical impression; choose one of the options above and write its letter and name\n", 1, "diag line")
    p = p.replace("\x00TEXT\x00", case["question"]).replace("\x00OBS\x00", observations)
    msgs = [{"role": "user", "content": p}]
    if chunks: msgs.insert(0, {"role": "system", "content": T["rag"].replace("{' '.join(filtered_content)}", " ".join(chunks))})
    return msgs


class _Doc:
    def __init__(self, content, metadata): self.content, self.metadata = content, metadata


def chunk_document(document, chunk_size=1000, overlap=200):
    """VERBATIM logic of their utils/document_processor.py Chunker.chunk_document (1000 characters, 200 overlap, sentence-end snapping)."""
    content = document.content
    chunks = []
    if len(content) <= chunk_size:
        return [document]
    start = 0
    chunk_id = 0
    while start < len(content):
        end = min(start + chunk_size, len(content))
        if start > 0:
            start = max(0, start - overlap)
        if end < len(content):
            search_zone = content[max(end-100, 0):end]
            sentence_ends = [m.end() + max(end-100, 0) for m in re.finditer(r'[.!?]\s+', search_zone)]
            if sentence_ends:
                end = sentence_ends[-1]
        chunk_metadata = document.metadata.copy()
        chunk_metadata.update({"chunk_id": chunk_id, "chunk_start": start, "chunk_end": end, "is_chunk": True})
        chunks.append(_Doc(content[start:end], chunk_metadata))
        start = end
        chunk_id += 1
    return chunks


def _embedder(device="cpu"):
    from sentence_transformers import SentenceTransformer
    try:                                                             # the cached snapshot only: no silent update of the weights or the remote code
        return SentenceTransformer(EMBED_MODEL, revision=EMBED_REV, trust_remote_code=True, device=device, local_files_only=True)
    except Exception as e:
        print(f"[rag] {EMBED_MODEL}@{EMBED_REV[:8]} not in the cache ({type(e).__name__}); downloading it", flush=True)
        return SentenceTransformer(EMBED_MODEL, revision=EMBED_REV, trust_remote_code=True, device=device)


def dsm_corpus(cache=RAG_CACHE, device="cpu"):
    """Their RAG corpus: every file of datasets/documents (the 21 PDFs; subdirectories are not read), text by PyPDF2 page.extract_text() + '\\n' per page
    (their DocumentProcessor._extract_from_pdf, PyPDF2 3.0.1), chunked by their Chunker, embedded with nomic-embed-text v1.5 without a task prefix.
    Cached once (texts, sources, embeddings, provenance) so every run reads the identical corpus. Files in sorted order (theirs: os.listdir order)."""
    import numpy as np
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        return {"texts": [str(x) for x in z["texts"]], "sources": [str(x) for x in z["sources"]], "emb": z["emb"], "meta": json.loads(str(z["meta"]))}
    import PyPDF2
    ddir = os.path.join(DSM_REPO, "datasets", "documents"); files = sorted(f for f in os.listdir(ddir) if os.path.isfile(os.path.join(ddir, f)))
    texts, sources, filemeta = [], [], []
    for fn in files:
        text = ""
        with open(os.path.join(ddir, fn), "rb") as fh:
            reader = PyPDF2.PdfReader(fh)
            for page in reader.pages: text += page.extract_text() + "\n"
        ch = chunk_document(_Doc(text, {"filename": fn}))
        texts += [c.content for c in ch]; sources += [fn] * len(ch)
        filemeta.append({"file": fn, "sha1": hashlib.sha1(open(os.path.join(ddir, fn), "rb").read()).hexdigest()[:12], "chars": len(text), "chunks": len(ch)})
    m = _embedder(device)
    emb = m.encode(texts, batch_size=16, convert_to_numpy=True, show_progress_bar=False).astype("float32")
    meta = {"embed_model": EMBED_MODEL, "embed_snapshot": EMBED_REV, "embed_code_snapshot": _snapshot("nomic-ai/nomic-bert-2048"), "device": device, "pypdf2": PyPDF2.__version__, "chunk_size": 1000, "overlap": 200,
            "files": filemeta, "n_chunks": len(texts)}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, texts=np.array(texts), sources=np.array(sources), emb=emb, meta=np.array(json.dumps(meta)))
    print(f"[rag] corpus cached: {len(texts)} chunks of {len(files)} files -> {cache}", flush=True)
    return {"texts": texts, "sources": sources, "emb": emb, "meta": meta}


def _snapshot(repo):
    import glob
    hits = glob.glob(os.path.join(os.environ.get("HF_HOME", ""), "hub", "models--" + repo.replace("/", "--"), "snapshots", "*"))
    return os.path.basename(sorted(hits)[-1]) if hits else None


def dsm_retrieve(corpus, query_embs, top_k=5):
    """Their RAGEngine.retrieve(query, top_k=5): vector_store.search(top_k*4 = 20 by cosine, stable descending sort) -> at most one chunk per source file,
    up to top_k. Returns [[(chunk index, score)]] per query."""
    import numpy as np
    E = corpus["emb"].astype("float64"); E = E / np.linalg.norm(E, axis=1, keepdims=True)
    out = []
    for q in query_embs:
        q = np.asarray(q, dtype="float64"); s = E @ (q / np.linalg.norm(q))
        order = np.argsort(-s, kind="stable")[: top_k * 4]; seen, got = set(), []
        for j in order:
            if len(got) >= top_k: break
            src = corpus["sources"][j]
            if src in seen: continue
            seen.add(src); got.append((int(j), float(s[j])))
        out.append(got)
    return out


def dsm_parse(text, case):
    """The letter on the '**Diagnosis:**' line (their batch_evaluator reads r'(?i)diagnosis:?\\s*(.+?)(?:\\n|$)'): option letter first, then the option name."""
    m = re.search(r"\*\*Diagnosis:?\*\*:?[ \t]*(.*)", text) or re.search(r"(?im)^\W*diagnosis\W*:[ \t]*(.*)$", text)
    if not m: return None, {"diagnosis_line": None, "how": None}
    line = m.group(1).strip()
    if not re.sub(r"[\W_]", "", line):                                # heading alone on its line: take the next non-empty line
        rest = [l for l in text[m.end():].split("\n") if l.strip()]; line = rest[0].strip() if rest else ""
    s = re.sub(r"</?(?:med|sym|quote)>|\*", "", line).strip(); letters = [L for L, _ in opts(case)]
    for pat in (r"^\W*(?:[Oo]ption\s+)?[\(（]?([A-L])\s*[\.\):）．：、]", r"\b[Oo]ption\s+([A-L])\b"):     # capital letters only ('e.g.' is not E)
        x = re.search(pat, s)
        if x and x.group(1) in letters: return x.group(1), {"diagnosis_line": line, "how": "letter"}
    x = re.match(r"^\W*([A-L])\s+(.*)", s)
    if x and x.group(1) in letters and x.group(2).lower().startswith(case["options"][x.group(1)].lower()[:12]): return x.group(1), {"diagnosis_line": line, "how": "letter"}
    found = sorted((s.lower().find(n.lower()), -len(n), L) for L, n in opts(case) if n.lower() in s.lower())
    if found: return found[0][2], {"diagnosis_line": line, "how": "name"}
    return None, {"diagnosis_line": line, "how": None}


def run_dsm5agentflow(cases, gen, a):
    T = dsm_templates(); corpus = dsm_corpus(a.rag_cache)
    obs, cut1 = gen([dsm_obs_messages(T, c) for c in cases], a.budget_obs)
    queries = [f"mental health diagnosis for patient with symptoms: {o}" for o in obs]      # their rag_query
    hits = rag_hits(corpus, queries, a.out + ".rag.jsonl")
    chunks = [[corpus["texts"][j] for j, _ in h] for h in hits]
    diag, cut2 = gen([dsm_diag_messages(T, c, o, ch) for c, o, ch in zip(cases, obs, chunks)], a.budget_diag)
    rows = []
    for c, o, h, d, k1, k2 in zip(cases, obs, hits, diag, cut1, cut2):
        letter, det = dsm_parse(d, c)
        det.update({"observations": o, "retrieved": [(corpus["sources"][j], round(s, 4)) for j, s in h], "assessment": d, "cut_obs": bool(k1), "cut_diag": bool(k2)})
        rows.append({"uid": c["uid"], "trace": d.strip(), "cut": bool(k1 or k2), "native_letter": letter, "native_detail": det})
    return rows


def rag_hits(corpus, queries, ckpt):
    """Query embeddings on CPU (the GPU holds the reader), one per unique query, checkpointed like generate_ckpt (key = sha1 of the query)."""
    done = {r["key"]: r["hits"] for r in read_jsonl_tolerant(ckpt)} if os.path.exists(ckpt) else {}
    keys = [hashlib.sha1(q.encode("utf-8")).hexdigest() for q in queries]; todo = list(dict.fromkeys((k, q) for k, q in zip(keys, queries) if k not in done))
    if todo:
        m = _embedder("cpu")
        for i in range(0, len(todo), 256):
            part = todo[i:i + 256]; res = dsm_retrieve(corpus, m.encode([q for _, q in part], batch_size=16, convert_to_numpy=True, show_progress_bar=False))
            with open(ckpt, "a", encoding="utf-8") as f:
                for (k, _), h in zip(part, res): done[k] = h; f.write(json.dumps({"key": k, "hits": h}) + "\n")
            print(f"[rag] {min(i + 256, len(todo))}/{len(todo)} queries embedded", flush=True)
    return [[tuple(x) for x in done[k]] for k in keys]


# =============================================================================================================== read-out fit
def readout_builder(tok, model_key, ds):
    """The read-out prompt exactly as the existing read-out script builds it (for its length only)."""
    if ds == "mentalbench":
        import score_mcq as sm
        return lambda case, th: sm.build_prompt(tok, case, {"thinking": th}, "think", model_key)
    import score_mcq_zh as sz
    return lambda case, th: sz.build_prompt(tok, model_key, case, {"thinking": th}, "think_single", False)


def fit_readout(rows, cases, tok, model_key, limit):
    """The read-out context is capped at `limit` tokens; MAGI traces are truncated oldest first (option order: the first option's output loses its
    beginning first, then the next ...). Other methods are only measured (flag readout_over_limit)."""
    ds = dataset_of(cases[0]); build = readout_builder(tok, model_key, ds); ntok = lambda s: len(tok(s, add_special_tokens=False).input_ids)
    for r, c in zip(rows, cases):
        n = ntok(build(c, wrap_trace(model_key, r["trace"])))
        r["native_detail"]["readout_tokens"] = n; r["native_detail"]["readout_truncated_tokens"] = 0
        if n <= limit: continue
        if "parts" not in r: r["native_detail"]["readout_over_limit"] = True; continue
        parts = [list(p) for p in r["parts"]]; cut_total = 0; i = 0
        while n > limit and i < len(parts):
            excess = n - limit + 32
            ids = tok(parts[i][1], add_special_tokens=False).input_ids
            if len(ids) > excess + 16:
                parts[i][1] = "[... beginning truncated ...] " + tok.decode(ids[excess + 16:]); cut_total += excess + 16
            else:
                parts[i][1] = "[... truncated ...]"; cut_total += len(ids); i += 1
            r["trace"] = magi_trace(parts); n = ntok(build(c, wrap_trace(model_key, r["trace"])))
        r["native_detail"].update(readout_tokens=n, readout_truncated_tokens=cut_total, readout_truncated_options=[p[0] for p in parts if p[1].startswith("[... ")])


# =============================================================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", required=True, choices=["wisemind", "magi", "dsm5agentflow"]); ap.add_argument("--model", required=True)
    ap.add_argument("--cases", required=True, help="lettered case file(s), comma-separated (the files the Reasoning baseline reads); one dataset per run")
    ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--budget-node", type=int, default=BUDGET["wisemind"]); ap.add_argument("--budget-magi", type=int, default=BUDGET["magi"])
    ap.add_argument("--budget-obs", type=int, default=BUDGET["dsm5_obs"]); ap.add_argument("--budget-diag", type=int, default=BUDGET["dsm5_diag"])
    ap.add_argument("--readout-max-tokens", type=int, default=READOUT_MAX)
    ap.add_argument("--leaf-map", default=os.path.join(HERE, "wisemind_leaf_map.json"))
    ap.add_argument("--criteria", default="", help="MAGI extension criteria (default: the checklist of the dataset, dsm5_checklist.json / lingxi_checklist.json)"); ap.add_argument("--names-from", default=NAMES_FROM)
    ap.add_argument("--rag-cache", default=RAG_CACHE)
    a = ap.parse_args()
    cases = [c for f in a.cases.split(",") for c in read_jsonl(f)][: a.limit or None]
    ds = {dataset_of(c) for c in cases}; assert len(ds) == 1, f"one dataset per run, got {ds}"; ds = ds.pop()
    assert len({c["uid"] for c in cases}) == len(cases), "duplicate uids"
    if a.method == "dsm5agentflow": dsm_corpus(a.rag_cache)        # build the corpus cache on CPU BEFORE the reader takes the card
    ck = a.out + ".ckpt.jsonl"; gen = Generator(a.model, ck, a.max_model_len)
    rows = {"wisemind": run_wisemind, "magi": run_magi, "dsm5agentflow": run_dsm5agentflow}[a.method](cases, gen, a)
    fit_readout(rows, cases, gen.tok, a.model, a.readout_max_tokens)
    out = [{"uid": r["uid"], "thinking": wrap_trace(a.model, r["trace"]), "thinking_cut": r["cut"], "native_letter": r["native_letter"],
            "native_detail": r["native_detail"]} for r in rows]
    write_jsonl(a.out, out)
    for f in (ck, a.out + ".rag.jsonl"):
        if os.path.exists(f): os.remove(f)
    gold_ok = lambda c, L: L is not None and L in (c.get("gold_letters") or [c["gold"]])
    stats = {"n": len(out), "cut": sum(r["thinking_cut"] for r in out), "native_answered": sum(r["native_letter"] is not None for r in out),
             "native_correct": sum(gold_ok(c, r["native_letter"]) for c, r in zip(cases, out)),
             "readout_truncated": sum(r["native_detail"].get("readout_truncated_tokens", 0) > 0 for r in out),
             "readout_over_limit": sum(bool(r["native_detail"].get("readout_over_limit")) for r in out),
             "max_readout_tokens": max(r["native_detail"]["readout_tokens"] for r in out)}
    if a.method == "wisemind":
        from collections import Counter
        stats["node_status"] = dict(Counter(s["status"] for r in out for w in r["native_detail"]["walk"].values() for s in w))
    if a.method == "magi":
        stats["option_parse_failures"] = sum(o["diagnosis"] is None for r in out for o in r["native_detail"]["options"])
    if a.method == "dsm5agentflow":
        stats["diagnosis_parse"] = {str(k): sum(r["native_detail"]["how"] == k for r in out) for k in ("letter", "name", None)}
    extra = {"stats": stats, "dataset": ds, "seed": SEED, "budgets": {"node": a.budget_node, "magi": a.budget_magi, "obs": a.budget_obs, "diag": a.budget_diag}}
    if a.method == "wisemind": extra["text_edits"] = [e["id"] for e in WM_TEXT_EDITS]
    if a.method == "dsm5agentflow": extra["rag"] = {k: v for k, v in dsm_corpus(a.rag_cache)["meta"].items() if k != "files"}
    write_manifest(os.path.dirname(a.out), f"named_baselines:{a.method}:{os.path.basename(a.out)}", vars(a), model=gen.path, extra=extra)
    print(f"named_baselines method={a.method} model={a.model} dataset={ds} " + json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
