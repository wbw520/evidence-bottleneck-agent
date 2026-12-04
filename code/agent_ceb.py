"""Evidence-Bottleneck Agent (EBA; named ceb in file and option names): the note pipeline. It turns an account into the evidence record
(notes, temporal relations, criterion marks) from which the decision is read out; the decision does not see the account.

Step 1  NOTES               the account is turned into typed notes (symptoms and behaviours / TIME COURSE / impact / denied or ruled out /
                            context). With --extract local (default) there is one call per sentence and the quote of a note IS its
                            sentence: a note is grounded by construction, and an edit of the account can change only the notes of the
                            sentence it touches and of the sentence after it. The extraction instruction keeps diagnoses and labels
                            (offered by the speaker or by others), intensity of wording, greetings and small talk out of the notes; a
                            diagnosis-name script drops notes that name a diagnosis as well, unless --no-label-script is given. A missing
                            onset / duration is written down as NOT STATED.
Step 2  TEMPORAL RELATIONS  (--timeline) one call per account derives time relations from the symptom and time notes; the script keeps a
                            relation only if it cites existing notes.
Step 3  CRITERIA CHECK      knowledge-guided verification (after WiseMind's DSM-guided reasoning, doi:10.1038/s41746-026-02559-9): for
                            each candidate diagnosis the script supplies the required criteria from the checklist (dsm5_checklist.json);
                            the model marks each criterion MET [note numbers] / CONTRADICTED [..] / NOT STATED; the SCRIPT tallies the
                            marks per candidate, time criteria separately.
The decision is a separate step: think_ceb.py generates its reasoning over the record, score_ceb.py reads out the option probabilities
(with the notes-only prompt of score_mcq.py, mode agentB), and differential_ceb.py + override_diff.py apply the differential rule.

The MentalBench runs of the paper use
  python code/agent_ceb.py --model M --cases cases.jsonl --out notes.jsonl --extract local --check-hints --timeline --no-label-script --extract-prompt v3df
The other options select variants of the steps: --extract global (one call for the whole account; quotes are verified against the account),
--flat (one untyped fact list), --no-checklist (criteria recalled by the model), --no-filter (labels and wording are not filtered, quotes
not verified), --lay-filter, --evidence-filter with --filter-* (a filter of the notes played by a model), --count, --consistency and
--rationale (additions to the check), --think (native thinking in the component calls), --open (open-ended candidate set), --backend api
(component calls through the OpenAI API) and --reparse (marks recomputed from stored outputs).
One model plays all roles. Greedy decoding. Every component call is memoised by its prompt (--memo).
Input: a cases file (uid, question, options) and --names-from, a cases file that maps every diagnosis name to its disorder code.
Output rows: {uid, facts, check, marks, symbolic, criteria, diagnostics, truncated, raw outputs, token log-probs, ...}.
"""
import argparse, collections, hashlib, json, math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import THINK_END, token_logprobs, LETTERS, MULTI_GPU, OUT_ROOT, read_jsonl, resolve_model, write_jsonl, write_manifest, chat_prompt

SECTIONS = ["SYMPTOMS AND BEHAVIOURS", "TIME COURSE", "IMPACT", "DENIED OR RULED OUT", "CONTEXT"]
DERIVED = "DERIVED TIME RELATIONS"      # optional sixth section (--timeline): relations the script accepted from the chronology step, each citing its source items
EXTRACT = ("Below is a first-person account given to a clinician. Extract the CLINICAL EVIDENCE it contains into the five sections below. Every "
           "item is one line: a short neutral statement, then the exact words of the account it rests on, in double quotes.\n"
           "SYMPTOMS AND BEHAVIOURS: what the person experiences, does or thinks\n"
           "TIME COURSE: onset, duration, frequency and the order of events (e.g. that one kind of symptom went on after another had stopped). "
           "If the account gives no onset or duration, write the single item:  - NOT STATED\n"
           "IMPACT: consequences for work, relationships and daily life\n"
           "DENIED OR RULED OUT: what the speaker explicitly says is absent or is not the cause (other symptoms, substances, medical causes)\n"
           "CONTEXT: events that came before the problems (loss, trauma, other stressors) and measurements (weight, BMI)\n"
           "{filter}"
           "Format of every item:   - <statement> | \"<exact words from the account>\"\nOutput only the five section headings with their items.\n\nAccount:\n")
FILTER = ("Do NOT record: any diagnosis or label suggested by the speaker or by other people ('I think I have ...', 'a friend said it sounds "
          "like ...'); how strongly something is worded; greetings, thanks and small talk. Do not interpret, do not rate severity beyond what is "
          "stated, and do not name a diagnosis yourself.\n")
EXTRACT_LOCAL = ("You read ONE sentence of a first-person account given to a clinician (the sentence before it is shown only so that you can resolve words like 'it' or "
                 "'that'). Write down the CLINICAL EVIDENCE that the TARGET sentence itself states, one item per line:\n"
                 "  <SECTION> | <short neutral statement>\n"
                 "SECTION is one of: SYMPTOM (what the person experiences, does or thinks) · TIME (onset, duration, frequency, order of events) · IMPACT (consequences for "
                 "work, relationships, daily life) · DENIED (what the speaker says is absent or is not the cause) · CONTEXT (events before the problems; measurements).\n"
                 "{filter}If the target sentence states no clinical evidence, output exactly: NONE\nOutput only the item lines (or NONE).\n\n"
                 "Sentence before (context only, do not extract from it): {prev}\nTARGET sentence: {target}")
# Extraction prompt v3 (--extract-prompt v3...): with the v1 wording, CONTEXT works as a catch-all for an irrelevant sentence (how the speaker
# got to the clinic) and small talk is recorded as behaviour. CONTEXT is narrowed to the definition of the Chinese pipeline (events before the
# problems, past episodes and treatment, family history, measurements) and everyday details unrelated to health are named as not to be recorded.
FILTER_V3 = FILTER.replace("greetings, thanks and small talk.", "greetings, thanks and small talk, and everyday details that say nothing about the "
                           "person's health (how they got here, traffic, weather, appointments).")
EXTRACT_LOCAL_V3 = EXTRACT_LOCAL.replace("CONTEXT (events before the problems; measurements).",
                                         "CONTEXT (events before the problems that may bear on them, earlier episodes and treatment, family history, measurements).")
# --extract-prompt modifier d (v1d / v3d): a diagnosis the speaker says they do NOT have is a label too. Without the diagnosis-name script,
# a denial such as "I don't think I have depression" is written down as a DENIED note and carries the label into the notes.
DENY = ("any diagnosis or label suggested by the speaker or by other people ('I think I have ...', 'a friend said it sounds like ...')",
        "any diagnosis or label suggested by the speaker or by other people ('I think I have ...', 'a friend said it sounds like ...'), also "
        "one the speaker says they do NOT have ('I don't think I have depression')")
# modifier f (v1df / v3df): how often and how much a symptom occurs stays in the note of that symptom. Criteria such as those of the PHQ-8
# turn on frequency, and a symptom note without it reads the same for a rare and for a daily symptom.
FREQ_LINE = ("When the target sentence says how often or how much a symptom occurs ('most nights', 'every day', 'a couple of times', 'a "
             "little'), keep that in the statement of that symptom instead of writing it as a separate item.\n")
LOCAL_SECTION = {"SYMPTOM": "SYMPTOMS AND BEHAVIOURS", "SYMPTOMS": "SYMPTOMS AND BEHAVIOURS", "TIME": "TIME COURSE", "IMPACT": "IMPACT", "DENIED": "DENIED OR RULED OUT", "CONTEXT": "CONTEXT"}
EXTRACT_FLAT = ("Below is a first-person account. List the CLINICAL FACTS it contains as short neutral bullet points: symptoms, behaviours, thoughts, "
                "durations, frequencies, onset, consequences for daily life, and anything that is explicitly denied or ruled out. One fact per line, "
                "starting with '- '. Report what is stated, in plain neutral wording; do not interpret, do not name any diagnosis. Output only the list.\n\nAccount:\n")
CHECK = ("You verify ONE candidate diagnosis against the evidence extracted from a patient's account (numbered items). Below are the criteria that "
         "DSM-5 REQUIRES for this diagnosis. For EVERY criterion decide: MET (give the numbers of the evidence items that show it), CONTRADICTED "
         "(give the items that show the opposite) or NOT STATED (the evidence says nothing about it). Use ONLY the evidence items and do not assume "
         "anything that is not there. A time criterion (duration, onset, course) is MET only if an item of the TIME COURSE section shows it. You are "
         "not asked whether the diagnosis is right - only to check its criteria one by one.\n"
         "Use exactly this layout, one line per criterion, nothing else:\n- <criterion id>: MET [3, 7]   or   CONTRADICTED [2]   or   NOT STATED{why}\n\n"
         "Evidence:\n{facts}\n\nCandidate: {name}\nRequired criteria:\n{crit}")
CHECK_FREE = ("Below are clinical facts extracted from a patient's account, and four candidate DSM-5 diagnoses. For EACH candidate, list its core "
              "DSM-5 criteria (required symptoms, duration, onset, exclusions) and mark every criterion as MET, NOT MET or NO INFORMATION, citing "
              "only the extracted facts. Use exactly this layout for each candidate:\n<letter>. <diagnosis>\n- <criterion>: MET | NOT MET | NO "
              "INFORMATION (<fact or 'none'>)\nDo not state a final diagnosis.\n\nExtracted facts:\n{facts}\n\nCandidates:\n{cands}")
CHECK_HINTS = ("\nRules for particular kinds of criteria:\n"
               "- A criterion that requires the ABSENCE of a symptom domain, or a symptom count BELOW a threshold ('not hyperactive', 'below threshold', 'no compensatory "
               "behaviour', 'never manic'): MET if the account explicitly denies the domain OR the evidence shows clearly fewer than the threshold (a few isolated features "
               "are below threshold); CONTRADICTED only if the evidence shows the domain clearly present - for a symptom count, five or more DISTINCT symptoms (count them; "
               "several items about the same behaviour are one symptom); otherwise NOT STATED.\n"
               "- Duration and onset criteria are MET only from items of the TIME COURSE or DERIVED TIME RELATIONS sections. A course criterion about the ORDER or "
               "overlap of symptoms (one kind present while another was absent, symptoms persisting after others stopped) may be established by COMPARING onset and "
               "duration statements (e.g. one symptom since 11 months, another since 10 months = the first was present about a month without the second): cite the items "
               "compared. A course criterion about functioning or about settings may be shown by items of any section.\n")
TIMELINE = ("Below are the SYMPTOM and TIME COURSE items extracted from a patient's account (numbered). Build the chronology: for each symptom or group of symptoms with a "
            "stated onset, duration or end, write ONE line with the time relation that follows from the items, and the numbers of the items it rests on. Include, when "
            "the items allow it: which symptom kind began first and by how long; whether one kind of symptom was present during a period in which another was absent "
            "(e.g. psychotic symptoms before the mood symptoms began, or after they lifted), and for how long; how long each kind has lasted in total; whether symptoms "
            "were continuous or came in episodes, and the longest symptom-free gap. Use ONLY the items; do not guess; write approximate figures as stated ('about a "
            "month'). If nothing can be derived, output exactly: NONE\nFormat of every line:   - <time relation> | [item numbers]\n\nItems:\n{items}")
COUNT = ("Below is the evidence extracted from a patient's account (numbered items) and ONE DSM-5 criterion that requires a NUMBER of symptoms. List every DISTINCT "
         "symptom of this criterion that the evidence shows, one per line, with the numbers of the items that show it. Several items about the same behaviour are ONE "
         "symptom; do not list a symptom twice; do not list anything the evidence does not show. If the evidence shows none, output exactly: NONE\n"
         "Format of every line:   - <symptom> | [item numbers]\n\nEvidence:\n{facts}\n\nCriterion ({name}): {crit}")
COUNT_THRESHOLD = {"5plus": 5, "3of7": 3, "two_of_five": 2, "three_of_six": 3, "two_of_six": 2, "nine_symptoms": 9, "three_of_five": 3}
WHY = " - <one short clause saying which evidence decides it>"      # --rationale: the verifier explains each mark in its own words (parsed and stored as 'why', never used downstream)
RULE = ("How to read the check: a candidate with a CONTRADICTED required criterion is ruled out; among the others the diagnosis is the candidate "
        "whose required criteria are met most completely; a required time criterion that is NOT STATED counts against a candidate.")
LABEL = re.compile(r"adhd|attention[- ]deficit|delusional disorder|schizophreni|schizoaffective|bipolar|generali[sz]ed anxiety|\bgad\b|phobi[ac]|major depress|"
                   r"depressive disorder|\bmdd\b|dysthymi|obsessive[- ]compulsive|\bocd\b|body dysmorphi|\bbdd\b|post-?traumatic|\bptsd\b|acute stress disorder|"
                   r"adjustment disorder|anorexi|bulimi|binge[- ]eating disorder", re.I)
# lay names are labels only in a self-labelling context ("I think I have depression", "it sounds like anxiety"); as bare words they can be symptom evidence ("feel depressed")
LAY_LABEL = re.compile(r"\b(diagnos\w*|think|thinks|thought|believe|believes|suspect|suspects|sounds like|looks like|might be|could be|must be|probably|self-diagnos\w*|label\w*|"
                       r"call\w*|says?|said|told|read|looked up|wonder\w*|convinced)\b[^.]{0,60}\b(depression|anxiety|psychosis|manic depression|eating disorder|binge[- ]eating|acute stress|dysmorphia)\b", re.I)
LAY_ON = [False]                                   # set by --lay-filter; is_label always checks the formal names
is_label = lambda t: bool(LABEL.search(t) or (LAY_ON[0] and LAY_LABEL.search(t)))
SCRIPT_ON = [True]                                   # --no-label-script: the diagnosis-name script is off, the extraction instruction alone keeps labels out
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[‘’]", "'", re.sub(r"[“”\"]", "", s.lower()))).strip(" .,;:!?-…")

# ---- --evidence-filter: a general EVIDENCE FILTER played by a model, after the extraction and before the timeline and the check. It keeps a
# note only as a clinical fact in neutral wording and drops diagnoses or labels (whoever names them), other people's opinions, notes that
# carry only intensity or evaluation, and unrelated content. The diagnosis-name script filter (is_label) runs again on the rewritten notes.
# Used with --no-quotes: the check and the decision read the filtered statements only (the source sentences stay stored).
EVIDENCE_FILTER = (
    "You audit notes that were extracted from a person's account of their mental health. Each note shows its section and the sentence it comes "
    "from. Keep a note only if it records a clinical FACT about the person: a symptom, behaviour or thought; when it started, how long or how "
    "often; its consequences for work, relationships or daily life; something the person says is absent; an earlier event or a measurement.\n"
    "DROP a note that records (a) a diagnosis or a label for the person's condition, whoever names it (the person, a relative, a friend, a "
    "website); (b) someone else's opinion or explanation of the problem; (c) only how strongly the person feels or how they judge their "
    "experience - intensity, exclamations, evaluative or figurative words such as awful, unbearable, a nightmare - and NO fact at all; (d) "
    "anything unrelated to the person's mental state. A note that mixes a fact with intensity or evaluation (for example 'feels really terribly "
    "low, it is a nightmare') is KEPT: remove the intensity and the evaluation and keep the fact ('feels low').\n"
    "A note you KEEP whose statement is already neutral is answered with KEEP alone. Only when a kept statement contains intensity or "
    "evaluative words (very, really, so, terribly, awful, unbearable, nightmare, ...) rewrite it in neutral clinical wording: remove those "
    "words but keep every fact exactly, including frequencies, durations, amounts and stated consequences (for example 'most nights', 'for "
    "six weeks', 'missed work three times'). Write a rewritten statement in the language of the notes. Do not add anything and do not name "
    "a diagnosis.\n"
    "Answer with exactly one line per note, in the given order:\n<number>. KEEP\n<number>. KEEP | <neutral statement>   (only for a rewritten "
    "note)\n<number>. DROP | <a, b, c or d>\n\nNotes:\n{notes}")
# Unchanged notes are answered with KEEP alone (a filter that rewrites EVERY kept note gives very long answers), and Chinese notes have their
# own language line (they are otherwise answered in English).
EVIDENCE_FILTER_ZH = EVIDENCE_FILTER.replace("Write a rewritten statement in the language of the notes.",
                                             "The notes are in Chinese: write a rewritten statement in Chinese (简体中文), never in English.")
# --filter-mode note: ONE note per call, with its source sentence. On a whole list (a dialogue can have more than a hundred notes) a small
# filter model drops symptom notes, moves facts between notes and invents content; per note it cannot. A shortened statement is accepted only
# if it is the original statement with words DELETED (verified by the script); otherwise the original statement stays.
EVIDENCE_FILTER_NOTE_R1 = (
    "You audit ONE note extracted from a person's account of their mental health; it is shown with the sentence it comes from. Keep the note "
    "if it records a clinical FACT about the person: a symptom, feeling, behaviour or thought; when it started, how long or how often; its "
    "consequences for work, relationships or daily life; something the person says is absent; an earlier event, a treatment or a measurement.\n"
    "DROP it only if it records (a) a diagnosis or a label for the person's condition, whoever names it (the person, a relative, a friend, a "
    "website); (b) someone else's opinion or explanation of the problem; (c) only how strongly the person feels or how they judge their "
    "experience - intensity, exclamations, evaluative or figurative words such as awful, unbearable, a nightmare - and NO fact at all; (d) "
    "something unrelated to the person's health and life.\n"
    "Symptom and feeling words (low, sad, anxious, irritable, tired, can't sleep ...) are facts, never intensity. A note that mixes a fact "
    "with intensity or evaluation is KEPT; if its statement contains intensity or evaluative words (very, really, so, extremely, terribly, "
    "awful, unbearable, nightmare ...), give the statement with ONLY those words deleted - every other word copied exactly, nothing added.{lang}\n"
    "Answer with exactly one line and nothing else:\nKEEP\nKEEP | <the statement with only the intensity and evaluative words deleted>\n"
    "DROP | <a, b, c or d>\n\nNote: ({section}) {statement}\nSentence: \"{quote}\"")
# EVIDENCE_FILTER_NOTE_R1 above is the wider form of the per-note prompt and is not used. With categories (b) other people's opinions and
# (d) unrelated, a filter also drops symptoms that others observed, age, family history, time expressions and impact notes, and shortens
# notes by copying the source sentence. The prompt below is narrowed to what the filter is for: labels and statements of pure affect;
# everything else stays.
EVIDENCE_FILTER_NOTE = (
    "You audit ONE note extracted from a person's account of their mental health; it is shown with the sentence it comes from. A clinician "
    "will decide the diagnosis from the notes alone. Remove only two kinds of note:\n"
    "(a) a diagnosis or a label for the person's condition, whoever names it (the person, a relative, a friend, a doctor, a website) - for "
    "example 'thinks she has depression', 'a friend says it sounds like ADHD';\n"
    "(c) a statement that says ONLY how strongly the person feels or how they judge their experience - intensity, exclamations, evaluative or "
    "figurative words such as awful, unbearable, a nightmare - and NO fact (for example 'can't stand it any more', 'it is unbearable', 'it "
    "has been a nightmare'). A feeling with a content is a fact and stays ('feels low', 'tired of living', 'embarrassed about forgetting "
    "things', 'afraid people laugh at her').\n"
    "Every other note is KEPT, including facts that other people reported or observed, age, job, family, history, treatment and every time "
    "expression. If a kept statement contains intensity or evaluative words (very, really, so, extremely, terribly, awful, unbearable, "
    "nightmare ...), shorten THE NOTE'S STATEMENT by deleting only those words - never copy the sentence; every other word of the statement "
    "stays as it is and nothing is added. Symptom and feeling words (low, sad, anxious, irritable, tired, can't sleep ...) are facts: never "
    "delete them.{lang}\n"
    "Answer with exactly one line and nothing else:\nKEEP\nKEEP | <the note's statement with only the intensity and evaluative words "
    "deleted>\nDROP | a\nDROP | c\n\nNote: ({section}) {statement}\nSentence: \"{quote}\"")
NOTE_LANG = {"en": "", "zh": " The note is in Chinese: the shortened statement is Chinese too (delete characters only)."}
_PUNCT = set("，,。．.！!？?；;：:、…—-～~“”\"'‘’（）() \t")


# what a shortening may delete: a pure deletion can still remove content (e.g. the verb of a statement), so only these words / pieces may go
INTENSITY_EN = set("""very really so extremely incredibly absolutely completely totally utterly truly deeply terribly awfully horribly genuinely such
 literally quite too just honestly seriously badly hugely massively insanely super pretty way much awful terrible horrible unbearable unbearably
 nightmare nightmarish hell hellish torture brutal brutally horrendous crushing devastating dreadful dreadfully miserable miserably a an the it's
 it is was been has like total absolute complete utter real""".split())
INTENSITY_ZH = ["非常", "特别", "真的", "实在", "简直", "极其", "十分", "格外", "超级", "完全", "彻底", "无比", "相当", "太", "很", "好", "真", "挺", "超",
                "极", "老", "可", "噩梦", "地狱", "折磨", "受罪", "活受罪", "要命", "可怕", "糟糕", "糟透", "唉", "哎", "天哪", "天啊", "说真的", "说实话",
                "了", "的", "得", "地", "啊", "呀", "一样", "似的", "像", "跟", "是", "都", "么", "这", "那"]


def deletion_only(new, old, lang):
    """True if `new` is `old` with only intensity / evaluative words deleted (English words; Chinese characters, the deleted residue made
    of the INTENSITY_ZH pieces) - nothing added, nothing replaced, order kept."""
    if lang == "zh": a, b = [c for c in old if c not in _PUNCT], [c for c in new if c not in _PUNCT]
    else: a, b = re.findall(r"[a-z0-9']+", old.lower()), re.findall(r"[a-z0-9']+", new.lower())
    if not b or len(b) >= len(a): return False
    gone, j = [], 0
    for w in a:                                           # greedy alignment: b must be a subsequence of a; collect what was deleted
        if j < len(b) and w == b[j]: j += 1
        else: gone.append(w)
    if j < len(b): return False
    if lang == "en": return all(w in INTENSITY_EN for w in gone)
    rest = "".join(gone)
    for piece in sorted(INTENSITY_ZH, key=len, reverse=True): rest = rest.replace(piece, "")
    return rest == ""


def note_filter_prompt(x, lang, section_name=None):
    return EVIDENCE_FILTER_NOTE.format(lang=NOTE_LANG[lang], section=section_name or x["section"], statement=x["statement"], quote=x.get("quote", ""))


def apply_note_filter(dg, answers, is_label_fn, sections, time_section, lang):
    """--filter-mode note: per-note answers {n: text} applied to the items (KEEP / KEEP | shortened statement / DROP | category); a shortened statement that
    is not a pure deletion is not used (the original stays, counted); the diagnosis-name filter runs on every statement that stays."""
    kept, cnt = [], collections.Counter()
    for x in dg["items"]:
        m = re.match(r"\s*\**\s*(KEEP|DROP)\b\**\s*[|｜:：\-]?\s*(.*)$", (answers.get(x["n"]) or "").strip().splitlines()[0] if (answers.get(x["n"]) or "").strip() else "", re.I)
        if not m: cnt["unparsed_kept"] += 1; new = x["statement"]
        elif m.group(1).upper() == "DROP": cnt["drop_" + (m.group(2)[:1].lower() if m.group(2)[:1].lower() in "abcd" else "other")] += 1; continue
        else:
            s = m.group(2).strip().strip('"“”')
            if not s or s == x["statement"]: new = x["statement"]; cnt["keep"] += 1
            elif deletion_only(s, x["statement"], lang): new = s; cnt["keep_shortened"] += 1
            else: new = x["statement"]; cnt["keep_rewrite_rejected"] += 1
        if is_label_fn(new): cnt["drop_label_script"] += 1; continue
        kept.append(dict(x, statement=new, orig_statement=x["statement"]))
    order = {s_: i for i, s_ in enumerate(sections)}
    kept.sort(key=lambda x: (order.get(x["section"], 99), x["n"]))
    for k, x in enumerate(kept, 1): x["n"] = k
    dg["evidence_filter"] = dict(cnt); dg["items_before_filter"] = dg["items"]; dg["items"] = kept; dg["n_items"] = len(kept)
    dg["time_not_stated"] = not any(x["section"] == time_section for x in kept)
    return dg


def filter_notes_text(items):
    short = {"SYMPTOMS AND BEHAVIOURS": "SYMPTOM", "TIME COURSE": "TIME", "IMPACT": "IMPACT", "DENIED OR RULED OUT": "DENIED", "CONTEXT": "CONTEXT"}
    return "\n".join(f'{x["n"]}. ({short.get(x["section"], x["section"])}) {x["statement"]}   [sentence: "{x["quote"]}"]' for x in items)


def apply_evidence_filter(out, dg):
    """Parse the filter's answer into the items: KEEP -> the neutral statement (the original statement if the line is empty); DROP -> removed;
    a note the answer does not mention is kept unchanged (counted). The diagnosis-name filter runs on every statement that stays. Items are
    renumbered; the original statement is kept as 'orig_statement'."""
    dec = {}
    for line in (out or "").splitlines():
        m = re.match(r"\s*\[?(\d+)\]?[.):]?\s*\**\s*(KEEP|DROP)\b\**\s*[|:\-]?\s*(.*)$", line.strip(), re.I)
        if m: dec[int(m.group(1))] = (m.group(2).upper(), m.group(3).strip().strip('"'))
    kept, cnt = [], collections.Counter()
    for x in dg["items"]:
        d = dec.get(x["n"])
        if d is None: cnt["unparsed_kept"] += 1; new = x["statement"]
        elif d[0] == "DROP": cnt["drop_" + (d[1][:1].lower() if d[1][:1].lower() in "abcd" else "other")] += 1; continue
        else: new = d[1] or x["statement"]; cnt["keep"] += 1
        if is_label(new): cnt["drop_label_script"] += 1; continue
        kept.append(dict(x, statement=new, orig_statement=x["statement"]))
    order = {s: i for i, s in enumerate(SECTIONS)}
    kept.sort(key=lambda x: (order.get(x["section"], 99), x["n"]))
    for k, x in enumerate(kept, 1): x["n"] = k
    dg["evidence_filter"] = dict(cnt); dg["items_before_filter"] = dg["items"]; dg["items"] = kept; dg["n_items"] = len(kept)
    if not any(x["section"] == "TIME COURSE" for x in kept): dg["time_not_stated"] = True
    return dg


def remote_run(texts, endpoint, model, max_tokens, memo_path):
    """Chat completions at an OpenAI-compatible endpoint (vLLM serve): temperature 0, thinking off. Memoised in <memo stem>.filter.jsonl by
    sha1(model | max tokens | prompt); returns [(text, truncated, None)] like run(). `endpoint` may list several replicas of the same server
    (same model, dtype and seed; comma-separated): the prompts are dealt round-robin, a failed call is retried on the next replica."""
    import concurrent.futures, time, urllib.request
    path = os.path.splitext(memo_path)[0] + ".filter.jsonl"; memo = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try: r = json.loads(line); memo[r["key"]] = (r["text"], r["truncated"])
            except ValueError: pass
    key = lambda t: hashlib.sha1(f"{model}|{max_tokens}|{t}".encode()).hexdigest()
    todo = sorted({key(t): t for t in texts if key(t) not in memo}.items())
    eps = [e.strip().rstrip("/") for e in endpoint.split(",") if e.strip()]
    def call(it):
        i, t = it
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": t}], "temperature": 0, "max_tokens": max_tokens, "seed": 20260918,
                           "chat_template_kwargs": {"enable_thinking": False}}).encode()
        for attempt in range(5):
            try:
                req = urllib.request.Request(eps[(i + attempt) % len(eps)] + "/chat/completions", data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=600) as resp: out = json.loads(resp.read())
                ch = out["choices"][0]; return ch["message"]["content"] or "", ch.get("finish_reason") == "length"
            except Exception as e:
                last = e; time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"filter endpoint failed: {last}")
    with open(path, "a", encoding="utf-8") as f, concurrent.futures.ThreadPoolExecutor(32 * len(eps)) as pool:
        futs = {pool.submit(call, (i, t)): k for i, (k, t) in enumerate(todo)}
        for fu in concurrent.futures.as_completed(futs):           # written as they finish: a killed job keeps every answer it received
            txt, cut = fu.result(); k = futs[fu]
            memo[k] = (txt, cut); f.write(json.dumps({"key": k, "text": txt, "truncated": cut}, ensure_ascii=False) + "\n"); f.flush()
    print(f"filter endpoint: {len(texts)} calls, {len(todo)} generated, {len(texts) - len(todo)} reused ({path})", flush=True)
    return [memo[key(t)] + (None,) for t in texts]


def grounded(quote, account_n):
    """True if every fragment of the quote (split at ellipses) occurs verbatim in the account."""
    parts = [norm(p) for p in re.split(r"\.\.\.|…|\[\.\.\.\]", quote) if len(norm(p).split()) >= 2] or [norm(quote)]
    return all(p and p in account_n for p in parts)


def parse_evidence(out, account, use_filter):
    """-> (facts text with numbered items, diagnostics). Items without a grounded quote, or naming a diagnosis, are dropped (unless --no-filter)."""
    acc_n = norm(account); sec, items, diag = None, {s: [] for s in SECTIONS}, {"n_items": 0, "dropped_not_grounded": 0, "dropped_label": 0, "time_not_stated": False}
    for line in out.splitlines():
        h = re.match(r"\s*[#*]*\s*(SYMPTOMS AND BEHAVIOURS|TIME COURSE|IMPACT|DENIED OR RULED OUT|CONTEXT)\b", line, re.I)
        if h: sec = h.group(1).upper(); continue
        m = re.match(r"\s*[-*•]\s*(.+)$", line)
        if not (sec and m): continue
        body = m.group(1).strip()
        if re.fullmatch(r"(NOT STATED|NONE|N/A)\.?", body, re.I):
            if sec == "TIME COURSE": diag["time_not_stated"] = True
            continue
        st, _, q = body.partition("|"); q = q.strip().strip('"“” ')
        if use_filter:
            if is_label(body): diag["dropped_label"] += 1; continue
            if not q or not grounded(q, acc_n): diag["dropped_not_grounded"] += 1; continue
        items[sec].append((st.strip(), q))
    if not items["TIME COURSE"]: diag["time_not_stated"] = True
    flat, k = [], 0
    for s in SECTIONS:
        for st, q in items[s]:
            k += 1; flat.append({"n": k, "section": s, "statement": st, "quote": q})
    diag["n_items"] = k; diag["items"] = flat
    return render_facts(flat), diag


def split_sentences(t):
    return [x.strip().strip('"“”').strip() for x in re.split(r"(?<=[.!?…])[\"”’')\]]*\s+(?=[\"“‘(\[]?[A-Z0-9])|\n+", t) if len(re.findall(r"[A-Za-z]", x)) >= 2]   # '… oh, about a year' is not a boundary


def parse_local(outs, sents, use_filter):
    """Sentence-local extraction -> (facts text, diagnostics). The quote of an item IS its sentence, so grounding holds by construction, and an edit of
    the account can change only the items of the sentence it touches and of the sentence after it (LOCALITY): text that yields no item - an irrelevant
    sentence, a voiced label - leaves the notes, and therefore the decision, exactly unchanged."""
    items, diag = {s: [] for s in SECTIONS}, {"n_items": 0, "dropped_not_grounded": 0, "dropped_label": 0, "time_not_stated": False, "n_sentences": len(sents), "sentences_without_items": 0}
    for sent, out in zip(sents, outs):
        got = 0
        for line in out.splitlines():
            m = re.match(r"\s*(?:[-*•]\s*)?[*`<]*\s*(SYMPTOMS?|TIME|IMPACT|DENIED|CONTEXT)\s*[*`>]*\s*\|\s*(.+)$", line.strip(), re.I)
            if not m: continue
            st = m.group(2).strip().strip('"')
            if use_filter and is_label(st): diag["dropped_label"] += 1; continue
            items[LOCAL_SECTION[m.group(1).upper()]].append((st, sent.strip().strip('"“”'))); got += 1
        diag["sentences_without_items"] += got == 0
    if not items["TIME COURSE"]: diag["time_not_stated"] = True
    flat, k = [], 0
    for s in SECTIONS:
        for st, q in items[s]:
            k += 1; flat.append({"n": k, "section": s, "statement": st, "quote": q})
    diag["n_items"] = k; diag["items"] = flat
    return render_facts(flat), diag


def render_facts(items, drop=(), quotes=True):
    """Evidence table as text; `drop` = item numbers left out (numbering is kept, so citations in the check stay valid); quotes=False hides the verbatim quotes
    (they stay in the stored items). A derived relation whose source items are all dropped is dropped with them."""
    drop = set(drop); drop |= {x["n"] for x in items if x.get("sources") and not (set(x["sources"]) - drop)}
    lines = []
    for s in SECTIONS + [DERIVED]:
        own = [x for x in items if x["section"] == s and x["n"] not in drop]
        if s == DERIVED and not own: continue
        lines.append(s + ":")
        if not own: lines.append("  - NOT STATED" if s == "TIME COURSE" else "  - none")
        lines += [f'  [{x["n"]}] {x["statement"]}' + (f'  (from items {x["sources"]})' if x.get("sources") else (f'  ("{x["quote"]}")' if x["quote"] and quotes else "")) for x in own]
    return "\n".join(lines)


def parse_timeline(out, items):
    """Chronology step -> derived relation items appended to `items` (numbering continues). A line is kept only if it cites at least one existing SYMPTOM or TIME item."""
    valid = {x["n"] for x in items if x["section"] in ("SYMPTOMS AND BEHAVIOURS", "TIME COURSE")}; k = len(items); added = 0
    for line in out.splitlines():
        m = re.match(r"\s*[-*•]\s*(.+?)\s*\|\s*\[([^\]]*)\]\s*$", line)
        if not m: continue
        src = sorted({int(x) for x in re.findall(r"\d+", m.group(2))} & valid); st = m.group(1).strip().strip('"')
        if not src or not st or (SCRIPT_ON[0] and is_label(st)): continue
        k += 1; added += 1; items.append({"n": k, "section": DERIVED, "statement": st, "quote": "", "sources": src})
    return added


WHY_SEEN = {}          # criterion id -> the verifier's own reason (last parsed call); read by main right after parse_marks


def parse_marks(out, crit):
    """One verifier's answer -> {criterion id: (MET | CONTRADICTED | NOT STATED, [evidence numbers])}; a criterion the verifier skipped is NOT STATED."""
    got = {}; WHY_SEEN.clear()
    for line in out.splitlines():                          # "- <id> (<kind>): MET [3, 7]" - the kind in brackets, bold / code marks and a missing disorder prefix are tolerated
        m = re.match(r"\s*(?:[-*\u2022]|\d+[.)])?\s*[*`]*([a-z_0-9.]+)[*`]*\s*(?:\([^)]*\))?\s*[*`]*\s*:\s*[*`]*\s*(NOT STATED|NOT MET|MET|CONTRADICTED)\b[*`]*\s*(\[[^\]]*\])?\s*(?:[-\u2013:]\s*(.+))?$", line, re.I)
        if m:
            got[m.group(1).lower()] = (m.group(2).upper().replace("NOT MET", "NOT STATED"), [int(x) for x in re.findall(r"\d+", m.group(3) or "")])
            if m.group(4): WHY_SEEN[m.group(1).lower()] = m.group(4).strip()
    got.update({k.split(".")[-1]: v for k, v in list(got.items())})
    find = lambda cid: got.get(cid.lower()) or got.get(cid.lower().split(".")[-1])
    marks = {c["id"]: find(c["id"]) or ("NOT STATED", []) for c in crit}
    marks = {k: (st, ev if st != "NOT STATED" else []) for k, (st, ev) in marks.items()}
    return marks, sum(find(c["id"]) is not None for c in crit) >= max(1, (len(crit) + 1) // 2)


TIME = ("duration", "onset", "course")


def symbolic_score(marks, crit):
    """Criterion-satisfaction score of one candidate, computed by the script: share of required criteria met, minus a penalty for every contradicted
    criterion and for every required TIME criterion that is not met. Stored with the notes ('symbolic'); score_ceb.py copies it next to the option log-probs."""
    v = [marks[c["id"]][0] for c in crit]; tm = [x for c, x in zip(crit, v) if c["kind"] in TIME]
    return {"met": v.count("MET"), "contradicted": v.count("CONTRADICTED"), "not_stated": v.count("NOT STATED"), "n": len(crit), "time_met": tm.count("MET"), "time_n": len(tm),
            "score": v.count("MET") / len(crit) - 0.5 * v.count("CONTRADICTED") - 0.25 * (len(tm) - tm.count("MET"))}


def count_threshold(cid):
    for k, n in COUNT_THRESHOLD.items():
        if k in cid: return n
    return None


def parse_count(out, valid):
    """Counting step -> list of symptoms, each = the item numbers that show it (only existing items count; a symptom without a valid item is dropped)."""
    syms = []
    for line in out.splitlines():
        m = re.match(r"\s*[-*•]\s*(.+?)\s*\|\s*\[([^\]]*)\]\s*$", line)
        if not m: continue
        src = sorted({int(x) for x in re.findall(r"\d+", m.group(2))} & valid)
        if src: syms.append({"symptom": m.group(1).strip(), "items": src})
    return syms


def apply_counts(marks, counts, drop=()):
    """Marks of count criteria and of their below-threshold partners follow the symptom count (--count): k = symptoms with at least one surviving item;
    count criterion MET iff k >= N (cites all items), else NOT STATED; '<domain>_below_threshold' MET iff k < N, else CONTRADICTED. Deterministic."""
    for cid, cnt in counts.items():
        syms = [x for x in cnt["symptoms"] if any(n not in drop for n in x["items"])]; k = len(syms); items = sorted({n for x in syms for n in x["items"] if n not in drop})
        partner = cid.replace("_5plus", "_below_threshold")
        for L in marks:
            if cid in marks[L]: marks[L][cid] = ("MET", items) if k >= cnt["n"] else ("NOT STATED", [])
            if partner != cid and partner in marks[L]: marks[L][partner] = ("MET", []) if k < cnt["n"] else ("CONTRADICTED", items)
    return marks


def count_note(counts, cid, drop=()):
    if cid not in counts: return ""
    cnt = counts[cid]; k = sum(any(n not in drop for n in x["items"]) for x in cnt["symptoms"]); return f" ({k} of the required {cnt['n']} symptoms shown)"


def consistency(marks, cands):
    """Cross-candidate logical constraint (--consistency): a '<domain>_below_threshold' criterion of one candidate and the '<domain>_5plus' criterion of another candidate
    describe the SAME count, so their marks may not disagree. If the count criterion is MET anywhere, the below-threshold criterion is CONTRADICTED (same
    evidence); if it is NOT STATED / CONTRADICTED everywhere it appears, the below-threshold criterion is MET. Without a partner criterion in the option set:
    CONTRADICTED with fewer than five cited items (which cannot show five distinct symptoms) becomes MET. Returns the number of marks changed."""
    changed = 0
    for L in marks:
        for cid, (st, ev) in list(marks[L].items()):
            if not cid.endswith("_below_threshold"): continue
            partner = cid[: -len("_below_threshold")] + "_5plus"; found = [marks[M][partner] for M in marks if partner in marks[M]]
            if found:
                met = [x for x in found if x[0] == "MET"]; new = ("CONTRADICTED", sorted({n for x in met for n in x[1]})) if met else ("MET", [])
            else:
                new = ("MET", []) if st == "CONTRADICTED" and len(ev) < 5 else (st, ev)
            if new[0] != st: marks[L][cid] = new; changed += 1
    return changed


def render_check(c, marks, sym, crit_of, counts=None, drop=(), keys=None, names=None):
    """keys / names: the candidate set in order (letters + option names in the 4-option format; disorder codes + diagnosis names in the open format)."""
    lines = []; keys = keys or LETTERS; names = names or c["options"]
    for L in keys:
        x = sym[L]; lines.append(f"{L}. {names[L]}: {x['met']} of {x['n']} required criteria met, {x['contradicted']} contradicted, {x['not_stated']} not stated"
                                 + (f"; time criteria {x['time_met']} of {x['time_n']} met" if x["time_n"] else ""))
        for cr in crit_of[L]:
            st, ev = marks[L][cr["id"]]; lines.append(f"   - {cr['id']} ({cr['kind']}): {st}" + (f" {ev}" if ev else "") + (count_note(counts, cr["id"], drop) if counts else ""))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--cases", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--names-from", default=os.path.join(OUT_ROOT, "E002", "cases_O.jsonl"), help="cases file that maps every diagnosis name to its disorder code")
    ap.add_argument("--no-checklist", action="store_true"); ap.add_argument("--no-filter", action="store_true"); ap.add_argument("--flat", action="store_true")
    ap.add_argument("--extract", default="local", choices=["local", "global"], help="local: one call per sentence (locality by construction); global: one call for the whole account (ablation)")
    ap.add_argument("--check-hints", action="store_true", help="verifier rules for absence / below-threshold criteria and for time relations derived by comparison")
    ap.add_argument("--timeline", action="store_true", help="chronology step: derived time relations from the SYMPTOM and TIME COURSE items, each citing its sources")
    ap.add_argument("--extract-prompt", default="v1", choices=["v1", "v3", "v1d", "v3d", "v1df", "v3df"], help="v1: base wording; v3: narrowed CONTEXT, everyday details not recorded; modifier d: denied diagnoses not recorded either; modifier f: frequency / amount kept in the symptom statement")
    ap.add_argument("--no-label-script", action="store_true", help="the diagnosis-name script is off (extraction instruction kept): labels are kept out by the extraction alone")
    ap.add_argument("--lay-filter", action="store_true", help="also drop items that voice a LAY diagnosis name in a self-labelling context")
    ap.add_argument("--think", default="off", choices=["off", "all", "judge"], help="NATIVE thinking in the agent's calls: 'all' = every call, "
                    "'judge' = verifier / chronology / count / decision only (per-sentence extraction stays plain). The reasoning of every call is kept in the row ('think').")
    ap.add_argument("--think-budget", type=int, default=2000, help="reasoning tokens before the block is closed by force (Gemma has no effort control; Qwen also gets reasoning_effort=medium)")
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--rationale", action="store_true", help="the verifier adds a short native reason to every mark (kept in the row as 'why', not used by the decision)")
    ap.add_argument("--open", action="store_true", help="OPEN-ENDED candidate set: no options; the k most probable of the 23 diagnoses under a notes-only name scoring are "
                    "verified (shortlist inside the bottleneck), the decision is read out over all 23 names by score_open.py")
    ap.add_argument("--shortlist-k", type=int, default=5)
    ap.add_argument("--count", action="store_true", help="counting step for criteria that require N symptoms: one call lists the distinct symptoms shown; the script applies the threshold and keeps the below-threshold partner consistent")
    ap.add_argument("--consistency", action="store_true", help="cross-candidate constraint: a below-threshold criterion and the matching count criterion of another candidate cannot disagree")
    ap.add_argument("--filter-endpoint", default="", help="OpenAI-compatible endpoint of a separately served evidence-filter model, e.g. http://<host>:<port>/v1 (several replicas: comma-separated); empty = the reader model plays the filter")
    ap.add_argument("--filter-model", default="qwen35-9b-filter", help="served model name at --filter-endpoint")
    ap.add_argument("--filter-mode", default="list", choices=["list", "note"], help="list = one filter call per case; note = one call per note with its sentence")
    ap.add_argument("--evidence-filter", action="store_true", help="a model's evidence filter after the extraction (keep facts in neutral wording; drop labels, opinions, intensity-only and unrelated notes); the diagnosis-name filter runs again; use with --no-quotes")
    ap.add_argument("--no-quotes", action="store_true", help="the verifier and the decision see the items without their verbatim quotes (quotes stay stored)")
    ap.add_argument("--tp", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=10240, help="vLLM context (default 10240, the MentalBench setting; E-DAIC accounts with ~100 segments need more)")
    ap.add_argument("--memo", default="", help="memo file (default: memo_<model>.jsonl next to --out). Every component call is a PURE FUNCTION of its prompt: a prompt is generated once, "
                    "its output is stored and reused. Batched bf16 inference is not bit-reproducible (the same sentence prompt gave different items in two texts of one run), and "
                    "without this the locality of the extraction step holds only approximately.")
    ap.add_argument("--checklist", default="", help="alternative checklist json (default dsm5_checklist.json); E-DAIC uses edaic_checklist.json")
    ap.add_argument("--code-map", default="", help="comma list code=CHECKLIST_KEY when the case codes differ from the checklist keys (E-DAIC: pos=PHQ_POS,neg=PHQ_NEG)")
    ap.add_argument("--letters-from-case", action="store_true", help="the candidate letters are the case's option keys (any number) instead of the fixed A-D")
    ap.add_argument("--reparse", default="", help="notes file of an earlier run: marks, criterion scores and the rendered check are recomputed from its stored raw outputs (no model, no GPU)")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "api"], help="api (a hosted reader writes its own notes): every component call goes to the OpenAI chat API (model = --model, reasoning effort = --reasoning-effort), no GPU and no tokenizer - the memo key is the JSON message list; the decision read-out is api_readout.py --cond ceb_self")
    ap.add_argument("--key-file", default="", help="--backend api: file with OPENAI_API_KEY=... (read inside the process only, never printed)"); ap.add_argument("--api-workers", type=int, default=16)
    a = ap.parse_args(); LAY_ON[0] = a.lay_filter; SCRIPT_ON[0] = not a.no_label_script
    if a.reparse:
        cases = {c["uid"]: c for c in read_jsonl(a.cases)}; rows = read_jsonl(a.reparse)
        for r in rows:
            if not r.get("criteria"): continue
            c, cd = cases[r["uid"]], r["criteria"]; keys = r.get("candidates") or LETTERS; parsed = {L: parse_marks(r["check_raw"][n], cd[L]) for n, L in enumerate(keys)}
            r["marks"] = {L: parsed[L][0] for L in keys}; r["check_ok"] = all(parsed[L][1] for L in keys)
            if a.consistency: r["diagnostics"]["consistency_changes"] = consistency(r["marks"], cd)
            r["symbolic"] = {L: symbolic_score(r["marks"][L], cd[L]) for L in keys}
            r["check"] = render_check(c, r["marks"], r["symbolic"], cd, r.get("counts"), keys=keys, names=r.get("candidate_names")) + "\n\n" + RULE
        write_jsonl(a.out, rows); n = len(rows)
        print(f"agent=CEB reparsed n={n} check_ok={sum(r['check_ok'] for r in rows)/n:.3f} met_per_candidate={sum(r['symbolic'][L]['met'] for r in rows for L in r['symbolic'])/sum(len(r['symbolic']) for r in rows):.2f}", flush=True); return
    if a.backend == "api": llm = tok = None
    else: from vllm import LLM, SamplingParams
    cases = read_jsonl(a.cases)[: a.limit or None]
    code_of = {c["options"][c["gold"]]: c["code"] for c in read_jsonl(a.names_from)}
    CL = json.load(open(a.checklist or os.path.join(os.path.dirname(os.path.abspath(__file__)), "dsm5_checklist.json")))["disorders"]
    cmap = dict(x.split("=") for x in a.code_map.split(",")) if a.code_map else {}
    code_of = {nm: cmap.get(cd, cd) for nm, cd in code_of.items()}
    req = lambda c: re.sub(r"^(An explicit statement (that|of)|Any statement (that|of)|A statement (that|of))\s+", "", c.get("dsm_requirement") or c["text"])
    kw = {"limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 0}} if a.model in MULTI_GPU or a.model.startswith(("gemma4", "qwen35")) else {}
    if a.backend != "api":
        llm = LLM(resolve_model(a.model), tensor_parallel_size=a.tp, dtype="bfloat16", max_model_len=a.max_model_len, gpu_memory_utilization=0.90, seed=20260918, max_num_seqs=256, **kw)
        tok = llm.get_tokenizer()
    else:                                                # API backend: one client, greedy is not available - the provider's default sampling, effort as given; usage counted for the cost line
        from api_readout import client as api_client
        api = api_client(a.key_file); stats_api = {"in": 0, "out": 0, "reasoning": 0}
        def api_generate(todo, n, f):
            import concurrent.futures, time
            def one(item):
                k, p = item; msgs = json.loads(p)
                for att in range(6):
                    try:
                        r = api.chat.completions.create(model=resolve_model(a.model), messages=msgs, reasoning_effort=a.reasoning_effort, max_completion_tokens=n + 4000).model_dump()
                        ch = r["choices"][0]; u = r.get("usage") or {}
                        return k, ch["message"].get("content") or "", ch.get("finish_reason") == "length", u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0, (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                    except Exception as e: err = e; time.sleep(2 ** att)
                raise RuntimeError(f"API call failed after 6 attempts: {str(err)[:200]}")
            with concurrent.futures.ThreadPoolExecutor(a.api_workers) as pool:
                for k, txt, cut, ti, to, tr in pool.map(one, list(todo.items())):
                    memo[k] = (txt, cut, None); stats_api["in"] += ti; stats_api["out"] += to; stats_api["reasoning"] += tr
                    f.write(json.dumps({"key": k, "text": txt, "truncated": cut, "logprobs": None, "usage": [ti, to, tr]}, ensure_ascii=False) + "\n"); f.flush()

    memo_path = a.memo or os.path.join(os.path.dirname(os.path.abspath(a.out)), f"memo_{a.model}.jsonl"); memo = {}; bad = 0
    import glob                                          # the memo is a FAMILY of files: <stem>.jsonl plus one <stem>.p<pid>.jsonl per writing process (concurrent jobs on a shared
    for f in sorted(x for x in glob.glob(memo_path[:-6] + "*.jsonl") if not x.endswith(".filter.jsonl")):   # filesystem must not append to one file: a torn line would break every later load; the evidence filter's memo is separate)
        for line in open(f, encoding="utf-8"):
            try: r = json.loads(line); memo[r["key"]] = (r["text"], r["truncated"], r["logprobs"]) + ((r["reasoning"], r.get("reasoning_cut", False)) if "reasoning" in r else ())
            except Exception: bad += 1
    if bad: print(f"[memo] {bad} unreadable line(s) skipped", flush=True)
    memo_out = memo_path[:-6] + f".p{os.getpid()}.jsonl"; stats = {"calls": 0, "generated": 0}

    END_THINK = THINK_END.get(a.model, "").strip() or None; can_think = END_THINK is not None
    if a.think != "off" and not can_think: print(f"[think] {a.model} has no thinking mode in its template: --think ignored", flush=True); a.think = "off"
    FORCE_CLOSE = "\n\nThat is enough thinking. I will now give my answer in exactly the requested format.\n"
    THINK_LOG = {}                                       # prompt key -> the native reasoning of that call (also memoised on disk)
    stats.update({"think_calls": 0, "think_cut": 0, "think_tokens": 0})

    def run(prompts, n, think=False):
        """Memoised generation. With think=True the call runs in native thinking mode: stage 1 generates the reasoning up to --think-budget tokens (closed by force
        if it runs over), stage 2 generates the answer after the closed block; the reasoning is stored next to the answer as the step's own explanation."""
        keys = [hashlib.sha1(f"{resolve_model(a.model)}|{n}|{'think' + str(a.think_budget) if think else ''}|{p}".encode()).hexdigest() for p in prompts]; todo = {k: p for k, p in zip(keys, prompts) if k not in memo}
        stats["calls"] += len(prompts); stats["generated"] += len(todo)
        if todo:
            with open(memo_out, "a") as f:
                if a.backend == "api": api_generate(todo, n, f)
                elif think:
                    ps = list(todo.values()); tk = list(todo)
                    r1 = llm.generate(ps, SamplingParams(temperature=0.0, max_tokens=a.think_budget, logprobs=1, skip_special_tokens=False, stop=[END_THINK], include_stop_str_in_output=True))
                    t1 = [o.outputs[0].text for o in r1]; cut = [END_THINK not in t for t in t1]; stats["think_calls"] += len(t1); stats["think_cut"] += sum(cut); stats["think_tokens"] += sum(len(o.outputs[0].token_ids) for o in r1)
                    t1 = [t + (FORCE_CLOSE + END_THINK if c else "") for t, c in zip(t1, cut)]
                    r2 = llm.generate([p_ + t for p_, t in zip(ps, t1)], SamplingParams(temperature=0.0, max_tokens=n, logprobs=1))
                    for k, t, c, o1, o2 in zip(tk, t1, cut, r1, r2):
                        reasoning = re.sub(r"<\|?[A-Za-z_]{1,24}\|?>", "", t.split(END_THINK)[0]).strip()
                        memo[k] = (o2.outputs[0].text, o2.outputs[0].finish_reason == "length", token_logprobs(o1.outputs[0]) + token_logprobs(o2.outputs[0]), reasoning, bool(c))
                        f.write(json.dumps({"key": k, "text": memo[k][0], "truncated": memo[k][1], "logprobs": memo[k][2], "reasoning": reasoning, "reasoning_cut": bool(c)}, ensure_ascii=False) + "\n")
                else:
                    outs = llm.generate(list(todo.values()), SamplingParams(temperature=0.0, max_tokens=n, logprobs=1))
                    for k, o in zip(todo, outs):
                        memo[k] = (o.outputs[0].text, o.outputs[0].finish_reason == "length", token_logprobs(o.outputs[0]))
                        f.write(json.dumps({"key": k, "text": memo[k][0], "truncated": memo[k][1], "logprobs": memo[k][2]}, ensure_ascii=False) + "\n")
        for k in keys:
            if len(memo[k]) > 3: THINK_LOG[k] = memo[k][3]
        return [memo[k][:3] for k in keys]

    def reasoning_of(prompts, n, think):                  # the stored reasoning of calls just made (same keys as run)
        return [THINK_LOG.get(hashlib.sha1(f"{resolve_model(a.model)}|{n}|{'think' + str(a.think_budget) if think else ''}|{p}".encode()).hexdigest()) for p in prompts]

    def ask(text, think=False):
        msgs = [{"role": "user", "content": text}]
        if a.backend == "api": return json.dumps(msgs, ensure_ascii=False)
        if think:
            try: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True, reasoning_effort=a.reasoning_effort)   # unknown template variables are ignored by Jinja
            except Exception: return chat_prompt(tok, a.model, msgs, thinking=True)
        return chat_prompt(tok, a.model, msgs)
    T_ALL, T_JUDGE = a.think == "all", a.think in ("all", "judge")
    if a.extract == "local" and not a.flat:
        sents = [split_sentences(c["question"]) for c in cases]; flt = "" if a.no_filter else (FILTER_V3 if a.extract_prompt.startswith("v3") else FILTER)
        mods = a.extract_prompt[2:]                         # modifiers after v1 / v3: d = denied diagnoses, f = frequency kept in the symptom note
        if "d" in mods and flt: flt = flt.replace(*DENY); assert DENY[1] in flt, "denial clause not inserted"
        X_LOCAL = EXTRACT_LOCAL_V3 if a.extract_prompt.startswith("v3") else EXTRACT_LOCAL
        if "f" in mods: X_LOCAL = X_LOCAL.replace("{filter}If the target sentence states no clinical evidence", FREQ_LINE + "{filter}If the target sentence states no clinical evidence"); assert FREQ_LINE in X_LOCAL
        loc_prompts = [ask(X_LOCAL.format(filter=flt, prev=(ss[i - 1] if i else "(none - this is the first sentence)"), target=ss[i]), T_ALL) for ss in sents for i in range(len(ss))]
        loc = run([ask(X_LOCAL.format(filter=flt, prev=(ss[i - 1] if i else "(none - this is the first sentence)"), target=ss[i]), T_ALL) for ss in sents for i in range(len(ss))], 200, think=T_ALL)
        # format retry: a model that answers with plain bullets instead of '<SECTION> | <statement>' (phi-4 does so for many sentences, which
        # leaves its notes nearly empty) gets ONE second call that shows its answer and spells the format out. The parser is unchanged, so the
        # retry can only add items that carry a section tag; answers that already parse (or say NONE) are never re-asked.
        SECT = re.compile(r"^\s*(?:[-*\u2022]\s*)?[*`<]*\s*(SYMPTOMS?|TIME|IMPACT|DENIED|CONTEXT)\s*[*`>]*\s*\|", re.I | re.M)
        bad = [j for j, o in enumerate(loc) if o[0].strip() and o[0].strip().strip("*`. ").upper() != "NONE" and not SECT.search(o[0])]
        if bad:
            RETRY = ("\n\nYour previous answer did not use the required format:\n{prev_answer}\nRewrite it: every line must be '<SECTION> | <short neutral "
                     "statement>' with SECTION one of SYMPTOM, TIME, IMPACT, DENIED, CONTEXT - or exactly NONE if the target sentence states no clinical "
                     "evidence. Output only those lines.")
            pos = [(ss, i) for ss in sents for i in range(len(ss))]
            rr = run([ask(X_LOCAL.format(filter=flt, prev=(pos[j][0][pos[j][1] - 1] if pos[j][1] else "(none - this is the first sentence)"), target=pos[j][0][pos[j][1]])
                          + RETRY.format(prev_answer=loc[j][0].strip()[:600]), T_ALL) for j in bad], 200, think=T_ALL)
            fixed = 0
            for j, o in zip(bad, rr):
                if SECT.search(o[0]) or o[0].strip().strip("*`. ").upper() == "NONE": loc[j] = o; fixed += 1
            print(f"extraction format retry: {len(bad)} of {len(loc)} sentence answers without a section tag, {fixed} fixed by the retry", flush=True)
        loc_reason = reasoning_of(loc_prompts, 200, T_ALL); TH_extract = []
        s1, ev, k = [], [], 0
        for ss in sents:
            part = loc[k:k + len(ss)]; TH_extract.append([r for r in loc_reason[k:k + len(ss)] if r]); k += len(ss)
            s1.append(("\n".join(f"[{i + 1}] {o[0].strip()}" for i, o in enumerate(part)), any(o[1] for o in part), [o[2] for o in part])); ev.append(parse_local([o[0] for o in part], ss, not a.no_filter and SCRIPT_ON[0]))
    else:
        s1 = run([ask((EXTRACT_FLAT if a.flat else EXTRACT.format(filter="" if a.no_filter else FILTER)) + c["question"], T_ALL) for c in cases], 1000, think=T_ALL)
        ev = [(f.strip(), {"n_items": len(re.findall(r"(?m)^\s*[-*•]\s+\S", f))}) if a.flat else parse_evidence(f, c["question"], not a.no_filter and SCRIPT_ON[0]) for c, (f, _, _) in zip(cases, s1)]
    if a.evidence_filter and not a.flat and a.filter_mode == "note":     # --filter-mode note: one call per note (identical notes answered once, memoised)
        flat_items = [(ci, x) for ci, (_, dg) in enumerate(ev) for x in (dg.get("items") or [])]
        texts = [note_filter_prompt(x, "en") for _, x in flat_items]
        fo = remote_run(texts, a.filter_endpoint, a.filter_model, 150, memo_path) if a.filter_endpoint else run([ask(t, T_JUDGE) for t in texts], 150, think=T_JUDGE)
        ans = collections.defaultdict(dict)
        for (ci, x), o in zip(flat_items, fo): ans[ci][x["n"]] = o[0]
        ev = [(None, apply_note_filter(dg, ans[ci], is_label, SECTIONS, "TIME COURSE", "en") if dg.get("items") else dg) for ci, (_, dg) in enumerate(ev)]
        for ci, (_, dg) in enumerate(ev): dg["evidence_filter_raw"] = {str(n): t for n, t in ans[ci].items()}
        ev = [(render_facts(dg["items"], quotes=not a.no_quotes), dg) for _, dg in ev]
        tot = collections.Counter(); [tot.update(dg.get("evidence_filter", {})) for _, dg in ev]
        print(f"evidence filter (per note, {len(texts)} notes): {dict(tot)}", flush=True)
    elif a.evidence_filter and not a.flat:                 # --filter-mode list: evidence filter, one call per case, before the timeline and the check
        if a.filter_endpoint:                              # the filter model is served elsewhere; greedy, thinking off; answers memoised like every other call
            texts = [EVIDENCE_FILTER.format(notes=filter_notes_text(dg["items"])) if dg.get("items") else "Output exactly: NONE" for _, dg in ev]
            fo = remote_run(texts, a.filter_endpoint, a.filter_model, 2500, memo_path)
        else:
            fp = [ask(EVIDENCE_FILTER.format(notes=filter_notes_text(dg["items"])), T_JUDGE) if dg.get("items") else ask("Output exactly: NONE") for _, dg in ev]
            fo = run(fp, 2500, think=T_JUDGE)
        ev = [(None, apply_evidence_filter(o[0], dg) if dg.get("items") else dg) for o, (_, dg) in zip(fo, ev)]
        for o, (_, dg) in zip(fo, ev): dg["evidence_filter_raw"] = o[0]; dg["evidence_filter_truncated"] = bool(o[1])
        ev = [(render_facts(dg["items"], quotes=not a.no_quotes), dg) for _, dg in ev]
        tot = collections.Counter(); [tot.update(dg.get("evidence_filter", {})) for _, dg in ev]
        print(f"evidence filter: {dict(tot)}", flush=True)
    if a.timeline and not a.flat:                          # chronology step, one call per case; accepted relations become DERIVED items and the facts text is re-rendered
        sel = lambda dg: [x for x in dg["items"] if x["section"] in ("SYMPTOMS AND BEHAVIOURS", "TIME COURSE")]
        tl_prompts = [ask(TIMELINE.format(items="\n".join(f'[{x["n"]}] ({x["section"]}) {x["statement"]}' for x in sel(dg))), T_JUDGE) if sel(dg) else ask("Output exactly: NONE") for _, dg in ev]
        tl = run([ask(TIMELINE.format(items="\n".join(f'[{x["n"]}] ({x["section"]}) {x["statement"]}' for x in sel(dg))), T_JUDGE) if sel(dg) else ask("Output exactly: NONE") for _, dg in ev], 500, think=T_JUDGE)
        for (t, trunc, lp), (f, dg), rs in zip(tl, ev, reasoning_of(tl_prompts, 500, T_JUDGE)): dg["derived"] = parse_timeline(t, dg["items"]); dg["timeline_raw"] = t; dg["timeline_reasoning"] = rs
        ev = [(render_facts(dg["items"], quotes=not a.no_quotes), dg) for _, dg in ev]
    elif a.no_quotes and not a.flat:
        ev = [(render_facts(dg["items"], quotes=False), dg) for _, dg in ev]
    name_of = {code: nm for nm, code in code_of.items()}; codes23 = sorted(name_of)
    if a.open:                                             # shortlist: 23 names scored as complete answers to the notes-only open prompt (prefix cached, no generation)
        from score_open import SYSTEM_OPEN, ASK, end_tokens
        END = end_tokens(tok); name_ids = {code: tok.encode(name_of[code], add_special_tokens=False) + END for code in codes23}
        def open_prefix(facts):
            msgs = [{"role": "system", "content": SYSTEM_OPEN}, {"role": "user", "content": f"Extracted clinical facts:\n{facts}\n\n{ASK}"}]
            try: text = tok.apply_chat_template(msgs, enable_thinking=False, tokenize=False, add_generation_prompt=True)
            except TypeError: text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            return tok.encode(text, add_special_tokens=False)                 # a plain list of ids (tokenize=True returns a BatchEncoding in this tokenizer version)
        def name_scores(prefixes):                       # sum of the log-probs of every name as a continuation of each prefix (prompt log-probs, no generation)
            req = [{"prompt_token_ids": p_ + name_ids[code]} for p_ in prefixes for code in codes23]
            outs = llm.generate(req, SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)); res = []
            for i, p_ in enumerate(prefixes):
                lp = {}
                for j, code in enumerate(codes23):
                    o = outs[i * len(codes23) + j]; ids = req[i * len(codes23) + j]["prompt_token_ids"]; plp = o.prompt_logprobs
                    lp[code] = sum(next(iter(plp[t].values())).logprob for t in range(len(p_), len(ids)) if plp[t])
                res.append(lp)
            return res
        null_lp = name_scores([open_prefix("")])[0]        # the prior of every name under an empty evidence table: subtracted (domain-conditional PMI, as in score_open.py)
        pre = [open_prefix(f) for f, _ in ev]; raw = name_scores(pre)
        shortlist, keys_of, names_of = [], [], []
        for i, p_ in enumerate(pre):
            lp = {k: raw[i][k] - null_lp[k] for k in codes23}
            z = max(lp.values()); logz = z + math.log(sum(math.exp(v - z) for v in lp.values())); lp = {k: v - logz for k, v in lp.items()}
            top = sorted(codes23, key=lambda k: -lp[k])[: a.shortlist_k]; shortlist.append(lp); keys_of.append(top); names_of.append({k: name_of[k] for k in top})
        cands = [{k: CL[k]["criteria"] for k in keys} for keys in keys_of]
    else:
        keys_of = [list(c["options"]) if a.letters_from_case else list(LETTERS) for c in cases]; names_of = [c["options"] for c in cases]; shortlist = [None for _ in cases]
        cands = [{L: CL[code_of[c["options"][L]]]["criteria"] for L in keys} for c, keys in zip(cases, keys_of)]
    crit_text = lambda cd: "\n".join(f"- {x['id']} ({x['kind']}): {req(x)}" for x in cd)
    if a.no_checklist:                                     # ablation: one call, criteria recalled by the model
        s2 = run([ask(CHECK_FREE.format(facts=f, cands="\n".join(f"{L}. {nm[L]}" for L in keys)), T_JUDGE) for c, (f, _), keys, nm in zip(cases, ev, keys_of, names_of)], 2500, think=T_JUDGE)
    else:                                                  # one verifier per candidate diagnosis: 4 short calls per case, each sees only its own criteria
        chk = CHECK.replace("A time criterion (duration, onset, course) is MET only if an item of the TIME COURSE section shows it. ", "") + CHECK_HINTS if a.check_hints else CHECK
        chk = chk.replace("{why}", WHY if a.rationale else "")
        chk_texts = [chk.format(facts=f, name=nm[L], crit=crit_text(cd[L])) for c, (f, _), cd, keys, nm in zip(cases, ev, cands, keys_of, names_of) for L in keys]
        chk_crit = [cd[L] for c, (f, _), cd, keys, nm in zip(cases, ev, cands, keys_of, names_of) for L in keys]
        chk_prompts = [ask(t, T_JUDGE) for t in chk_texts]
        flat = run(chk_prompts, 900, think=T_JUDGE); flat_reason = reasoning_of(chk_prompts, 900, T_JUDGE)
        # format retry (same rule as the extraction step): a verifier answer in which fewer than half of the criteria can be read - phi-4 puts
        # the mark on the line after the criterion id, so most of its criteria would be read as NOT STATED - gets ONE second call that shows the
        # answer and the required layout. The parser is unchanged; an answer that parses is never re-asked.
        bad = [j for j, o in enumerate(flat) if not parse_marks(o[0], chk_crit[j])[1]]
        if bad:
            RETRY_V = ("\n\nYour previous answer could not be read:\n{prev}\nAnswer again using exactly this layout, one line per criterion and nothing else:\n"
                       "- <criterion id>: MET [item numbers]   or   CONTRADICTED [item numbers]   or   NOT STATED")
            rr = run([ask(chk_texts[j] + RETRY_V.format(prev=flat[j][0].strip()[:800]), T_JUDGE) for j in bad], 900, think=T_JUDGE); fixed = 0
            for j, o in zip(bad, rr):
                if parse_marks(o[0], chk_crit[j])[1]: flat[j] = o; fixed += 1
            print(f"verifier format retry: {len(bad)} of {len(flat)} verifier answers with fewer than half of the criteria readable, {fixed} fixed by the retry", flush=True)
        s2, TH_verify, pos = [], [], 0
        for keys in keys_of: s2.append(flat[pos:pos + len(keys)]); TH_verify.append({L: flat_reason[pos + j] for j, L in enumerate(keys)}); pos += len(keys)
    counts = [dict() for _ in cases]
    if a.count and not a.no_checklist:                     # one call per (case, count criterion); the criterion text comes from the checklist
        todo = [(i, cid, cr) for i, (c, cd) in enumerate(zip(cases, cands)) for cid, cr in {x["id"]: x for L in cd for x in cd[L] if count_threshold(x["id"])}.items()]
        cnt_prompts = [ask(COUNT.format(facts=ev[i][0], name=cid, crit=req(cr)), T_JUDGE) for i, cid, cr in todo]
        outs = run(cnt_prompts, 400, think=T_JUDGE); cnt_reason = reasoning_of(cnt_prompts, 400, T_JUDGE)
        for (i, cid, cr), (t, _, _), rs in zip(todo, outs, cnt_reason): counts[i][cid] = {"n": count_threshold(cid), "symptoms": parse_count(t, {x["n"] for x in ev[i][1].get("items", [])}), "raw": t, "reasoning": rs}
    if a.extract != "local" or a.flat: TH_extract = [[] for _ in cases]
    if a.no_checklist: TH_verify = [{} for _ in cases]
    rows = []
    for idx, (c, (f1, t1, l1), (facts, dg), r2, cd, cnt, keys, nm, sl) in enumerate(zip(cases, s1, ev, s2, cands, counts, keys_of, names_of, shortlist)):
        if a.no_checklist:
            k, t2, l2 = r2; check, ok, marks, sym = k.strip(), bool(re.search(r"NOT MET|NO INFORMATION|\bMET\b", k)), None, None
        else:
            parsed, why = {}, {}
            for n, L in enumerate(keys): parsed[L] = parse_marks(r2[n][0], cd[L]); why[L] = dict(WHY_SEEN)
            marks = {L: parsed[L][0] for L in keys}; ok = all(parsed[L][1] for L in keys)
            if a.consistency: dg["consistency_changes"] = consistency(marks, cd)
            if cnt: apply_counts(marks, cnt)
            sym = {L: symbolic_score(marks[L], cd[L]) for L in keys}; check = render_check(c, marks, sym, cd, cnt or None, keys=keys, names=nm) + "\n\n" + RULE
            k, t2, l2 = [x[0] for x in r2], any(x[1] for x in r2), [x[2] for x in r2]
        rows.append({"uid": c["uid"], "facts": facts, "check": check, "truncated": bool(t1 or t2), "facts_ok": dg["n_items"] > 0, "check_ok": bool(ok), "diagnostics": dg, "quotes_in_notes": not a.no_quotes,
                     "marks": marks, "symbolic": sym, "criteria": None if a.no_checklist else {L: [{"id": x["id"], "kind": x["kind"]} for x in cd[L]] for L in keys}, "counts": cnt or None,
                     "candidates": keys, "candidate_names": nm, "shortlist_logp": sl, "shortlist_hit": (c["code"] in keys) if a.open else None, "why": (why if a.rationale and not a.no_checklist else None),
                     "think": ({"extract": TH_extract[idx], "timeline": dg.get("timeline_reasoning"), "verify": TH_verify[idx], "count": {cid: x.get("reasoning") for cid, x in (cnt or {}).items()}} if a.think != "off" else None),
                     "facts_raw": f1, "check_raw": k, "facts_token_logprobs": l1, "check_token_logprobs": l2})
    if T_JUDGE:                                            # the DECISION also thinks: its native reasoning over the notes is generated here and pre-filled by the read-out (score_ceb / score_open --think)
        from common import SYSTEM
        from score_open import SYSTEM_OPEN, ASK
        def decision_prompt(c, r):
            notes = f"Extracted clinical facts:\n{r['facts']}\n\nCriteria check:\n{r['check']}"
            if a.open: msgs = [{"role": "system", "content": SYSTEM_OPEN}, {"role": "user", "content": f"{notes}\n\n{ASK}"}]
            else: msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": notes + "\n\nOptions:\n" + "\n".join(f"{k}. {c['options'][k]}" for k in (c["options"] if a.letters_from_case else LETTERS)) + "\n\nAnswer with the letter only."}]
            try: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True, reasoning_effort=a.reasoning_effort)
            except Exception: return chat_prompt(tok, a.model, msgs, thinking=True)
        dp = [decision_prompt(c, r) for c, r in zip(cases, rows)]; run(dp, 1, think=True); dr = reasoning_of(dp, 1, True); end = THINK_END[a.model]
        for r, rs in zip(rows, dr): r["thinking"] = (rs or "") + end; r["think"]["decision"] = rs
    write_jsonl(a.out, rows)
    write_manifest(os.path.dirname(a.out), "agent_ceb:" + os.path.basename(a.out), vars(a), model=resolve_model(a.model),
                   extra={"prompts": {"extract_local": EXTRACT_LOCAL_V3 if a.extract_prompt.startswith("v3") else EXTRACT_LOCAL, "extract_prompt": a.extract_prompt, "extract": EXTRACT, "check_hints": CHECK_HINTS, "timeline": TIMELINE, "count": COUNT, "filter": FILTER, "extract_flat": EXTRACT_FLAT, "check_per_candidate": CHECK, "check_free": CHECK_FREE, "rule": RULE}})
    n = len(rows); d = [r["diagnostics"] for r in rows]
    if a.backend == "api": print(f"api usage this run: {stats_api['in']} prompt tokens, {stats_api['out']} completion tokens ({stats_api['reasoning']} reasoning); cost ~${(stats_api['in'] * 2.0 + stats_api['out'] * 10.0) / 1e6:.2f} at the standard tier", flush=True)
    print(f"memo: {stats['calls']} component calls, {stats['generated']} generated, {stats['calls'] - stats['generated']} reused ({memo_path})"
          + (f" | think={a.think}: {stats['think_calls']} thinking calls, reasoning cut at the budget in {stats['think_cut']}, {stats['think_tokens']/1e6:.2f} M reasoning tokens" if a.think != "off" else ""), flush=True)
    print(f"agent=CEB model={a.model} n={n} truncated={sum(r['truncated'] for r in rows)/n:.3f} facts_ok={sum(r['facts_ok'] for r in rows)/n:.3f} check_ok={sum(r['check_ok'] for r in rows)/n:.3f}"
          + (f" open: shortlist_k={a.shortlist_k} gold_in_shortlist={sum(bool(r['shortlist_hit']) for r in rows)/n:.3f}" if a.open else "")
          + (f" derived_relations_per_case={sum(x.get('derived', 0) for x in d)/n:.2f}" if a.timeline else "")
          + ("" if a.flat else f" items_per_case={sum(x['n_items'] for x in d)/n:.1f} dropped_not_grounded={sum(x['dropped_not_grounded'] for x in d)/n:.2f} dropped_label={sum(x['dropped_label'] for x in d)/n:.2f} time_not_stated={sum(x['time_not_stated'] for x in d)/n:.3f}"), flush=True)


if __name__ == "__main__":
    main()
