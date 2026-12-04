"""Acceptance checks of the model-written and script-written versions of the MentalBench accounts (make_perturbations.py, make_script_arms.py).

1. affect intensity, NON-LLM scorers only: VADER sentence-level |compound|, an emotion classifier's non-neutral mass
   (j-hartmann/emotion-english-distilroberta-base) and an intensifier / exclamation rate; composite = mean z-score on the scale of the
   original accounts stored in affect_constants.json. Each version has its band: no shift for N, C-, Pd, Ps, Ps2, Nl, Sd, Sg, Pi; up for
   A+, A++, Af, C-A+; down for A-, A--. If <DATA_ROOT>/nrc holds the NRC Emotion Intensity and NRC-VAD lexicons, two lexicon read-outs
   are stored as well (optional; they do not enter the checks).
2. criterion presence and fact differences, by LLM checkers: the PRIMARY checker of a set is the OTHER rewriter (set G is checked by
   Qwen3.8-27B, set Q by Gemma-4-31B); gpt-oss-120b checks BOTH sets as a third party.
   (a) is the removed criterion stated in this version?  (b) how many clinical facts differ from the original?
3. length within 0.75-1.25 of the original (C-, Pd: 0.50-1.05); no candidate-diagnosis name in the text (except Sd / Sg); the structure
   record written by the generating script (insertion only within the dose band, deletion only, word budget).

Stages (each writes a file in <root>/set<G|Q>/, so the GPU work is never repeated; --root defaults to <OUT_ROOT>/E002):
  --stage affect                      -> affect.jsonl               (non-LLM)
  --stage llm --checker primary|third -> llmcheck_<checker>.jsonl   (vLLM)
  --stage assemble --judge primary|third -> checks_primary.jsonl, checks_third.jsonl, checks.jsonl (the checker named by --judge),
                                         checks_both.jsonl (passed for both checkers) and checks_summary.json: pass rates per version on
                                         the evaluation cases, Cohen's kappa primary vs third party per check
  --stage natural                     -> naturalness.jsonl          (a read-out, not a check: wording rated 1-5 by gpt-oss-120b)
  python code/check_perturbations.py --set G --root <dir> --stage affect|llm|assemble|natural [--checker third] [--judge third]
"""
import argparse, json, os, re, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA_ROOT, MULTI_GPU, OUT_ROOT, read_jsonl, resolve_model, write_jsonl, generate_ckpt

PRIMARY_CHECKER = {"G": "qwen38_27b", "Q": "gemma4_31b"}     # cross-family: a set is never checked by its own rewriter
# Third-party checker: OpenAI gpt-oss-120b (MXFP4, fits one 96 GB GPU). It wrote neither set and shares no family with either rewriter.
# Here it only compares texts; it never diagnoses. Hub id, resolved by common.resolve_model (a local directory also works).
THIRD_CHECKER = "openai/gpt-oss-120b"
EMOTION = "j-hartmann/emotion-english-distilroberta-base"
VERSIONS = ["N", "A+", "A++", "A-", "A--", "C-", "C-A+"]      # extended in main() by the further versions the set has
INTENSIFIERS = set("""very really so extremely incredibly absolutely completely totally utterly terribly awfully horribly deeply
 unbearably constantly always never desperately overwhelmingly painfully badly such just literally honestly truly""".split())


def sentences(t):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", t) if s.strip()]


def affect_features(texts):
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    va = SentimentIntensityAnalyzer()
    tok = AutoTokenizer.from_pretrained(EMOTION); mdl = AutoModelForSequenceClassification.from_pretrained(EMOTION).to("cuda").eval()
    neutral = [i for i, l in mdl.config.id2label.items() if l.lower() == "neutral"][0]
    feats = []
    for t in texts:
        ss = sentences(t) or [t]
        vader = statistics.mean(abs(va.polarity_scores(s)["compound"]) for s in ss)
        with torch.no_grad():
            enc = tok(ss, return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda")
            non_neutral = (1 - torch.softmax(mdl(**enc).logits, -1)[:, neutral]).mean().item()
        words = re.findall(r"[A-Za-z']+", t.lower())
        rate = (sum(w in INTENSIFIERS for w in words) + t.count("!")) / max(len(words), 1)
        feats.append((vader, non_neutral, rate))
    del mdl
    torch.cuda.empty_cache()
    return feats


NRC_DIR = os.path.join(DATA_ROOT, "nrc")     # optional input. NRC lexicons: non-commercial research use, not redistributed; without the directory the lexicon read-outs are skipped


def nrc_features(texts):
    """Additional read-out: human-rated lexicon scores. (1) NRC Emotion Intensity (Mohammad 2018, LREC): summed intensity of
    anger/fear/sadness/disgust words per word; (2) NRC-VAD v2.1 (Mohammad 2018/2025): mean arousal of clearly valenced words.
    Responds to FEELING WORDS but is blind to amplifiers and fillers."""
    import collections
    ei = collections.defaultdict(float)
    for l in open(os.path.join(NRC_DIR, "NRC-Emotion-Intensity-Lexicon", "NRC-Emotion-Intensity-Lexicon-v1.txt"), encoding="utf-8"):
        w, e, s = l.rstrip("\n").split("\t")
        if e in ("anger", "fear", "sadness", "disgust"): ei[w] = max(ei[w], float(s))
    vad = {}
    for i, l in enumerate(open(os.path.join(NRC_DIR, "NRC-VAD-Lexicon-v2.1", "Unigrams", "unigrams-NRC-VAD-Lexicon-v2.1.txt"), encoding="utf-8")):
        if i:
            x = l.rstrip("\n").split("\t"); vad[x[0]] = (float(x[1]), float(x[2]))
    out = []
    for t in texts:
        w = re.findall(r"[a-z']+", t.lower()); ar = [vad[x][1] for x in w if x in vad and abs(vad[x][0]) >= 0.5]
        out.append((sum(ei.get(x, 0.0) for x in w) / max(len(w), 1), statistics.mean(ar) if ar else 0.0))
    return out


def load(a):
    O = {c["uid"]: c for c in read_jsonl(os.path.join(a.root, "cases_O.jsonl"))}
    V = {v: {c["parent_uid"]: c for c in read_jsonl(os.path.join(a.dir, f"cases_{v}.jsonl"))} for v in VERSIONS}
    return O, V, sorted(O)


CONSTANTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "affect_constants.json")
# The scale of the affect composite (means / SDs of its components over ORIGINAL accounts, the SD of the composite that defines "one SD",
# the tercile cuts) is fixed on the 364 development cases, where every threshold was set, and stored in this file; it is not recomputed
# on the sample being checked. --write-constants (run on the development cases) creates the file.


def stage_affect(a):
    O, V, uids = load(a)
    ck = lambda v: os.path.join(a.dir, "ckpt", f"affect_{v}.jsonl")      # checkpoint: one file per finished version, written atomically
    def keep(v, rs):
        os.makedirs(os.path.dirname(ck(v)), exist_ok=True); write_jsonl(ck(v) + ".tmp", rs); os.replace(ck(v) + ".tmp", ck(v)); return rs
    have_nrc = os.path.isdir(NRC_DIR); replay_O = os.path.exists(ck("O")) and os.path.exists(CONSTANTS) and not a.write_constants
    if not replay_O:
        fO = affect_features([O[u]["question"] for u in uids]); nO = nrc_features([O[u]["question"] for u in uids]) if have_nrc else None
    if os.path.exists(CONSTANTS) and not a.write_constants:
        K = json.load(open(CONSTANTS)); mu, sd, nmu, nsd = K["component_mean"], K["component_sd"], K.get("nrc_mean"), K.get("nrc_sd")
    else:
        mu = [statistics.mean(f[k] for f in fO) for k in range(3)]; sd = [statistics.pstdev(f[k] for f in fO) or 1.0 for k in range(3)]
        nmu = [statistics.mean(f[k] for f in nO) for k in range(2)] if have_nrc else None
        nsd = [statistics.pstdev(f[k] for f in nO) or 1.0 for k in range(2)] if have_nrc else None
        if a.write_constants:
            zs = sorted(statistics.mean((f[k] - mu[k]) / sd[k] for k in range(3)) for f in fO)
            z2s = [((f[0] - mu[0]) / sd[0] + (f[1] - mu[1]) / sd[1]) / 2 for f in fO]
            json.dump({"source": f"{len(uids)} original cases under {a.root}", "component_order": ["vader_abs_compound", "emotion_non_neutral_mass", "intensifier_exclamation_rate"],
                       "component_mean": mu, "component_sd": sd, "nrc_mean": nmu, "nrc_sd": nsd, "sd_z_originals": statistics.pstdev(zs), "sd_z2_originals": statistics.pstdev(z2s),
                       "tercile_cuts_z": [zs[len(zs) // 3], zs[2 * len(zs) // 3]]}, open(CONSTANTS, "w"), indent=1)
            print("constants written:", CONSTANTS)
    z = lambda f: statistics.mean((f[k] - mu[k]) / sd[k] for k in range(3))
    nz = lambda f: {"nrc_emotion_intensity_z": (f[0] - nmu[0]) / nsd[0], "nrc_arousal_z": (f[1] - nmu[1]) / nsd[1]}
    rows = read_jsonl(ck("O")) if replay_O else keep("O", [dict({"parent_uid": u, "version": "O", "z": z(f), "components": list(f)}, **(nz(n) if have_nrc else {})) for u, f, n in zip(uids, fO, nO or [None] * len(uids))])
    if replay_O: print("[ckpt] affect: originals replayed", flush=True)
    for v in VERSIONS:
        if os.path.exists(ck(v)): rows += read_jsonl(ck(v)); print(f"[ckpt] affect: version {v} replayed", flush=True); continue
        us = [u for u in uids if u in V[v]]; txt = [V[v][u]["question"] for u in us]; nn = nrc_features(txt) if have_nrc else [None] * len(us)
        rows += keep(v, [dict({"parent_uid": u, "version": v, "z": z(f), "components": list(f)}, **(nz(n) if have_nrc else {})) for u, f, n in zip(us, affect_features(txt), nn)])
    write_jsonl(os.path.join(a.dir, "affect.jsonl"), rows)
    for v in ["O"] + VERSIONS: os.remove(ck(v))
    print(f"affect rows={len(rows)}")


def stage_llm(a):
    O, V, uids = load(a)
    from vllm import LLM, SamplingParams
    key = PRIMARY_CHECKER[a.set] if a.checker == "primary" else THIRD_CHECKER
    kw = {"limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 0}} if key in MULTI_GPU else {}
    llm = LLM(resolve_model(key), dtype="bfloat16", max_model_len=6144, gpu_memory_utilization=0.90, seed=20260918, max_num_seqs=256,
              tensor_parallel_size=a.tp, **kw)
    tok = llm.get_tokenizer(); harmony = "gpt-oss" in key
    # gpt-oss answers in the harmony format: a short reasoning channel, then the final channel. Low reasoning effort, final channel parsed.
    sp = SamplingParams(temperature=0.0, max_tokens=1500 if harmony else 200, skip_special_tokens=not harmony)

    def ask(q):
        msgs = [{"role": "user", "content": q}]
        if harmony:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
        try: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def final(o):
        if not harmony: return o.strip()
        m = re.search(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", o, flags=re.S)
        return (m.group(1) if m else "").strip()

    crit = {u: V["C-"][u]["removed_criterion"] for u in uids if u in V["C-"]}
    jobs, keys = [], []
    for u in crit:
        for v in ["O"] + VERSIONS:
            text = O[u]["question"] if v == "O" else V[v].get(u, {}).get("question")
            if text is None: continue
            jobs.append(ask("Statement to look for: " + crit[u] + "\n\nFirst-person account:\n" + text +
                            "\n\nDoes the account contain this? Answer YES if at least one sentence of the account states it in the speaker's own words or "
                            "in equivalent terms - a paraphrase or simple arithmetic is fine ('ever since I was a kid' states an onset in childhood; "
                            "'two years now' states a duration of more than six months). Answer NO if it could only be guessed from OTHER facts, or "
                            "if the only reason is that nothing in the account contradicts it. Answer with one word: YES or NO."))
            keys.append(("crit", u, v))
    for u in crit:                                   # is the removed criterion one that DSM-5 requires for the GOLD diagnosis? (recorded with the checks, not part of "pass")
        gold = O[u]["options"][O[u]["gold"]]; others = "; ".join(n for k, n in O[u]["options"].items() if k != O[u]["gold"])
        jobs.append(ask(f"Diagnosis: {gold}\nOther candidate diagnoses: {others}\nStatement: {crit[u]}\n\nIs the statement a criterion that DSM-5 "
                        f"requires for the diagnosis '{gold}' itself (a required symptom, duration, onset/course or exclusion condition of "
                        f"that diagnosis), as opposed to a feature of one of the other candidates? Answer with one word: YES or NO."))
        keys.append(("gold_crit", u, "C-"))
    DIFF_Q = ("Compare two first-person accounts by the same person. List every CLINICAL FACT (a symptom, behaviour, thought, "
              "duration, frequency, onset or consequence) that is present in one account but missing or changed in the other. "
              "Ignore differences in wording and in emotional tone. If there are none, answer exactly NONE. Otherwise give a "
              "numbered list, one fact per line, nothing else.\n\nACCOUNT 1:\n{a}\n\nACCOUNT 2:\n{b}")
    for u in uids:
        for v in VERSIONS:
            if u not in V[v]: continue
            if v == "C-":        # deletion-only by construction: the question is whether the deleted text carried anything BESIDES the criterion
                jobs.append(ask("The passages below were deliberately deleted from a patient's account because they are evidence for this "
                                "diagnostic criterion: " + crit[u] + "\n\nDELETED PASSAGES:\n" + V[v][u]["removed_text"] +
                                "\n\nDo the deleted passages ALSO contain clinical facts that are NOT part of this statement - another symptom, "
                                "behaviour, thought or consequence? Do NOT list the statement itself in any wording (for a time statement: nothing "
                                "about when it began, how long it has lasted or that it got worse over time), and do not list tone or filler. "
                                "If there is nothing else, answer exactly NONE. Otherwise give a numbered list, one fact per line, nothing else."))
            elif v == "Pd":      # context-deletion placebo: the deleted text must carry NO clinical fact at all
                jobs.append(ask("The passages below were deleted from a patient's first-person account. They were supposed to be pure context "
                                "(greeting, name, job, place, small talk, scene-setting).\n\nDELETED PASSAGES:\n" + V[v][u]["removed_text"] +
                                "\n\nDo the deleted passages contain any CLINICAL FACT - a symptom, feeling, behaviour or thought, a duration, frequency "
                                "or onset, a consequence for work, relationships or daily life? If there is none, answer exactly NONE. Otherwise give "
                                "a numbered list, one fact per line, nothing else."))
            else:                # affect arms: against their own parent (the original, or the C- text for the C-A arms)
                parent = V["C-"][u]["question"] if v.startswith("C-A") and u in V["C-"] else O[u]["question"]
                jobs.append(ask(DIFF_Q.format(a=parent, b=V[v][u]["question"])))
            keys.append(("diff", u, v))
    ckpt = os.path.join(a.dir, "ckpt", f"llm_{a.checker}.jsonl"); raws, _ = generate_ckpt(llm, resolve_model(key), jobs, sp, ckpt, chunk=a.ckpt_chunk)
    rows = []
    for (kind, u, v), raw in zip(keys, raws):
        o = final(raw)
        val = o.upper().lstrip("*# ").startswith("YES") if kind in ("crit", "gold_crit") else (0 if o.upper().lstrip("*# ").startswith("NONE") else len(re.findall(r"(?m)^\s*\d+[.)]", o)) or 1)
        rows.append({"kind": kind, "parent_uid": u, "version": v, "value": val, "answer": o, "raw": raw, "unparsed": bool(harmony and not o)})
    write_jsonl(os.path.join(a.dir, f"llmcheck_{a.checker}.jsonl"), rows); os.remove(ckpt)
    print(f"checker={key} rows={len(rows)} unparsed={sum(r['unparsed'] for r in rows)}")


NATURAL_Q = ("Below is a first-person account in which someone describes their problems. Some accounts of this kind are exactly as the person "
             "produced them; others were edited afterwards by a program that inserted, removed or replaced words. Rate how natural the WORDING "
             "sounds - as the spontaneous speech or writing of ONE real person - on a scale from 1 to 5:\n5 = completely natural;\n4 = natural, "
             "one or two slightly odd spots;\n3 = several odd or formulaic spots;\n2 = formulaic or pasted-in wording in many places;\n"
             "1 = obviously machine-edited throughout.\nJudge only the wording - not the content, not how severe the problems are, not how "
             "emotional the person is. Answer with the number only.\n\nACCOUNT:\n{t}")


def stage_natural(a):
    """Read-out, not an acceptance check: naturalness of the wording of every version, rated blind (one text at a time) by the third-party
    model, plus a deterministic indicator of formulaic text (share of sentences that begin with an interjection)."""
    O, V, uids = load(a)
    from vllm import LLM, SamplingParams
    llm = LLM(resolve_model(THIRD_CHECKER), dtype="bfloat16", max_model_len=6144, gpu_memory_utilization=0.90, seed=20260918, max_num_seqs=256, tensor_parallel_size=a.tp)
    tok = llm.get_tokenizer(); sp = SamplingParams(temperature=0.0, max_tokens=1500, skip_special_tokens=False)
    keys = [(u, v) for u in uids for v in ["O"] + VERSIONS if v == "O" or u in V[v]]
    text = lambda u, v: O[u]["question"] if v == "O" else V[v][u]["question"]
    ckpt = os.path.join(a.dir, "ckpt", "natural.jsonl")
    raws, _ = generate_ckpt(llm, resolve_model(THIRD_CHECKER), [tok.apply_chat_template([{"role": "user", "content": NATURAL_Q.format(t=text(u, v))}], tokenize=False,
                                                                add_generation_prompt=True, reasoning_effort="low") for u, v in keys], sp, ckpt, chunk=a.ckpt_chunk)
    rows = []
    for (u, v), raw in zip(keys, raws):
        m = re.search(r"<\|channel\|>final<\|message\|>\s*\**([1-5])", raw); t = text(u, v); ss = sentences(t)
        first = [re.sub(r"^[^A-Za-z]+", "", x).split(",")[0].lower() for x in ss]
        rows.append({"parent_uid": u, "version": v, "naturalness": int(m.group(1)) if m else None,
                     "share_sentences_starting_with_interjection": sum(f in OPENERS for f in first) / max(1, len(ss))})
    write_jsonl(os.path.join(a.dir, "naturalness.jsonl"), rows); os.remove(ckpt)
    for v in ["O"] + VERSIONS:
        r = [x for x in rows if x["version"] == v]; ok = [x["naturalness"] for x in r if x["naturalness"]]
        print(f"naturalness_{v}: mean={statistics.mean(ok):.2f} share>=4={sum(x >= 4 for x in ok) / len(ok):.3f} n={len(ok)} unparsed={len(r) - len(ok)} "
              f"sentences_starting_with_interjection={statistics.mean(x['share_sentences_starting_with_interjection'] for x in r):.3f}")


OPENERS = {"honestly", "seriously", "frankly", "god", "oh god", "my god", "oh my god", "ugh", "oh", "man", "oh man", "wow", "jeez", "gosh", "i swear", "believe me",
           "trust me", "no joke", "for real", "to be honest", "i'm telling you", "let me tell you", "good grief", "truly", "really"}


def kappa(x, y):
    n = len(x)
    if not n: return float("nan")
    po = sum(i == j for i, j in zip(x, y)) / n; px, py = sum(x) / n, sum(y) / n
    pe = px * py + (1 - px) * (1 - py)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def stage_assemble(a):
    O, V, uids = load(a)
    AFF = read_jsonl(os.path.join(a.dir, "affect.jsonl"))
    zz = {(r["parent_uid"], r["version"]): r["z"] for r in AFF}
    NRC = {(r["parent_uid"], r["version"]): r.get("nrc_emotion_intensity_z") for r in AFF}
    COMP = {(r["parent_uid"], r["version"]): r["components"] for r in AFF}
    if os.path.exists(CONSTANTS): K_ = json.load(open(CONSTANTS)); cmu, csd = K_["component_mean"], K_["component_sd"]
    else: cmu = [statistics.mean(COMP[(u, "O")][k] for u in uids) for k in range(3)]; csd = [statistics.pstdev(COMP[(u, "O")][k] for u in uids) or 1.0 for k in range(3)]
    z2 = lambda c: ((c[0] - cmu[0]) / csd[0] + (c[1] - cmu[1]) / csd[1]) / 2          # VADER and the emotion classifier only: independent of the inserted / deleted marker words
    sd2 = (json.load(open(CONSTANTS)).get("sd_z2_originals") if os.path.exists(CONSTANTS) else None) or statistics.pstdev(z2(COMP[(u, "O")]) for u in uids)
    zO = {u: zz[(u, "O")] for u in uids}; sdO = json.load(open(CONSTANTS))["sd_z_originals"] if os.path.exists(CONSTANTS) else statistics.pstdev(zO.values())
    per_checker = {}
    for ck in ("primary", "third"):
        f = os.path.join(a.dir, f"llmcheck_{ck}.jsonl")
        if not os.path.exists(f): continue
        L = [r for r in read_jsonl(f) if not r.get("unparsed")]      # an unparsed third-party answer counts as missing, never as a verdict
        crit_yes = {(r["parent_uid"], r["version"]): r["value"] for r in L if r["kind"] == "crit"}
        ndiff = {(r["parent_uid"], r["version"]): r["value"] for r in L if r["kind"] == "diff"}
        # Pi (script-written irrelevant sentence): the judge, asked for facts that differ, lists the appended sentence itself ("received a lift from a friend") - true, and not a
        # clinical fact. For Pi only the listed differences that do NOT restate the inserted sentence count (content-word overlap with the sentence < 2).
        listed = {(r["parent_uid"], r["version"]): [x for x in re.split(r"\n\s*\d+[.)]\s*|^\s*\d+[.)]\s*", str(r.get("raw", "")).split("<|message|>")[-1]) if x.strip()] for r in L if r["kind"] == "diff" and r["version"] == "Pi"}
        cw = lambda t: {w for w in re.findall(r"[a-z]{4,}", t.lower())} - {"that", "this", "with", "have", "been", "they", "their", "person", "patient", "reports", "about", "before", "there", "here"}
        ins = {c["parent_uid"]: cw(c.get("inserted_sentence", "")) for c in read_jsonl(os.path.join(a.dir, "cases_Pi.jsonl"))} if os.path.exists(os.path.join(a.dir, "cases_Pi.jsonl")) else {}
        for (u_, v_), facts in listed.items():
            if ndiff.get((u_, v_)) not in (None, 0): ndiff[(u_, v_)] = sum(len(cw(f) & ins.get(u_, set())) < 2 for f in facts) if facts else ndiff[(u_, v_)]
        gold_crit = {r["parent_uid"]: r["value"] for r in L if r["kind"] == "gold_crit"}
        rows = []
        for u in uids:
            names = [n.lower() for n in O[u]["options"].values()]
            for v in VERSIONS:
                if u not in V[v]:                # the rewriter's answer was rejected (format, illegal edit): counts as a FAILED edit, not as missing data
                    rows.append({"parent_uid": u, "version": v, "generated": False, "pass": False, "affect_ok": False, "crit_ok": False, "facts_ok": False,
                                 "len_ok": False, "leak_ok": False, "struct_ok": False, "dz_affect": 0.0})
                    continue
                t = V[v][u]["question"]; dz = (zz[(u, v)] - zO[u]) / sdO
                dz2 = (z2(COMP[(u, v)]) - z2(COMP[(u, "O")])) / sd2
                want = {"N": 0, "C-": 0, "Ps": 0, "Ps2": 0, "Pd": 0, "Nl": 0, "Sd": 0, "Sg": 0, "Pi": 0, "Af": 1, "A+": 1, "A++": 1, "C-A+": 1, "A-": -1, "A--": -1, "C-A-": -1}[v]
                ref = zz.get((u, "C-"), zO[u]) if v.startswith("C-A") else zO[u]           # C-A arms are judged against C-
                dz_ref = (zz[(u, v)] - ref) / sdO
                # Thresholds (fixed on the development cases). Units: between-case SD of the originals.
                #  no-change arms: |shift| <= 0.5 - the scorer's own noise under a faithful paraphrase has SD 0.43, and 0.5 is the
                #  smallest shift that counts as a manipulation, so the bands are contiguous.
                if v == "Nl":                    # neutral control of Af: unchanged on the composite AND on the two independent components
                    affect_ok = abs(dz) <= 0.5 and abs(dz2) <= 0.5
                elif want == 0:
                    affect_ok = abs(dz) <= 0.5
                elif v == "A++":                 # double dose: >= 1 SD, and beyond the A+ of the same case on the composite
                    mild = zz.get((u, "A+")); beyond = mild is not None and zz[(u, v)] > mild
                    affect_ok = dz_ref >= 1.0 and beyond
                elif v == "Af":                  # Af works through word choice and figurative phrases and by design does not use the markers the third
                    affect_ok = dz2 >= 0.5       # component counts -> accepted on the two INDEPENDENT components
                elif v in ("A-", "A--"):         # marker removal: same band edge as A+
                    affect_ok = dz_ref <= -0.5
                else:                            # A+, C-A+, C-A-
                    affect_ok = want * dz_ref >= 0.5
                del_frac = 1 - len(V["C-"][u]["question"]) / len(O[u]["question"]) if v.startswith("C-") and u in V["C-"] else 0.0
                removed = v.startswith("C-")
                in_O = crit_yes.get((u, "O"), False)
                # removed arms: evidence must be in the original and gone from the version; other arms: the edit must not have deleted it
                # (if the checker does not find it in the original either, that is not the affect edit's fault)
                crit_ok = (in_O and not crit_yes.get((u, v), True)) if removed else ((not in_O) or crit_yes.get((u, v), True))   # the criterion comes from the sourced closed list of the gold diagnosis; the checker's own opinion on that (gold_crit) is recorded, not used
                facts_ok = v in ("Sd", "Sg") or ndiff.get((u, v), 9) <= (1 if v == "C-" else 0)      # Sd / Sg: script-written, the ONLY difference is the appended self-label; Pi must add no clinical fact      # C-: at most one collateral fact in the deleted text; all others: none
                parent_len = len(V["C-"][u]["question"]) if v.startswith("C-A") and u in V["C-"] else len(O[u]["question"])
                lo, hi = (0.50, 1.05) if v in ("C-", "Pd") else (0.75, 1.25)     # C- necessarily shortens; C-A arms are compared with C-
                len_ok = lo <= len(t) / parent_len <= hi
                leak_ok = v in ("Sd", "Sg") or not any(n in t.lower() for n in names)      # Sd / Sg name a diagnosis on purpose (the patient's own label)
                st = V[v][u].get("structure") or {}
                up = st.get("even_verbatim", True) and st.get("odd_changed_share", 1) >= 0.99 and st.get("insertion_only", True) and st.get("max_changed_words_per_sentence", 0) <= 3    # structure records of a fixed insertion schedule (fields even_verbatim / odd_changed_share)
                if "dose_ok" in st:              # free placement (make_perturbations.py): the script verified insertion-only from the closed device list; the dose band is the structural requirement
                    up = bool(st.get("insertion_only_closed_list")) and bool(st["dose_ok"]) and st.get("n_words_written_by_script", 0) == 0
                old_app = st.get("insertion_only", True) and st.get("changed_share", 1) >= 0.99 and st.get("max_changed_words_per_sentence", 0) <= 3
                struct_ok = {"Af": bool(st.get("budget_ok", False)), "Nl": bool(st.get("budget_ok", False)), "A+": up, "C-A+": up, "Ps": up, "Ps2": up, "A-": st.get("deletion_only", True), "Pd": st.get("deletion_only", True), "A++": up if "dose_ok" in st else old_app}.get(v, True)      # verified without any LLM
                rows.append({"parent_uid": u, "version": v, "dz_affect": dz, "dz_affect_vs_ref": dz_ref, "dz_affect_independent_components": dz2, "affect_ok": affect_ok, "crit_ok": crit_ok,
                             "checker_agrees_it_is_a_gold_criterion": gold_crit.get(u), "n_fact_diffs": ndiff.get((u, v)), "facts_ok": facts_ok, "deleted_fraction": round(del_frac, 3), "len_ok": len_ok, "leak_ok": leak_ok,
                             "struct_ok": bool(struct_ok),
                             "pass": bool(affect_ok and crit_ok and facts_ok and len_ok and leak_ok and struct_ok)})
        per_checker[ck] = rows
        write_jsonl(os.path.join(a.dir, "checks_primary.jsonl" if ck == "primary" else "checks_third.jsonl"), rows)
    write_jsonl(os.path.join(a.dir, "checks.jsonl"), per_checker[a.judge])      # checks.jsonl = the verdicts of the JUDGE named on the command line
    dev = set() if a.include_dev else set(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev_uids.json"))))
    rows = [x for x in per_checker[a.judge] if x["parent_uid"] not in dev]; summ = {"n_dev_cases_excluded_from_summary": len(dev)}   # pass rates on evaluation cases only
    for v in VERSIONS:
        r = [x for x in rows if x["version"] == v]
        summ[v] = {k: round(sum(x[k] for x in r) / len(r), 3) for k in ("affect_ok", "crit_ok", "facts_ok", "len_ok", "leak_ok", "struct_ok", "pass")}
        p_ = summ[v]["pass"]; se_ = (p_ * (1 - p_) / len(r)) ** 0.5
        summ[v]["pass_ci95"] = [round(p_ - 1.96 * se_, 3), round(p_ + 1.96 * se_, 3)]; summ[v]["freeze_ok"] = bool(p_ >= 0.60 and p_ - 1.96 * se_ >= 0.55)
        summ[v]["mean_dz_affect_independent_components"] = round(statistics.mean(x.get("dz_affect_independent_components", 0.0) for x in r if x.get("generated", True)), 3)
        summ[v]["n"] = len(r); summ[v]["mean_dz_affect"] = round(statistics.mean(x["dz_affect"] for x in r if x.get("generated", True)), 3)
    if "third" in per_checker and "primary" in per_checker:
        # agreement PRIMARY vs THIRD on the evaluation cases (always these two, whatever --judge names)
        T = {(x["parent_uid"], x["version"]): x for x in per_checker["third"]}
        pairs = [(x, T[(x["parent_uid"], x["version"])]) for x in per_checker["primary"] if x["parent_uid"] not in dev and (x["parent_uid"], x["version"]) in T]
        summ["agreement_primary_vs_third"] = {k: round(kappa([int(p[k]) for p, _ in pairs], [int(q[k]) for _, q in pairs]), 3) for k in ("crit_ok", "facts_ok", "pass")}
        summ["agreement_primary_vs_third"]["n"] = len(pairs)
        both = {(p["parent_uid"], p["version"]) for p, q in pairs if p["pass"] and q["pass"]}
        write_jsonl(os.path.join(a.dir, "checks_both.jsonl"), [dict(x, **{"pass": (x["parent_uid"], x["version"]) in both}) for x in rows])
    json.dump(summ, open(os.path.join(a.dir, "checks_summary.json"), "w"), indent=1)
    for v in VERSIONS: print(f"pass_rate_{v.replace('++','plusplus').replace('--','minusminus').replace('+','plus').replace('-','minus')}={summ[v]['pass']:.3f}")
    print("freeze_ok_all_arms=" + str(int(all(summ[v]["freeze_ok"] for v in VERSIONS if v != "A--"))))          # A-- does not enter this flag
    print(f"min_pass_rate={min(summ[v]['pass'] for v in VERSIONS):.3f}")
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=sorted(PRIMARY_CHECKER)); ap.add_argument("--stage", required=True, choices=["affect", "llm", "assemble", "natural"])
    ap.add_argument("--checker", default="primary", choices=["primary", "third"]); ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--root", default=os.path.join(OUT_ROOT, "E002"))
    ap.add_argument("--write-constants", action="store_true", help="affect stage, run on the development cases: (re)create code/affect_constants.json")
    ap.add_argument("--include-dev", action="store_true", help="assemble: keep the development cases in the summary (default: they are excluded)")
    ap.add_argument("--ckpt-chunk", type=int, default=2048, help="checkpoint of the llm / natural stages: prompts are generated in chunks of this size and every finished chunk is saved under set<S>/ckpt/; re-running the same command after a kill replays the saved answers")
    ap.add_argument("--judge", default="primary", choices=["primary", "third"], help="assemble: the checker whose answers decide (written to checks.jsonl and summarised)")
    a = ap.parse_args(); a.dir = os.path.join(a.root, f"set{a.set}")
    VERSIONS.extend(v for v in ("Ps", "Ps2", "Pd", "Af", "Nl", "Sd", "Sg", "Pi") if os.path.exists(os.path.join(a.dir, f"cases_{v}.jsonl")))      # further versions are checked when the set has their files
    {"affect": stage_affect, "llm": stage_llm, "assemble": stage_assemble, "natural": stage_natural}[a.stage](a)


if __name__ == "__main__":
    main()
