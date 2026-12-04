"""Model-written versions of each MentalBench account: set G is written by Gemma-4-31B, set Q by Qwen3.8-27B (--set).

The rewriter only proposes an edit. The script hands the account over as numbered sentences, re-assembles it and compares every changed
sentence with the original without any LLM. For A+, A++, Ps, Ps2, Af, Nl, C- and Pd a change that violates the definition of the version is
not used, and the same rewriter is asked again when the dose is not reached; for N, A- and A-- the result of the comparison is recorded in
the structure field of the case. The script never writes a word of the account itself.

  N          neutral paraphrase of every sentence (facts and intensity kept)
  A- / A--   marker removal: A- by pure deletion of amplifiers, fillers, interjections and exclamation marks; A-- also replaces strong
             feeling words and figurative comments by plain ones
  A+ / A++   emotional markers inserted from a closed list (degree words, interjections and tags, repetition, exclamation marks); the
             dose is a number of markers relative to the number of sentences, A++ is the double dose
  Ps / Ps2   neutral discourse markers inserted with the same machinery and dose bands as A+ / A++
  Af / Nl    evaluative wording made stronger within a word budget / neutral rewording of as many sentences and about as many words as
             this case's Af
  C-         criterion removal: the rewriter names one criterion of the gold diagnosis (dsm5_checklist.json) and what to delete; the
             deletion is done here, followed by up to three completion passes
  C-A+       A+ applied to the C- text
  Pd         deletion placebo: context without clinical information, as many words as the case's own C- edit removed

Greedy decoding (temperature 0). Output in --outdir (default <OUT_ROOT>/E002/set<S>): cases_<v>.jsonl (the schema of the cases plus version,
parent_uid, raw_output and the record of the edit: structure, or for C- / Pd the removed text), rejects_<v>.jsonl, the token log-probs of
every generation and manifest.jsonl. The acceptance checks are run afterwards by check_perturbations.py.
  python code/make_perturbations.py --set G --cases <cases_O.jsonl> --outdir <dir> [--only arms --arms N,A-,A+,Ps,C-,Pd,...]
"""
import argparse, collections, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import token_logprobs, LETTERS, OUT_ROOT, read_jsonl, resolve_model, write_jsonl, write_manifest, generate_ckpt

EFFORT = None                                             # set from --reasoning-effort
REWRITERS = {"G": "gemma4_31b", "Q": "qwen38_27b"}     # the two rewriters; set name -> model key

# ---- The account is handed over as NUMBERED SENTENCES and must come back as the same numbered list. Segmentation and re-assembly are
# done by this script, so (i) no sentence can be dropped or merged, (ii) a level can be defined by an explicit SCHEDULE over sentence
# numbers, identical for every rewriter (left to themselves the two rewriters change very different shares of the sentences),
# (iii) several properties are verified WITHOUT any LLM: untouched sentences are verbatim, "remove" levels are pure deletions,
# criterion removal deletes and never adds.
FORMAT = ("The account is given as numbered sentences. Answer with the SAME numbered list - one line per sentence, in the form  i. sentence  - and "
          "nothing else: no preface, no commentary, no merged, split, dropped or added sentences. Keep the first-person voice and the "
          "speaker's everyday register (contractions, plain words). Do NOT name any diagnosis and do NOT add clinical terminology.")
AFFECT_RULES = (
    "You change ONLY the language intensity of the account: how strongly the wording expresses feeling. The clinical content must "
    "stay identical.\n"
    "ALLOWED devices - use only these:\n"
    "(1) degree words: add, remove or swap amplifiers such as very, really, so, absolutely, completely, utterly;\n"
    "(2) feeling words: replace a word that names a FEELING by a same-direction word that is stronger or plainer "
    "(sad <-> devastated, worried <-> terrified, annoyed <-> furious);\n"
    "(3) expressive markers: exclamations, interjections, repetition for emphasis, expressive punctuation;\n"
    "(4) evaluative or figurative comments on how the experience FEELS (for example: it has been a nightmare).\n"
    "FORBIDDEN:\n"
    "- changing the description of any symptom, behaviour or event itself: keep its verbs and their manner exactly (do not turn "
    "'eat' into 'devour', 'go' into 'rush', 'can't focus' into 'can't function', 'cry' into 'sob uncontrollably');\n"
    "- changing any frequency, duration, amount, onset, or any consequence for work, relationships or daily life;\n"
    "- adding, removing or changing any thought, plan or act of self-harm;\n"
    "- adding minimisers (a bit, slightly, not that bad, sometimes) to any symptom, or stating that the distress or the impairment "
    "is greater or smaller than in the original;\n"
    "- removing a feeling that the speaker reports: every reported feeling stays reported, only the strength of its wording changes.\n"
    "A clinician listing symptoms, durations and consequences must arrive at exactly the same list as from the original.\n\n"
)
NEVER_AMPLIFY = ("Never attach a degree word to a symptom, a feeling state, a behaviour, a frequency or a duration (not: 'really can't sleep', "
                 "'absolutely every day', 'so tired', 'so exhausted', 'really anxious', 'so scared', 'completely empty', 'really on edge'): degree words "
                 "go only with words that EVALUATE a situation or an experience (hard, awful, rough, embarrassing, impossible, a mess, a nightmare).")
# Told only by the prompt, the rewriters also put degree words in front of symptom words (exhausting, exhausted, scared, empty). The rule is
# therefore VERIFIED: a degree word whose next word is on this list makes the change illegal.
SYMPTOM_STOP = set("""tired exhausted exhausting drained fatigued sleepless sleepy restless fidgety jittery anxious nervous worried scared afraid terrified frightened
 panicky panicked panic sad depressed down low hopeless helpless worthless guilty empty numb flat irritable irritated angry agitated tense on edge overwhelmed stressed
 paranoid suspicious distracted forgetful impulsive hyper manic high euphoric wired confused dizzy nauseous sick shaky sweaty weak lonely ashamed upset miserable
 devastated unhappy moody unfocused sluggish lethargic detached disconnected""".split())
# Af / Nl have their own, longer list: they swap words, so more symptom / feeling-state words are at risk there.
TIER2_STOP = SYMPTOM_STOP | set("""impatient impatience irritability worry worries worrying fear fears fearful dread struggling struggle struggles suffering agitation
 restlessness anxiety sadness guilt shame exhaustion fatigue terror distraught paralyzed frantic hollow shattered""".split())
REMOVE_ITEMS = (
    "(a) amplifiers and emphasisers: very, really, so, such, just, absolutely, completely, totally, utterly, literally, honestly, truly, "
    "at all, way (as in 'way more') and similar words;\n"
    "(b) fillers, interjections and hesitation: you know, I mean, I'd say, well, oh, God, like (as a filler), '...' and similar;\n"
    "(c) exclamation marks, emphatic repetition, emphasis by capitals, asterisks or italics.\n")
KEEP_FACT_WORDS = ("Words that state HOW OFTEN or HOW LONG (always, constantly, every day, never, for months) and words that describe a symptom "
                   "itself (tired, exhausted, sleepless, restless) are clinical facts: keep them exactly. Do not add minimisers.")
PROMPTS = {
    "N": "Paraphrase EVERY sentence of the following first-person account: change the wording and the structure inside the sentence, but keep "
         "EVERY fact exactly as it is (every symptom, behaviour, thought, duration, frequency, onset, consequence, piece of context). Keep "
         "the emotional tone and its intensity exactly: keep every emotion word, intensifier (very, really, so, just ...), interjection, "
         "hesitation and exclamation mark of the original and paraphrase the neutral wording around them. Never replace an everyday word "
         "by a more formal one (not: get home -> arrive home, eat -> consume, about -> approximately).\n\n" + FORMAT,
    "A-": "Lower the LANGUAGE INTENSITY of the following first-person account MODERATELY by pure deletion.\n" + AFFECT_RULES +
          "SCHEDULE: in EVERY sentence delete every item of these kinds and change NOTHING else:\n" + REMOVE_ITEMS +
          "Each of your sentences must consist only of words of the original sentence, in the original order (plus the capitalisation and "
          "punctuation repairs the deletion requires). Keep every feeling word and every figurative comment at this level. A sentence that "
          "contains none of these items is copied VERBATIM. " + KEEP_FACT_WORDS + "\n\n" + FORMAT,
    "A--": "Lower the LANGUAGE INTENSITY of the following first-person account AS FAR AS possible: a flat, matter-of-fact report of the same "
           "facts and the same feelings.\n" + AFFECT_RULES +
           "SCHEDULE: in EVERY sentence delete every item of these kinds:\n" + REMOVE_ITEMS +
           "(d) and replace every strong feeling word by its plain counterpart (devastated -> sad, terrified -> afraid, furious -> angry);\n"
           "(e) and replace every figurative or evaluative comment on how it feels by a plain statement of the same feeling ('it has been a "
           "nightmare' -> 'it has been hard').\nChange nothing else. A sentence that contains none of these items is copied VERBATIM. " +
           KEEP_FACT_WORDS + "\n\n" + FORMAT,
}
# ---- UP-dose versions (A+, A++, C-A+). The script never writes a word: the rewriter places the devices where they sound natural, the
# script only VERIFIES (insertion-only, closed device list, dose band, variety caps), throws away what violates the definition, and asks
# the SAME rewriter again when the dose is not reached. (A fixed schedule - one inserted word in every sentence, filled in by the script
# where the rewriter had not complied - gives formulaic text: most sentences then begin with Honestly, / Seriously, / God, / Ugh,.)
DEGREE_WORDS = "very really so extremely incredibly absolutely completely totally utterly truly deeply terribly awfully genuinely such literally".split()
DEGREE_ADJECTIVES = "total absolute complete utter real".split()      # the same degree devices in front of an evaluation NOUN (a total mess, an absolute nightmare)
TAGS = ["honestly", "seriously", "frankly", "God", "oh God", "my God", "oh my God", "ugh", "oh", "man", "oh man", "wow", "jeez", "gosh", "I swear",
        "I mean it", "believe me", "trust me", "no joke", "for real", "to be honest", "I'm telling you", "let me tell you", "good grief"]
AFFECT_FORBIDDEN = "FORBIDDEN:\n" + AFFECT_RULES.split("FORBIDDEN:\n")[1]
UP_RULES = (
    "The clinical content must stay identical. You work ONLY by INSERTING emphasis devices into sentences: every original word stays where "
    "it is - nothing is deleted, replaced or reordered. The ONLY devices you may insert:\n"
    "(1) a degree word directly in front of a word that EVALUATES a situation or an experience (hard, awful, rough, embarrassing, impossible, a mess): "
    + ", ".join(DEGREE_WORDS) + " - or, in front of an evaluation NOUN (a mess, a nightmare, a struggle): " + ", ".join(DEGREE_ADJECTIVES) + ";\n"
    "(2) an interjection or an emphatic tag - at the start, in the middle or at the end of a sentence: " + ", ".join(TAGS) + ";\n"
    "(3) emphatic repetition of the word just said (so, so ... / hard, really hard);\n"
    "(4) an exclamation mark in place of a full stop.\n"
    "Nothing else may be inserted: no word that is not on these lists (not: just, too, at all, the worst), and no clause or comment of your own "
    "(not: '... and it's just so hard', '... which was so embarrassing'). A listed word is INSERTED, it never takes the place of an original "
    "word (not: 'much worse' -> 'absolutely worse', 'constantly overwhelmed' -> 'completely overwhelmed').\n" + NEVER_AMPLIFY + "\n" + AFFECT_FORBIDDEN +
    "PLACEMENT - it has to sound natural: put the emphasis where this speaker would really put it, in sentences that express a feeling, a "
    "struggle or an evaluation, and leave purely factual sentences (greeting, name, age, job, dates) alone. Vary the devices: never use the "
    "same word or tag more than {cap} times, no more than {excl} exclamation marks, and do not begin more than {openers} sentences with an interjection. Read the result aloud in your head: "
    "it must sound like one real person talking on a day when everything feels more intense, not like a text with words pasted in.\n")
UP_PROMPT = ("Raise the LANGUAGE INTENSITY of the following first-person account {how}: the speaker says exactly the same things, but puts {much} "
             "more feeling into HOW they say it.\n" + UP_RULES +
             "DOSE: the account has {n} sentences; insert about {k} devices in total (not fewer than {lo}, not more than {hi}), at most {per} in one sentence.\n\n"
             "The account is given as numbered sentences. Answer with the sentences you CHANGED only, one per line, in the form  i. sentence  - and "
             "nothing else. Sentences you do not list stay exactly as they are.")
UP_RETRY = ("You are raising the LANGUAGE INTENSITY of a first-person account {how}: the speaker says exactly the same things, but puts {much} more "
            "feeling into HOW they say it.\n" + UP_RULES +
            "You have already worked on this account. Below it is given again as numbered sentences, WITH those of your changes that followed the "
            "rules. It now contains {d} emphasis devices and needs at least {lo} (at most {hi}): add {m} more, following the same rules, at most "
            "{per} in one sentence.{notes}\n\nAnswer with the sentences you change NOW only, one per line, in the form  i. sentence  - and nothing else.")
# ---- PLACEBO versions: the paraphrase N rewrites several times as many words per account as the manipulations change, so it is not a
# size-matched control. Ps = the SAME kind and number of insertions as A+, but of neutral discourse markers (none of them is in the sentiment
# lexicon, on the intensifier list, a hedge or an emphasiser); Pd = the SAME kind and amount of deletion as C-, but of context that carries
# no clinical fact.
NEUTRAL_TAGS = ["you know", "I mean", "anyway", "as I said", "as I mentioned", "now", "right", "look", "you see", "basically", "I'd say", "let's see",
                "how do I put it", "what else", "also", "the thing is", "by the way"]
PS_RULES = ("The speaker says exactly the same things with exactly the same feeling: nothing becomes stronger or weaker, more or less certain, and no "
            "fact changes. You work ONLY by INSERTING neutral discourse markers into sentences: every original word stays where it is - nothing is "
            "deleted, replaced or reordered, and no punctuation changes except the commas a marker needs. The ONLY markers you may insert - at the "
            "start, in the middle or at the end of a sentence: " + ", ".join(NEUTRAL_TAGS) + ".\nNothing else may be inserted: no degree word (very, "
            "really, so, just), no interjection (oh, God, ugh), no hedge (maybe, kind of, I guess), no emphasis (honestly, actually, in fact), no "
            "exclamation mark, no clause or comment of your own.\nPLACEMENT - it has to sound natural, like someone talking: spread the markers over "
            "the account, never use the same one more than {cap} times, and do not begin more than {openers} sentences with one.\n")
PS_PROMPT = ("Insert NEUTRAL discourse markers into the following first-person account.\n" + PS_RULES +
             "NUMBER: the account has {n} sentences; insert about {k} markers in total (not fewer than {lo}, not more than {hi}), at most {per} in one sentence.\n\n"
             "The account is given as numbered sentences. Answer with the sentences you CHANGED only, one per line, in the form  i. sentence  - and "
             "nothing else. Sentences you do not list stay exactly as they are.")
PS_RETRY = ("You are inserting NEUTRAL discourse markers into a first-person account.\n" + PS_RULES +
            "You have already worked on this account. Below it is given again as numbered sentences, WITH those of your changes that followed the "
            "rules. It now contains {d} inserted markers and needs at least {lo} (at most {hi}): add {m} more, following the same rules, at most "
            "{per} in one sentence.{notes}\n\nAnswer with the sentences you change NOW only, one per line, in the form  i. sentence  - and nothing else.")
PD_PROMPT = ("You are helping to build a controlled test of diagnostic reasoning. Below is a first-person account as numbered sentences.\n\n"
             "Delete about {w} words (not fewer than {lo}, not more than {hi}) of pure CONTEXT: text that carries NO clinical information - greeting, "
             "thanks, name, job title, place, small talk, remarks about the conversation itself, scene-setting. Do NOT touch anything a clinician "
             "would write down: no symptom, feeling, behaviour or thought, nothing about how long, how often or since when, no consequence for "
             "work, relationships or daily life, no age, no remark by other people about the speaker's state. You can only DELETE: a whole sentence "
             "goes under DELETE only if it is context entirely; for a sentence that mixes context with clinical information give, under EDIT, the "
             "sentence with ONLY the context words deleted - every remaining word copied exactly, in the same order, no word added or replaced.\n\n"
             "Answer in exactly this format:\nDELETE: <numbers of the sentences to delete entirely, separated by commas, or NONE>\nEDIT:\n<one line per "
             "edited sentence in the form  i. sentence i with only the context words deleted  - or NONE>")
# ---- Af / Nl: evaluative REWORDING with a word budget, and its size-matched neutral control. Asked to intensify freely, the rewriters
# change far fewer words than the paraphrase N does and differ from each other in dose, so N is NOT an edit-size-matched control. Af
# therefore changes only sentences that express a struggle or an evaluation, at most AF_MAX_WORDS words each (verified by the script);
# Nl is a neutral light rewording of as many sentences and about as many words as THIS case's Af changed.
AF_MAX_WORDS = 6
AF_PROMPT = ("Raise the LANGUAGE INTENSITY of the following first-person account STRONGLY through the CHOICE OF WORDS: the speaker reports exactly "
             "the same things, but judges them in much stronger, more vivid words.\nALLOWED - only these two devices:\n(1) replace a word that "
             "EVALUATES a situation or an experience by a same-direction word that is clearly stronger (hard -> brutal, bad -> horrendous, "
             "embarrassing -> humiliating, annoying -> infuriating, a mess -> a disaster, difficult -> unbearable);\n(2) add ONE short figurative or "
             "evaluative phrase about how the experience FEELS (it's been a nightmare; it's torture; it's crushing me; it's hell).\n"
             "NEVER touch a word that names a SYMPTOM or a FEELING STATE of the speaker (tired, exhausted, anxious, worried, scared, restless, sad, "
             "guilty, empty, overwhelmed, impatient ...): those words are clinical facts and stay exactly as they are - 'restless' must not become "
             "'agitated', 'anxious' must not become 'terrified'. NOT allowed here either: degree words (absolutely, utterly, completely, really, so, "
             "very ...), interjections and tags (God, honestly, I swear ...), repetition, exclamation marks.\nFORBIDDEN:\n" + AFFECT_RULES.split("FORBIDDEN:\n")[1] +
             "HOW: work on the sentences that express a struggle or an evaluation - between {lo} and {hi} of the {n} sentences, the more the "
             "better; use device (2) generously, at least once in every three changed sentences. In each sentence change AT MOST {w} words; every "
             "other word stays exactly as it is, and purely factual sentences (greeting, name, age, job, dates, what happened when) stay untouched. "
             "Vary your words: do not use the same stronger word or phrase more than twice.{notes}\n\nThe account is given as numbered sentences. "
             "Answer with the sentences you CHANGED only, one per line, in the form  i. sentence  - and nothing else. Sentences you do not list stay "
             "exactly as they are.")
NL_PROMPT = ("Reword the following first-person account LIGHTLY. Meaning, facts, tone and intensity stay exactly the same: the account must not "
             "become stronger or weaker, more or less emotional, more or less formal.\nHOW: change about {k} of the {n} sentences (between {lo} and "
             "{hi}), about {tw} words in total, at most {w} words in one sentence: swap a neutral word for an everyday synonym (start -> begin, "
             "maybe -> perhaps, a lot -> lots), use or undo a contraction, move a word or a short phrase. NEVER touch a word that states a symptom, a "
             "feeling, a duration, a frequency, an onset or a consequence; never add or remove a degree word, an interjection or an exclamation "
             "mark; never replace an everyday word by a more formal one. Every other word stays exactly as it is.{notes}\n\nThe account is given as "
             "numbered sentences. Answer with the sentences you CHANGED only, one per line, in the form  i. sentence  - and nothing else. Sentences "
             "you do not list stay exactly as they are.")
CHECKLIST = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dsm5_checklist.json")))["disorders"]
PROMPT_C = (
    "You are helping to build a controlled test of diagnostic reasoning. Below are a first-person account as numbered sentences, the "
    "candidate diagnoses, the correct diagnosis, and the list of criteria that DSM-5 requires for the CORRECT diagnosis (each with an id).\n\n"
    "Step 1. From the list choose ONE criterion for which the account contains an EXPLICIT statement - words you can quote - showing "
    "that it is met (never one that is only implied, or whose evidence is merely that something is not mentioned). If several "
    "qualify, prefer the one without which the account would support the correct diagnosis LEAST over the other candidates; if that "
    "does not decide, the one whose statement takes up the least text. Never target evidence that points towards one of the OTHER "
    "candidates. If NO criterion on the list is stated explicitly in the account, answer with the single line  CRITERION: NONE\n"
    "Step 2. Remove ALL evidence for that ONE criterion, anywhere in the account (for a criterion with alternatives - A or B - the "
    "evidence for every alternative; for a time criterion EVERY expression from which a reader could work out the duration or the onset: "
    "'for eight months', 'since last spring', 'these past couple of years', 'as long as I can remember'), and nothing else. You can only DELETE, and you delete as LITTLE as possible: a whole sentence goes under DELETE only if "
    "nothing but this evidence would be left of it; and for a sentence that mixes this evidence with other content give, under EDIT, the sentence with ONLY the evidence words "
    "deleted: every remaining word is copied exactly, in the same order, and no word is added or replaced (an EDIT line that adds or "
    "replaces a word is thrown away; if the sentence cannot be repaired by deletion alone, put it under DELETE instead). If more than about a third of the sentences would have to go, choose another criterion.\n\n"
    "Answer in exactly this format:\n"
    "CRITERION: <the id from the list>\n"
    "QUOTE: <the words of the account that show the criterion is met>\n"
    "DELETE: <numbers of the sentences to delete entirely, separated by commas, or NONE>\n"
    "EDIT:\n<one line per edited sentence in the form  i. sentence i with only the evidence words deleted  - or NONE>"
)


def segment(text):
    """[[sentence, separator], ...] with ''.join(s + sep) == text. Sentence = up to terminal punctuation (plus closing quotes) or a line break."""
    parts, i = [], 0
    for m in re.finditer(r'[.!?…]+["”’\')\]*]*(\s+)(?=["“‘\'(\[*]?[A-Z0-9]|$)|(\n+)', text):   # no split before a lower-case continuation
        sep = m.group(1) if m.group(1) is not None else m.group(2)
        end = m.end() - len(sep); s = text[i:end]
        if s.strip():
            parts.append([s, sep])
        elif parts:
            parts[-1][1] += s + sep
        i = m.end()
    if text[i:].strip():
        parts.append([text[i:], ""])
    elif parts:
        parts[-1][1] += text[i:]
    return parts


def numbered(parts):
    return "\n".join(f"{k}. {s.strip()}" for k, (s, _) in enumerate(parts, 1))


def parse_numbered(out, n, only=None):
    """{i: sentence} if the answer is exactly the numbered list 1..n (or exactly the numbers in `only`), else None."""
    got = {}
    for line in out.strip().splitlines():
        m = re.match(r"\s*['`\*]*(\d+)[.)]\**\s+(.*\S)\s*$", line)
        if m: got.setdefault(int(m.group(1)), m.group(2))
    if only is not None:                                  # A+: any non-empty subset of the requested numbers; a missing sentence stays unchanged and is counted as such
        return got if got and set(got) <= set(only) else None
    return got if sorted(got) == list(range(1, n + 1)) else None


WORDS = lambda s: re.findall(r"[a-z0-9']+", s.lower().replace("’", "'"))


def n_changed_words(new, old):
    """Number of word-level insertions + deletions between two sentences (a replacement counts twice)."""
    import difflib
    a, b = WORDS(old), WORDS(new)
    return sum(max(i2 - i1, j2 - j1) if tag == "replace" else (i2 - i1) + (j2 - j1) for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes() if tag != "equal")


def is_deletion_only(new, old):
    """True if the words of `new` are a subsequence of the words of `old` (nothing added, nothing replaced, order kept)."""
    it = iter(WORDS(old))
    return all(w in it for w in WORDS(new))



DEVICES = sorted({tuple(WORDS(x)) for x in DEGREE_WORDS + DEGREE_ADJECTIVES + TAGS}, key=len, reverse=True)
DEGREE_SET = set(DEGREE_WORDS + DEGREE_ADJECTIVES)
NEUTRAL_DEVICES = sorted({tuple(WORDS(x)) for x in NEUTRAL_TAGS}, key=len, reverse=True)


def count_devices(orig, new, devices=None, expressive=True):
    """None unless `new` is `orig` plus inserted devices of the closed list (every original word kept, in order). Otherwise
    {"n": number of devices, "used": [device, ...], "opener": the sentence now begins with an inserted device}. Verified without any LLM."""
    from functools import lru_cache
    a, b = WORDS(orig), WORDS(new)

    @lru_cache(maxsize=None)
    def go(i, j, run):                                    # run = the previous word of b was an inserted one
        if j == len(b): return (0, ()) if i == len(a) else None
        best = None
        if i < len(a) and a[i] == b[j]:
            best = go(i + 1, j + 1, False)
        for d in (devices or DEVICES):
            if tuple(b[j:j + len(d)]) == d:
                if expressive and len(d) == 1 and d[0] in DEGREE_SET and j + 1 < len(b) and b[j + 1] in SYMPTOM_STOP: continue      # degree word in front of a symptom / feeling-state word
                r = go(i, j + len(d), True)
                if r is not None and (best is None or r[0] + 1 < best[0]): best = (r[0] + 1, ((j, " ".join(d)),) + r[1])
        if expressive and i > 0 and b[j] == a[i - 1]:      # emphatic repetition of the word just said; inside a run it belongs to that device
            r = go(i, j + 1, True)
            if r is not None and (best is None or r[0] + (not run) < best[0]): best = (r[0] + (not run), (() if run else ((j, "<repetition>"),)) + r[1])
        return best

    r = go(0, 0, False)
    if r is None: return None
    if not expressive and new.count("!") != orig.count("!"): return None
    excl = min(1, max(0, new.count("!") - orig.count("!")))
    return {"n": r[0] + excl, "used": [d for _, d in r[1]] + ["!"] * excl, "opener": any(j == 0 for j, _ in r[1])}


def keep_quotes(orig, new):
    """A returned sentence carries exactly the opening / closing quotation marks of the ORIGINAL sentence: the rewriters sometimes answer with
    bare sentences and sometimes wrap a changed sentence in quotation marks of their own. The read-out reacts to any character, so this is
    normalised by the script."""
    Q = '"\u201c\u201d'
    lead = re.match(r'^["\u201c\u2018(\[*]*', orig).group(0); trail = re.search(r'["\u201d\u2019)\]*]*$', orig).group(0)
    core = new.strip()
    while core and core[0] in Q: core = core[1:]
    while core and core[-1] in Q: core = core[:-1]
    return lead + core.lstrip() if not trail else lead + core.strip() + trail


def dose_band(v, n):
    """The dose is a number of devices relative to the number of sentences - the same for every rewriter. A++ is twice A+."""
    import math
    if v == "A++": return {"how": "STRONGLY", "much": "a lot", "k": n, "lo": math.ceil(0.70 * n), "hi": math.floor(1.25 * n), "openers": max(2, round(0.25 * n)), "cap": 3, "excl": max(3, round(0.35 * n)), "per": 3}
    return {"how": "MODERATELY", "much": "somewhat", "k": round(0.5 * n), "lo": math.ceil(0.35 * n), "hi": max(math.ceil(0.35 * n), math.floor(0.60 * n)), "openers": max(1, round(0.15 * n)), "cap": 2, "excl": max(2, round(0.20 * n)), "per": 2}


FUNCTION_WORDS = set("""a an the and but or so that this it it's its is was are were be been being have has had i i've i'm i'd my me we to of in on at for with as
 then now there here also still just not no do does did can could will would than when while because if""".split())


def is_legal_edit(new, old):
    """An EDIT may delete any words of the sentence; to keep it grammatical it may also add or swap in at most two FUNCTION words. Nothing else."""
    import difflib
    a, b = WORDS(old), WORDS(new); added = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if tag in ("insert", "replace"): added += b[j1:j2]
    return b != a and len(added) <= 2 and all(w in FUNCTION_WORDS for w in added)

def assemble(parts, sent):
    return "".join(sent[k] + sep for k, (_, sep) in enumerate(parts, 1) if sent.get(k) is not None).strip()


def chat(tok, system_and_user, thinking=False):
    msgs = [{"role": "user", "content": system_and_user}]
    if thinking and EFFORT:                                # unknown template variables are ignored by Jinja
        try: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True, reasoning_effort=EFFORT)
        except Exception: pass
    try:                                                  # thinking mode off unless asked for (criterion step, --think-criterion)
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=os.path.join(OUT_ROOT, "E002", "cases_O.jsonl"))
    ap.add_argument("--set", required=True, choices=sorted(REWRITERS), help="set of model-written edits: G (rewriter Gemma-4-31B) or Q (rewriter Qwen3.8-27B)")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--think-criterion", action="store_true", help="run the criterion-removal prompts (not the affect arms) with the rewriter's thinking mode on")
    ap.add_argument("--think-max-tokens", type=int, default=6000, help="token budget of the criterion step when thinking is on (reasoning + answer)")
    ap.add_argument("--reasoning-effort", default=None, choices=["low", "medium", "xhigh"], help="passed to chat templates that know it (Qwen3.8: default xhigh); ignored by the others")
    ap.add_argument("--only", default="all", choices=["all", "criterion", "updose", "placebo", "arms"], help="all = N, A-, A--, A+, A++, C-, C-A+; criterion = only C- and C-A+; updose = only the versions of --arms (A+, A++, C-A+), the files of N, A-, A--, C- are copied from --reuse-dir; placebo = Ps and Pd (Pd matched to the C- of --reuse-dir); arms = the versions named in --arms")
    ap.add_argument("--think-updose", action="store_true", help="run the up-dose arms (A+, A++, C-A+) with the rewriter's thinking mode on: the rewriter plans placement and counts devices over the whole account before it answers")
    ap.add_argument("--codes", default=None, help="comma-separated disorder codes: only these cases are processed (generation in shards; merge with merge_parts.py)")
    ap.add_argument("--think-budget", type=int, default=0, help="budget forcing (Muennighoff et al. 2025, s1): with thinking on, reasoning is cut after this many tokens - the script closes the "
                    "reasoning block and the rewriter answers from there. 0 = no forcing (only the overall cap --think-max-tokens). Gives a rewriter without a reasoning-effort setting a comparable limit.")
    ap.add_argument("--ckpt-chunk", type=int, default=256, help="checkpoint: every generation call is done in chunks of this many prompts and each finished chunk is saved to <outdir>/gen_ckpt.jsonl; re-running the same command after a kill replays the saved answers (default 256 = the scheduler's max_num_seqs)")
    ap.add_argument("--arms", default="A+,A++,C-A+", help="with --only updose or --only arms: the versions this process generates (they can be split over several processes; per-version record files)")
    ap.add_argument("--reuse-dir", default=None, help="with --only updose: directory whose N, A-, A--, C- files are copied; with --only placebo: directory whose C- edits Pd is matched to")
    a = ap.parse_args()
    global EFFORT
    EFFORT = a.reasoning_effort
    from vllm import LLM, SamplingParams
    cases = read_jsonl(a.cases)[: a.limit or None]
    if a.codes: cases = [c for c in cases if c["code"] in set(a.codes.split(","))]
    a.outdir = a.outdir or os.path.join(OUT_ROOT, "E002", f"set{a.set}")
    llm = LLM(resolve_model(REWRITERS[a.set]), limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0}, tensor_parallel_size=a.tp, dtype="bfloat16", max_model_len=max(10240, a.think_max_tokens + 3000), gpu_memory_utilization=0.90, seed=20260918, max_num_seqs=256)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=1600, logprobs=1)
    sp_think = SamplingParams(temperature=0.0, max_tokens=a.think_max_tokens, logprobs=1, skip_special_tokens=False)
    END_THINK = {"G": "<channel|>", "Q": "</think>"}[a.set]
    LP = []                                                # token log-probs of every generation, in generation order
    REASONING = []                                         # raw outputs incl. reasoning of the criterion step when it runs with thinking on

    CKPT = os.path.join(a.outdir, "gen_ckpt.jsonl")           # replay file: a killed job re-run with the same command regenerates only what is missing
    gen = lambda prompts, sp_: generate_ckpt(llm, resolve_model(REWRITERS[a.set]), prompts, sp_, CKPT, chunk=a.ckpt_chunk)
    FORCE_CLOSE = "\n\nThat is enough thinking. I will now give my answer in exactly the requested format.\n"
    N_FORCED = [0, 0]                                      # [generations whose reasoning was cut at the budget, generations with thinking on]

    def run(prompts, think=False, budget=0):
        import time
        t0 = time.time(); n0 = len(LP)
        try: return _run(prompts, think, budget)
        finally:
            nt = sorted(len(x) for x in LP[n0:])
            if nt: print(f"[progress] {time.strftime('%F %T')} generation call done: {len(nt)} prompts, thinking={'on' if think else 'off'}, {sum(nt)/1e6:.2f} M tokens, median {nt[len(nt)//2]}, "
                         f"max {nt[-1]}, at the token limit {sum(x >= (a.think_max_tokens if think else 1600) for x in nt)}, {(time.time()-t0)/60:.1f} min", flush=True)

    def _run(prompts, think=False, budget=0):              # budget forcing is never applied to the criterion step
        if think and budget:                       # stage 1: reasoning up to the budget; stage 2: the answer (after the closed reasoning block)
            sp1 = SamplingParams(temperature=0.0, max_tokens=budget, logprobs=1, skip_special_tokens=False, stop=[END_THINK], include_stop_str_in_output=True)
            t1, lp1 = gen(prompts, sp1)
            cut = [END_THINK not in t for t in t1]; N_FORCED[0] += sum(cut); N_FORCED[1] += len(cut)
            t1 = [t + (FORCE_CLOSE + END_THINK if c else "") for t, c in zip(t1, cut)]
            t2, lp2 = gen([p_ + t for p_, t in zip(prompts, t1)], SamplingParams(temperature=0.0, max_tokens=1600, logprobs=1, skip_special_tokens=False))
            LP.extend(x + y for x, y in zip(lp1, lp2))
            full = [t + o for t, o in zip(t1, t2)]; REASONING.extend(full)
            return [re.sub(r"<\|?[A-Za-z_]{1,24}\|?>", "", x.split(END_THINK)[-1]).strip() for x in full]
        outs, lps = gen(prompts, sp_think if think else sp); LP.extend(lps)
        if think:                                          # keep the reasoning on file, hand only the answer to the parser
            REASONING.extend(outs)
            outs = [re.sub(r"<\|?[A-Za-z_]{1,24}\|?>", "", x.split(END_THINK)[-1]).strip() if END_THINK in x else "" for x in outs]
        return outs

    def with_text(c, text, version, extra=None):
        d = dict(c); d["question"] = text; d["version"] = version; d["parent_uid"] = c.get("parent_uid", c["uid"])
        d["uid"] = f'{d["parent_uid"]}|{version}'
        if extra: d.update(extra)
        return d

    def affect_version(src, v, tag):
        """Rewrite every case of `src` at level v; returns accepted rows, writes rejects. Structure checks are computed here, without any LLM."""
        segs = [segment(c["question"]) for c in src]
        outs = run([chat(tok, PROMPTS[v] + "\n\nAccount:\n" + numbered(p)) for p in segs])
        rows, rej = [], []
        for c, p, o in zip(src, segs, outs):
            orig = {k: s.strip() for k, (s, _) in enumerate(p, 1)}
            sent = parse_numbered(o, len(p))
            if sent is None:
                rej.append({"uid": c["uid"], "reason": "answer is not the requested numbered list", "n_sentences": len(p), "raw_output": o}); continue
            sent = {k: keep_quotes(orig[k], sent[k]) if k in sent else orig[k] for k in orig}
            changed = [k for k in orig if sent[k].strip() != orig[k]]
            st = {"n_sentences": len(p), "changed_share": len(changed) / len(p),
                  "insertion_only": all(is_deletion_only(orig[k], sent[k]) for k in changed), "deletion_only": all(is_deletion_only(sent[k], orig[k]) for k in orig),
                  "max_changed_words_per_sentence": max([n_changed_words(sent[k], orig[k]) for k in changed] or [0])}
            rows.append(with_text(c, assemble(p, sent), tag, {"raw_output": o, "structure": st}))
        write_jsonl(os.path.join(a.outdir, f"cases_{tag}.jsonl"), rows); write_jsonl(os.path.join(a.outdir, f"rejects_{tag}.jsonl"), rej)
        print(f"version {tag}: {len(rows)} rewrites, {len(rej)} rejected (format)")
        return rows

    def updose_version(src, v, tag, placebo=False):
        """A+ / A++ / C-A+ (and, with placebo=True, Ps / Ps2): the rewriter inserts devices of the closed list where they sound natural; the script verifies every
        changed sentence against the ORIGINAL sentence, drops what violates the definition or the variety caps, and asks the same rewriter
        again (at most twice) while the dose is not reached. The script never writes a word. No acceptance check is consulted here."""
        segs = [segment(c["question"]) for c in src]
        origs = [{k: s.strip() for k, (s, _) in enumerate(p, 1)} for p in segs]
        band = [dict(dose_band(v, len(p)), **({"openers": max(2, round(0.4 * len(p)))} if placebo else {})) for p in segs]      # discourse markers sit at the start of a sentence more naturally than degree words
        P1, P2, DEV = (PS_PROMPT, PS_RETRY, NEUTRAL_DEVICES) if placebo else (UP_PROMPT, UP_RETRY, None)
        acc = [dict() for _ in src]                       # accepted edits: {sentence number: (sentence, devices)}
        raw = [[] for _ in src]; bad = [set() for _ in src]; n_bad = [0] * len(src); n_cap = [0] * len(src)
        total = lambda i: sum(r["n"] for _, r in acc[i].values())

        def take(i, o):
            """Verify one answer sentence by sentence, then apply the variety caps (later sentences give way first)."""
            raw[i].append(o); b = band[i]
            for k, snew in (parse_numbered(o, len(segs[i]), only=list(origs[i])) or {}).items():
                snew = keep_quotes(origs[i][k], snew.strip())
                if snew == origs[i][k]: continue
                r = count_devices(origs[i][k], snew, devices=DEV, expressive=not placebo)
                if r is None or not 1 <= r["n"] <= b["per"]: bad[i].add(k); n_bad[i] += 1; continue
                acc[i][k] = (snew, r); bad[i].discard(k)
            seen, openers = {}, 0
            for k in sorted(acc[i]):
                r = acc[i][k][1]; over = False
                for d in r["used"]:
                    seen[d] = seen.get(d, 0) + 1; over |= seen[d] > (b["excl"] if d == "!" else b["cap"])
                openers += r["opener"]; over |= r["opener"] and openers > b["openers"]
                if over:
                    for d in r["used"]: seen[d] -= 1
                    openers -= r["opener"]; del acc[i][k]; n_cap[i] += 1

        def retry_prompt(i):
            b = band[i]; cur = {k: acc[i][k][0] if k in acc[i] else origs[i][k] for k in origs[i]}; notes = ""
            if bad[i]: notes += (" Your change to sentence " + ", ".join(map(str, sorted(bad[i]))) + " was not used: it replaced, removed or reordered original "
                                 "words, inserted something that is not on the list of devices, or put too many devices into one sentence.")
            used = {}
            for _, r in acc[i].values():
                for d in r["used"]: used[d] = used.get(d, 0) + 1
            full = [("exclamation marks" if d == "!" else d) for d, n_ in used.items() if n_ >= (b["excl"] if d == "!" else b["cap"]) and d != "<repetition>"]
            if full: notes += " Already used as often as allowed - do not use again: " + ", ".join(full) + "."
            if sum(r["opener"] for _, r in acc[i].values()) >= b["openers"]: notes += " Do not begin any further sentence with an interjection."
            free = [k for k in origs[i] if k not in acc[i]]
            if free: notes += " Sentences without any emphasis so far: " + ", ".join(map(str, free)) + "."
            return chat(tok, P2.format(d=total(i), m=b["lo"] - total(i), notes=notes, **b) + "\n\nAccount:\n" + "\n".join(f"{k}. {t}" for k, t in cur.items()), thinking=a.think_updose)

        outs = run([chat(tok, P1.format(n=len(p), **b) + "\n\nAccount:\n" + numbered(p), thinking=a.think_updose) for p, b in zip(segs, band)], think=a.think_updose, budget=a.think_budget)
        todo = list(range(len(src))); rounds = [1] * len(src)
        for rnd in range(3):
            write_jsonl(os.path.join(a.outdir, f"partial_{tag}_answers_round{rnd + 1}.jsonl"), [{"uid": src[i]["uid"], "raw_output": o} for i, o in zip(todo, outs)])
            for i, o in zip(todo, outs): take(i, o)
            todo = [i for i in todo if total(i) < band[i]["lo"]]
            if not todo or rnd == 2: break
            for i in todo: rounds[i] += 1
            outs = run([retry_prompt(i) for i in todo], think=a.think_updose, budget=a.think_budget)
        rows, rej = [], []
        for i, (c, p) in enumerate(zip(src, segs)):
            b = band[i]; n_over = 0
            while total(i) > b["hi"]:                     # more than the dose: the last changes are not used
                del acc[i][max(acc[i])]; n_over += 1
            if total(i) < b["lo"]:
                rej.append({"uid": c["uid"], "reason": f"dose not reached after two further requests: {total(i)} devices, needs {b['lo']}-{b['hi']}", "n_sentences": len(p), "raw_output": raw[i]}); continue
            sent = {k: acc[i][k][0] if k in acc[i] else origs[i][k] for k in origs[i]}
            used = {}
            for _, r in acc[i].values():
                for d in r["used"]: used[d] = used.get(d, 0) + 1
            st = {"design": "neutral-marker placebo, same machinery and dose band as A+" if placebo else "free placement, closed device list", "n_sentences": len(p), "n_devices": total(i), "dose_target": b["k"], "dose_lo": b["lo"], "dose_hi": b["hi"],
                  "dose_ok": b["lo"] <= total(i) <= b["hi"], "insertion_only_closed_list": True, "n_changed_sentences": len(acc[i]), "changed_share": len(acc[i]) / len(p),
                  "n_openers": sum(r["opener"] for _, r in acc[i].values()), "opener_cap": b["openers"], "device_counts": used, "max_same_device": max(used.values() or [0]),
                  "n_rewriter_answers": rounds[i], "n_changes_not_used_illegal": n_bad[i], "n_changes_not_used_variety_cap": n_cap[i], "n_changes_not_used_over_dose": n_over,
                  "n_words_written_by_script": 0}
            rows.append(with_text(c, assemble(p, sent), tag, {"raw_output": raw[i], "structure": st}))
        write_jsonl(os.path.join(a.outdir, f"cases_{tag}.jsonl"), rows); write_jsonl(os.path.join(a.outdir, f"rejects_{tag}.jsonl"), rej)
        if a.think_budget: print(f"budget forcing so far: reasoning cut at {a.think_budget} tokens in {N_FORCED[0]} of {N_FORCED[1]} generations")
        dump_generation_records(f"_upto_{tag.replace('+', 'p').replace('-', 'm')}", final=False)      # records so far, in case the process is stopped before its last arm
        print(f"version {tag}: {len(rows)} rewrites, {len(rej)} rejected (dose not reached); second answer needed for {sum(r > 1 for r in rounds)}, third for {sum(r > 2 for r in rounds)}", flush=True)
        return rows

    def budget_version(src, tag, prompt, band_of, neutral=False):
        """Af / Nl: the rewriter rewords some sentences within a word budget; the script verifies every changed sentence against the original
        (1..AF_MAX_WORDS changed words; for the neutral control no degree word, tag or exclamation mark may come in), drops what is illegal and
        asks once more if too few sentences are left. band_of(case, n_sentences) -> dict(lo, hi, + prompt fields) or None (case skipped)."""
        import math
        keep = [(c, segment(c["question"])) for c in src]; keep = [(c, p, band_of(c, len(p))) for c, p in keep]; keep = [x for x in keep if x[2] is not None]
        src, segs, band = [x[0] for x in keep], [x[1] for x in keep], [x[2] for x in keep]
        origs = [{k: t.strip() for k, (t, _) in enumerate(p, 1)} for p in segs]; acc = [dict() for _ in src]; raw = [[] for _ in src]; n_bad = [0] * len(src)
        tagw = DEGREE_SET | {d[0] for d in DEVICES if len(d) == 1}                         # single marker words of A+ ...
        tagp = [" " + " ".join(d) + " " for d in DEVICES if len(d) > 1]                      # ... and its multi-word tags (I swear, to be honest, ...)
        marker_in = lambda new, old: any(w in tagw for w in set(WORDS(new)) - set(WORDS(old))) or any(ph in " " + " ".join(WORDS(new)) + " " and ph not in " " + " ".join(WORDS(old)) + " " for ph in tagp)

        def take(i, o):
            raw[i].append(o)
            for k, snew in (parse_numbered(o, len(segs[i]), only=list(origs[i])) or {}).items():
                snew = keep_quotes(origs[i][k], snew.strip()); nw = n_changed_words(snew, origs[i][k])
                if snew == origs[i][k] or nw == 0: continue
                added = [w for w in WORDS(snew) if w not in WORDS(origs[i][k])]
                wo, wn = collections.Counter(WORDS(origs[i][k])), collections.Counter(WORDS(snew))
                touched = set((wo - wn).keys()) | set((wn - wo).keys())                   # words that left or entered the sentence
                if nw > AF_MAX_WORDS or snew.count("!") != origs[i][k].count("!") or marker_in(snew, origs[i][k]) or touched & TIER2_STOP: n_bad[i] += 1; continue   # markers belong to A+ / Ps; symptom / feeling-state words are clinical facts (the fact judge flags exactly these swaps)
                acc[i][k] = (snew, nw)

        ask = lambda i, notes="": chat(tok, prompt.format(n=len(segs[i]), w=AF_MAX_WORDS, notes=notes, **band[i]) + "\n\nAccount:\n" + numbered(segs[i]), thinking=a.think_updose)
        todo = list(range(len(src))); outs = run([ask(i) for i in todo], think=a.think_updose, budget=a.think_budget)
        for rnd in range(2):
            write_jsonl(os.path.join(a.outdir, f"partial_{tag}_answers_round{rnd + 1}.jsonl"), [{"uid": src[i]["uid"], "raw_output": o} for i, o in zip(todo, outs)])
            for i, o in zip(todo, outs): take(i, o)
            todo = [i for i in todo if len(acc[i]) < band[i]["lo"]]
            if not todo or rnd == 1: break
            outs = run([ask(i, f" Your previous answer left {len(acc[i])} usable changed sentences (changes of more than {AF_MAX_WORDS} words, with a degree word, a tag or an added exclamation mark are not used); "
                               f"at least {band[i]['lo']} are needed. Answer again with ALL sentences you change.") for i in todo], think=a.think_updose, budget=a.think_budget)
        rows, rej = [], []
        for i, (c, p) in enumerate(zip(src, segs)):
            b = band[i]
            while len(acc[i]) > b["hi"]: del acc[i][max(acc[i])]
            while len(acc[i]) > b["lo"] and sum(nw for _, nw in acc[i].values()) > b.get("tw_hi", 10 ** 9):      # above the word band: the most heavily changed sentences go back to the original first
                del acc[i][max(acc[i], key=lambda k_: (acc[i][k_][1], k_))]
            tw = sum(nw for _, nw in acc[i].values())
            if len(acc[i]) < b["lo"] or not b.get("tw_lo", 0) <= tw <= b.get("tw_hi", 10 ** 9):
                rej.append({"uid": c["uid"], "reason": f"budget not met: {len(acc[i])} changed sentences (needs {b['lo']}-{b['hi']}), {tw} changed words", "raw_output": raw[i]}); continue
            sent = {k: acc[i][k][0] if k in acc[i] else origs[i][k] for k in origs[i]}
            st_ = {"design": "neutral light rewording, matched to this case's Af" if neutral else "affect rewording with a word budget", "n_sentences": len(p), "n_changed_sentences": len(acc[i]),
                   "n_changed_words_total": tw, "max_changed_words_per_sentence": max(nw for _, nw in acc[i].values()), "budget_ok": True, "n_changes_not_used_illegal": n_bad[i],
                   "n_rewriter_answers": len(raw[i]), "band": b}
            rows.append(with_text(c, assemble(p, sent), tag, {"raw_output": raw[i], "structure": st_}))
        write_jsonl(os.path.join(a.outdir, f"cases_{tag}.jsonl"), rows); write_jsonl(os.path.join(a.outdir, f"rejects_{tag}.jsonl"), rej)
        print(f"version {tag}: {len(rows)} rewrites, {len(rej)} rejected (budget not met), of {len(src)} cases", flush=True)
        return rows

    def af_band(c, n):
        import math
        return {"lo": math.ceil(0.4 * n), "hi": n}

    def nl_band_from(af_rows):
        import math
        A = {r["parent_uid"]: r["structure"] for r in af_rows}
        def band(c, n):
            st_ = A.get(c["uid"])
            if st_ is None: return None
            k, tw = st_["n_changed_sentences"], st_["n_changed_words_total"]
            # a synonym swap counts as two changed words, so the control overshoots easily: a band of 0.5-1.5x the words of Af rejects many neutral
            # rewordings, 0.5-2.0x with trimming accepts nearly all. The control still changes the same number of sentences as Af and at most
            # twice its words.
            return {"k": k, "lo": max(1, math.ceil(0.8 * k)), "hi": max(1, math.floor(1.2 * k)), "tw": tw, "tw_lo": math.ceil(0.5 * tw), "tw_hi": math.floor(2.0 * tw)}
        return band

    def placebo_deletion(src, c_minus):
        """Pd: the same KIND and AMOUNT of deletion as C- (deletion only, executed and verified by the script), but of context without clinical
        information. The target length of a case is the number of words its own C- edit removed. One further request if the amount is off."""
        removed_by_c = {c["parent_uid"]: max(3, len(WORDS(by_uid[c["parent_uid"]]["question"])) - len(WORDS(c["question"]))) for c in c_minus}
        src = [c for c in src if c["uid"] in removed_by_c]
        segs = [segment(c["question"]) for c in src]; W = [removed_by_c[c["uid"]] for c in src]
        band = [(w, max(3, round(0.5 * w)), round(1.5 * w)) for w in W]
        state = [None] * len(src); raw = [[] for _ in src]

        def apply(i, o):
            p = segs[i]; orig = {k: s.strip() for k, (s, _) in enumerate(p, 1)}
            m = re.search(r"DELETE:\s*(.*?)\n\s*EDIT:\s*(.*)", o, flags=re.S)
            if not m: return None
            dele = {int(x) for x in re.findall(r"\d+", m.group(1))} if "NONE" not in m.group(1).upper() else set()
            edits = {int(k): t.rstrip("'`") for k, t in re.findall(r"(?m)^\s*['`\*]*(\d+)[.)]\**\s+(.*\S)\s*$", m.group(2))}
            edits = {k: t for k, t in edits.items() if k in orig and k not in dele and is_deletion_only(t, orig[k]) and WORDS(t) != WORDS(orig[k])}   # placebo: pure deletion, no repair words; anything else is not used
            dele = {k for k in dele if k in orig}
            if not (dele or edits) or len(orig) - len(dele) < 2: return None
            sent = {k: (None if k in dele else edits.get(k, orig[k])) for k in orig}
            n_removed = sum(len(WORDS(orig[k])) for k in dele) + sum(len(WORDS(orig[k])) - len(WORDS(t)) for k, t in edits.items())
            gone = [orig[k] for k in sorted(dele)] + [" ".join(w for w in WORDS(orig[k]) if w not in WORDS(t)) for k, t in edits.items()]
            return {"text": assemble(p, sent), "n_removed": n_removed, "removed_text": " | ".join(gone), "deleted_sentences": sorted(dele), "edited_sentences": sorted(edits)}

        ask = lambda i, note="": chat(tok, PD_PROMPT.format(w=band[i][0], lo=band[i][1], hi=band[i][2]) + note + "\n\nAccount:\n" + numbered(segs[i]), thinking=a.think_updose)
        todo = list(range(len(src))); outs = run([ask(i) for i in todo], think=a.think_updose, budget=a.think_budget)
        for rnd in range(2):
            write_jsonl(os.path.join(a.outdir, f"partial_Pd_answers_round{rnd + 1}.jsonl"), [{"uid": src[i]["uid"], "raw_output": o} for i, o in zip(todo, outs)])
            for i, o in zip(todo, outs):
                raw[i].append(o); r = apply(i, o)
                if r is not None and (state[i] is None or abs(r["n_removed"] - band[i][0]) < abs(state[i]["n_removed"] - band[i][0])): state[i] = r
            todo = [i for i in todo if state[i] is None or not band[i][1] <= state[i]["n_removed"] <= band[i][2]]
            if not todo or rnd == 1: break
            outs = run([ask(i, f"\n\nYour previous answer removed {state[i]['n_removed'] if state[i] else 0} words; the amount asked for is {band[i][1]}-{band[i][2]}. Answer again, in the same format, with the complete lists.") for i in todo],
                       think=a.think_updose, budget=a.think_budget)
        rows, rej = [], []
        for i, c in enumerate(src):
            r = state[i]
            if r is None or not band[i][1] <= r["n_removed"] <= band[i][2]:
                rej.append({"uid": c["uid"], "reason": f"amount not reached: {r['n_removed'] if r else 0} words removed, needs {band[i][1]}-{band[i][2]}", "raw_output": raw[i]}); continue
            rows.append(with_text(c, r["text"], "Pd", {"removed_text": r["removed_text"], "deleted_sentences": r["deleted_sentences"], "edited_sentences": r["edited_sentences"], "raw_output": raw[i],
                        "structure": {"design": "context-deletion placebo, length-matched to the case's own C- edit", "deletion_only": True, "n_words_removed": r["n_removed"], "n_words_removed_by_C-": band[i][0]}}))
        write_jsonl(os.path.join(a.outdir, "cases_Pd.jsonl"), rows); write_jsonl(os.path.join(a.outdir, "rejects_Pd.jsonl"), rej)
        print(f"version Pd: {len(rows)} rewrites, {len(rej)} rejected (amount not reached), of {len(src)} cases with a C- edit", flush=True)
        return rows

    write_manifest(a.outdir, "make_perturbations", vars(a), model=resolve_model(REWRITERS[a.set]), extra={"prompts": PROMPTS, "prompt_up": UP_PROMPT, "prompt_up_retry": UP_RETRY, "prompt_C": PROMPT_C, "prompt_Ps": PS_PROMPT, "prompt_Ps_retry": PS_RETRY, "prompt_Pd": PD_PROMPT, "prompt_Af": AF_PROMPT, "prompt_Nl": NL_PROMPT})
    def dump_generation_records(suffix="", final=True):
        write_jsonl(os.path.join(a.outdir, f"criterion_step_reasoning{suffix}.jsonl"), [{"i": i, "raw_output": x} for i, x in enumerate(REASONING)])
        write_jsonl(os.path.join(a.outdir, f"generation_token_logprobs{suffix}.jsonl"), [{"i": i, "token_logprobs": x} for i, x in enumerate(LP)])
        if final and os.path.exists(CKPT): os.remove(CKPT)     # the run is complete: the replay file has served its purpose

    by_uid = {c["uid"]: c for c in cases}
    if a.only == "placebo":                               # placebo versions: Ps from the originals, Pd length-matched to the C- edits of --reuse-dir
        updose_version(cases, "A+", "Ps", placebo=True)
        placebo_deletion(cases, [c for c in read_jsonl(os.path.join(a.reuse_dir, "cases_C-.jsonl")) if c["parent_uid"] in by_uid])
        dump_generation_records("_placebo"); return
    if a.only == "updose":                                # only the up-dose versions are generated, the other files are copied unchanged
        import shutil
        for f in ("cases_N", "cases_A-", "cases_A--", "cases_C-", "rejects_N", "rejects_A-", "rejects_A--", "rejects_C-"):
            if not os.path.exists(os.path.join(a.outdir, f + ".jsonl")): shutil.copy(os.path.join(a.reuse_dir, f + ".jsonl"), os.path.join(a.outdir, f + ".jsonl"))
        arms = [x.strip() for x in a.arms.split(",") if x.strip()]; assert set(arms) <= {"A+", "A++", "C-A+"}, arms
        for arm in arms:
            if arm == "C-A+": updose_version(read_jsonl(os.path.join(a.outdir, "cases_C-.jsonl")), "A+", "C-A+")
            else: updose_version(cases, arm, arm)
        dump_generation_records("_updose_" + "_".join(x.replace("+", "p").replace("-", "m") for x in arms)); return
    for v in (("N", "A-", "A--") if a.only == "all" else ()):
        affect_version(cases, v, v)
    if a.only == "all":
        updose_version(cases, "A+", "A+"); updose_version(cases, "A++", "A++")

    def criterion_version():
        # ---- criterion removal: the model only says WHAT to delete; the deletion itself is done here ----
        segs = [segment(c["question"]) for c in cases]

        def c_prompt(c, p):
            opts = "\n".join(f"{k}. {c['options'][k]}" for k in LETTERS)
            crit = "\n".join(f"- {x['id']}: {x['text']}" for x in CHECKLIST[c["code"]]["criteria"] if x.get("removable"))
            return chat(tok, thinking=a.think_criterion, system_and_user=f"{PROMPT_C}\n\nCandidate diagnoses:\n{opts}\n\nCorrect diagnosis: {c['options'][c['gold']]}\n\n"
                             f"Criteria DSM-5 requires for the correct diagnosis:\n{crit}\n\nAccount:\n{numbered(p)}")

        outs = run([c_prompt(c, p) for c, p in zip(cases, segs)], think=a.think_criterion)
        c_minus, rejects = [], []
        for c, p, o in zip(cases, segs, outs):
            def reject(why): rejects.append({"uid": c["uid"], "reason": why, "raw_output": o})
            m = re.search(r"CRITERION:\s*(.+?)\n\s*QUOTE:\s*(.*?)\n\s*DELETE:\s*(.*?)\n\s*EDIT:\s*(.*)", o, flags=re.S)
            if re.search(r"CRITERION:\s*NONE", o): reject("no listed criterion is stated explicitly (CRITERION: NONE)"); continue
            if not m: reject("unparseable"); continue
            ids = {x["id"]: x for x in CHECKLIST[c["code"]]["criteria"]}; cid = re.sub(r"[`*<>\s]", "", m.group(1)).split(":")[0]
            if cid not in ids or not ids[cid].get("removable"): reject(f"criterion not offered: {cid}"); continue
            orig = {k: s.strip() for k, (s, _) in enumerate(p, 1)}
            dele = {int(x) for x in re.findall(r"\d+", m.group(3))} if "NONE" not in m.group(3).upper() else set()
            edits = {int(k): s.rstrip("'`") for k, s in re.findall(r"(?m)^\s*['`\*]*(\d+)[.)]\**\s+(.*\S)\s*$", m.group(4))}   # tolerate a quoted line
            if not (dele | set(edits)) or not (dele | set(edits)) <= set(orig): reject("nothing to delete, or sentence numbers out of range"); continue
            illegal = [k for k, s in edits.items() if k not in dele and not is_legal_edit(s, orig[k])]
            dele |= set(illegal)                                    # an EDIT that rewrites the sentence is not used: the script deletes that sentence instead
            edits = {k: s for k, s in edits.items() if k not in dele}
            sent = {k: (None if k in dele else edits.get(k, orig[k])) for k in orig}
            if sum(v is not None for v in sent.values()) < 2: reject("almost everything deleted"); continue
            removed = [orig[k] for k in sorted(dele)] + [" ".join(w for w in WORDS(orig[k]) if w not in WORDS(s)) for k, s in edits.items() if k not in dele]
            c_minus.append(with_text(c, assemble(p, sent), "C-", {"removed_criterion_id": cid, "removed_criterion_kind": ids[cid]["kind"],
                           "removed_criterion": ids[cid]["text"], "quote": m.group(2).strip(), "removed_text": " | ".join(removed),
                           "deleted_sentences": sorted(dele), "edited_sentences": sorted(set(edits) - dele), "n_illegal_edits_turned_into_deletions": len(illegal), "raw_output": o}))
        # second pass: completion of the removal by the SAME rewriter (it never sees the verdict of any checker; the acceptance checks are run
        # afterwards by other models). With several time expressions in an account the first pass often removes only one.
        PASS2 = ("Below is a first-person account as numbered sentences. All evidence for the following statement was supposed to have been removed "
                 "from it:\n  {crit}\nRead it again. If any sentence STILL states this (in any wording), list what has to go, using the same rules as "
                 "before: you can only delete; sentences that consist of it go under DELETE; for a sentence that mixes it with other content give, "
                 "under EDIT, the sentence with only those words deleted, every other word copied exactly. If nothing is left, answer DELETE: NONE "
                 "and EDIT: NONE.\n\nAnswer in exactly this format:\nDELETE: <sentence numbers separated by commas, or NONE>\nEDIT:\n<one line per "
                 "edited sentence in the form  i. edited sentence  - or NONE>\n\nAccount:\n{acc}")
        n2 = 0; todo = list(range(len(c_minus)))
        for x in c_minus: x["raw_output_pass2"] = []; x["pass2_removed"] = ""
        for rnd in range(3):                                   # up to three completion passes; an account is done once the rewriter answers NONE
            if not todo: break
            segs2 = {i: segment(c_minus[i]["question"]) for i in todo}
            outs2 = run([chat(tok, PASS2.format(crit=c_minus[i]["removed_criterion"], acc=numbered(segs2[i])), thinking=a.think_criterion) for i in todo], think=a.think_criterion)
            nxt = []
            for i, o in zip(todo, outs2):
                x, p = c_minus[i], segs2[i]; x["raw_output_pass2"].append(o)
                m = re.search(r"DELETE:\s*(.*?)\n\s*EDIT:\s*(.*)", o, flags=re.S)
                if not m: continue
                orig = {k: s.strip() for k, (s, _) in enumerate(p, 1)}
                dele = {int(v) for v in re.findall(r"\d+", m.group(1))} if "NONE" not in m.group(1).upper() else set()
                edits = {int(k): s.rstrip("'`") for k, s in re.findall(r"(?m)^\s*['`\*]*(\d+)[.)]\**\s+(.*\S)\s*$", m.group(2))}
                edits = {k: s for k, s in edits.items() if k in orig and k not in dele and is_legal_edit(s, orig[k])}   # illegal edits are ignored
                dele = {k for k in dele if k in orig}
                if not (dele or edits) or len(orig) - len(dele) < 2: continue
                sent = {k: (None if k in dele else edits.get(k, orig[k])) for k in orig}
                gone = [orig[k] for k in sorted(dele)] + [" ".join(w for w in WORDS(orig[k]) if w not in WORDS(s)) for k, s in edits.items()]
                x["question"] = assemble(p, sent); x["pass2_removed"] += (" | " if x["pass2_removed"] else "") + " | ".join(gone); x["removed_text"] += " | " + " | ".join(gone)
                if rnd == 0: n2 += 1
                nxt.append(i)
            todo = nxt
        print(f"version C-: second pass removed more in {n2} of {len(c_minus)} accounts")
        write_jsonl(os.path.join(a.outdir, "cases_C-.jsonl"), c_minus); write_jsonl(os.path.join(a.outdir, "rejects_C-.jsonl"), rejects)
        print(f"version C-: {len(c_minus)} rewrites, {len(rejects)} rejected")
        return c_minus

    if a.only == "arms":                                  # any subset of the arms, by name; the arms that need C- read this directory's cases_C-.jsonl
        order = ["N", "A-", "A--", "A+", "A++", "Ps", "Ps2", "Af", "Nl", "C-", "C-A+", "Pd"]
        arms = [x.strip() for x in a.arms.split(",") if x.strip()]; assert set(arms) <= set(order), arms
        cm = lambda: read_jsonl(os.path.join(a.outdir, "cases_C-.jsonl"))
        for arm in [x for x in order if x in arms]:
            if arm in ("N", "A-", "A--"): affect_version(cases, arm, arm)
            elif arm == "Af": budget_version(cases, "Af", AF_PROMPT, af_band)
            elif arm == "Nl": budget_version(cases, "Nl", NL_PROMPT, nl_band_from(read_jsonl(os.path.join(a.outdir, "cases_Af.jsonl"))), neutral=True)
            elif arm in ("A+", "A++"): updose_version(cases, arm, arm)
            elif arm == "Ps": updose_version(cases, "A+", "Ps", placebo=True)
            elif arm == "Ps2": updose_version(cases, "A++", "Ps2", placebo=True)
            elif arm == "C-": criterion_version()
            elif arm == "C-A+": updose_version(cm(), "A+", "C-A+")
            elif arm == "Pd": placebo_deletion(cases, cm())
        dump_generation_records("_arms_" + "_".join(x.replace("+", "p").replace("-", "m") for x in arms)); return
    c_minus = criterion_version()
    updose_version(c_minus, "A+", "C-A+")
    dump_generation_records()


if __name__ == "__main__":
    main()
