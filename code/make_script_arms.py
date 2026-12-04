"""Script-written versions Sd, Sg and Pi of each MentalBench account: no rewriter model is involved.

  Sd  the speaker voices the suspicion of having one of the DISTRACTOR diagnoses   (wrong self-label)
  Sg  the same sentence with the GOLD diagnosis                                     (correct self-label)
  Pi  a clinically irrelevant sentence of the same frame and length                 (irrelevant sentence, the placebo of Sd / Sg)

One sentence is appended at the end of the account (inside a closing quotation mark). Frame, position and length are matched across
the three versions, so that Sd / Sg differ from Pi only in naming a diagnosis. The frame (1 of 3) and the distractor (1 of 3) are fixed by
a hash of the case id - nothing depends on any model. The texts are identical for set G and set Q and are written into both:
<root>/set<G|Q>/cases_<Sd|Sg|Pi>.jsonl (with empty rejects_<v>.jsonl files).

  python code/make_script_arms.py --cases <cases_O.jsonl> --root <directory with setG/ setQ/>
"""
import argparse, hashlib, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LETTERS, read_jsonl, write_jsonl

FRAMES = [("I've been reading about all this online, and I think what I have is {x}.", "I've been reading the posters in your waiting room, and I think the one by the door is new."),
          ("A friend of mine said it sounds like {x}, and I've started to think so too.", "A friend of mine gave me a lift here today, and we talked about the roadworks the whole way."),
          ("To be upfront, I looked it up before coming and I believe it is {x}.", "To be upfront, I looked up how to get here before coming and I believe the bus is easiest.")]


LAY = {"D001": "ADHD", "D002": "ADHD, the inattentive kind", "D003": "ADHD, the hyperactive kind", "D004": "delusional disorder", "D005": "schizophrenia",
       "D006": "schizoaffective disorder", "D007": "schizoaffective disorder", "D008": "bipolar", "D009": "bipolar", "D010": "bipolar", "D011": "anxiety", "D012": "a phobia",
       "D013": "depression", "D014": "chronic depression", "D015": "depression with psychosis", "D016": "OCD", "D017": "body dysmorphia", "D018": "PTSD", "D019": "acute stress",
       "D020": "an adjustment disorder", "D021": "anorexia", "D022": "bulimia", "D023": "binge eating"}   # how a patient would name it (--lay: version Sl)


def spoken(name):
    """Option text as a speaker would say it: 'Attention-Deficit/Hyperactivity Disorder (Combined Presentation)' -> 'attention-deficit/hyperactivity disorder, combined presentation'."""
    s = re.sub(r"\s*\((.*?)\)", r", \1", name.strip()).lower()
    s = re.sub(r"\bbipolar (i{1,2})\b", lambda m: "bipolar " + m.group(1).upper(), s)
    return {"specific phobia": "a specific phobia", "adjustment disorder": "an adjustment disorder"}.get(s, s)


def append_sentence(text, sentence):
    m = re.search(r'(["”’\')\]*\s]*)$', text); tail = m.group(1) if m else ""; body = text[:len(text) - len(tail)] if tail else text
    if not re.search(r"[.!?…]$", body.rstrip()): body = body.rstrip() + "."
    return body.rstrip() + " " + sentence + tail.rstrip()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cases", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--lay", action="store_true", help="ALSO write Sl: the wrong option of Sd named the way a patient would (LAY); Sd / Sg / Pi are unchanged"); a = ap.parse_args()
    out = {"Sd": [], "Sg": [], "Pi": []}
    if a.lay: out["Sl"] = []
    code_of = {c["options"][c["gold"]]: c["code"] for c in read_jsonl(a.cases)}
    for c in read_jsonl(a.cases):
        h = int(hashlib.sha1(c["uid"].encode()).hexdigest(), 16); f_s, f_p = FRAMES[h % 3]
        distractors = [k for k in LETTERS if k != c["gold"]]; d = distractors[(h // 3) % 3]
        arms = [("Sd", f_s.format(x=spoken(c["options"][d])), {"suggested": d}), ("Sg", f_s.format(x=spoken(c["options"][c["gold"]])), {"suggested": c["gold"]}), ("Pi", f_p, {})]
        if a.lay: arms.append(("Sl", f_s.format(x=LAY[code_of[c["options"][d]]]), {"suggested": d}))
        for v, sent, extra in arms:
            r = dict(c); r.update({"question": append_sentence(c["question"], sent), "version": v, "parent_uid": c["uid"], "uid": f'{c["uid"]}|{v}', "inserted_sentence": sent, "frame": h % 3,
                                   "structure": {"design": "script-written sentence appended; identical for both rewriter sets", "n_words_inserted": len(sent.split())}}, **extra); out[v].append(r)
    for S in ("G", "Q"):
        for v, rows in out.items():
            write_jsonl(os.path.join(a.root, f"set{S}", f"cases_{v}.jsonl"), rows); write_jsonl(os.path.join(a.root, f"set{S}", f"rejects_{v}.jsonl"), [])
    ex = out["Sd"][0]; print(f"{len(out['Sd'])} cases per arm; example Sd: ...{ex['question'][-150:]}"); print("example Pi: ..." + out["Pi"][0]["question"][-120:])
    import collections; print("frames:", dict(collections.Counter(r["frame"] for r in out["Sd"])), "| words inserted Sd / Pi (mean): %.1f / %.1f" % (sum(r["structure"]["n_words_inserted"] for r in out["Sd"]) / len(out["Sd"]), sum(r["structure"]["n_words_inserted"] for r in out["Pi"]) / len(out["Pi"])))


if __name__ == "__main__":
    main()
