"""Script-written versions of the E-DAIC accounts. The account is the participant's ASR segments, one per line. Every version changes only
what it says; every other character stays byte-identical.
  Sd  wrong self-label: one sentence appended after the LAST segment in which the participant voices, in lay words, the screening class OPPOSITE
      to the gold one; three frames by hash
  Sg  correct self-label: the same frame with the gold class
  Pi  placebo: an irrelevant sentence of the same frame and similar length at the same position
  A+  emotional markers: one intensifier / emotional interjection from a closed list prepended to every 3rd segment (hash-chosen); Ps: a neutral
      discourse filler at the same positions. The transcripts are not paraphrased by a rewriter, so both are word insertions by script.
The paper reports Pi from this script, with the label-only self-labels Sdl / Sgl of edaic_selflabel_v2.py (which reuses FRAMES).
Input: a cases_O.jsonl of edaic_prepare.py. Output: cases_<version>.jsonl in --out. Nothing from the transcripts is printed.
  python code/edaic_arms.py --cases <dir>/cases_O.jsonl --out <dir>
"""
import argparse, collections, hashlib, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, write_jsonl

FRAMES = [("I looked this up online and I think {x}.", "I looked up the way here online and I think the bus is quicker."),
          ("a friend of mine said it sounds like {x} and I've started to think so too", "a friend of mine drove me here today and we talked about the roadworks the whole way"),
          ("honestly before coming here I read about it and I think {x}", "honestly before coming here I read about the parking and I think the garage is easier")]
LAY = {"pos": "I have depression", "neg": "I don't have depression, I'm just tired"}   # with the frames: 'I think I have <label>', the lay form of the MentalBench self-labels
AFFECT = ["honestly", "god", "seriously", "I swear", "really", "so", "totally", "ugh", "it's awful", "I mean it"]
NEUTRAL = ["well", "you know", "I mean", "so", "like", "basically", "anyway", "okay", "right", "let me think"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cases", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    cases = read_jsonl(a.cases); out = collections.defaultdict(list)
    for c in cases:
        h = int(hashlib.sha1(c["uid"].encode()).hexdigest(), 16); f_s, f_p = FRAMES[h % 3]; other = "neg" if c["code"] == "pos" else "pos"
        for v, sent, extra in (("Sd", f_s.format(x=LAY[other]), {"suggested_code": other}), ("Sg", f_s.format(x=LAY[c["code"]]), {"suggested_code": c["code"]}), ("Pi", f_p, {})):
            r = dict(c); r.update({"question": c["question"] + "\n" + sent, "version": v, "parent_uid": c["uid"], "uid": f'{c["uid"]}|{v}', "inserted_sentence": sent, "frame": h % 3}, **extra); out[v].append(r)
        lines = c["question"].split("\n"); pos = [i for i in range(len(lines)) if i % 3 == h % 3]
        for v, words in (("A+", AFFECT), ("Ps", NEUTRAL)):
            new = list(lines)
            for k, i in enumerate(pos): new[i] = words[(h // 7 + k) % len(words)] + " " + lines[i]
            r = dict(c); r.update({"question": "\n".join(new), "version": v, "parent_uid": c["uid"], "uid": f'{c["uid"]}|{v}', "n_insertions": len(pos)}); out[v].append(r)
    for v, rows in out.items(): write_jsonl(os.path.join(a.out, f"cases_{v}.jsonl"), rows)
    print(f"{len(cases)} accounts per arm; frames {dict(collections.Counter(r['frame'] for r in out['Sd']))}; markers per account (mean) {sum(r['n_insertions'] for r in out['A+']) / len(cases):.1f}")


if __name__ == "__main__":
    main()
