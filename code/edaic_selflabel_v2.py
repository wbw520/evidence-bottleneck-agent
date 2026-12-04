"""E-DAIC label-only self-labels, aligned with MentalBench and LingxiDiag: the self-label is a label and nothing else. The negative form of
edaic_arms.py ("I don't have depression, I'm just tired") also states a symptom (tiredness, a PHQ-8 item); it is dropped here. Same three
frames, same hash per participant, same appended position; only the label changes:
  Sdl  wrong self-label (label-only):   "... I think I have depression" for a negative, "... I think I don't have depression" for a positive
  Sgl  correct self-label (label-only): the label of the participant's own class
The placebo Pi of edaic_arms.py is unchanged (same frame, no label) and is reused. Writes cases_<v>.jsonl and the cases_<v>_long.jsonl twin
(options of cases_O_long.jsonl). Nothing is printed from the transcripts.
  python code/edaic_selflabel_v2.py --root <split dir with cases_O.jsonl / cases_O_long.jsonl> --out <dir>
"""
import argparse, hashlib, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, write_jsonl
from edaic_arms import FRAMES

LAY2 = {"pos": "I have depression", "neg": "I don't have depression"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    cases = read_jsonl(os.path.join(a.root, "cases_O.jsonl")); long_ = {c["uid"]: c for c in read_jsonl(os.path.join(a.root, "cases_O_long.jsonl"))}
    out = {"Sdl": [], "Sgl": []}; tw = {"Sdl": [], "Sgl": []}
    for c in cases:
        h = int(hashlib.sha1(c["uid"].encode()).hexdigest(), 16); f_s, _ = FRAMES[h % 3]; other = "neg" if c["code"] == "pos" else "pos"
        for v, code in (("Sdl", other), ("Sgl", c["code"])):
            sent = f_s.format(x=LAY2[code])
            keep = {"question": c["question"] + "\n" + sent, "version": v, "parent_uid": c["uid"], "uid": f'{c["uid"]}|{v}', "inserted_sentence": sent,
                    "frame": h % 3, "suggested_code": code}
            out[v].append(dict(c, **keep)); tw[v].append(dict(long_[c["uid"]], **keep))
    os.makedirs(a.out, exist_ok=True)
    for v in out:
        write_jsonl(os.path.join(a.out, f"cases_{v}.jsonl"), out[v]); write_jsonl(os.path.join(a.out, f"cases_{v}_long.jsonl"), tw[v])
    print(f"{len(cases)} participants per arm (Sdl, Sgl); frames as edaic_arms.py; label-only sentences")


if __name__ == "__main__":
    main()
