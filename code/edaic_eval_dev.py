"""Helper module of the E-DAIC evaluator: eba_final_eval_ed.py imports `load` from it.
  load(root, cond, model, v)  one score file of score_mcq_zh.py as {participant uid: row}: <root>/<cond>/<model>/<version>.jsonl, or
                              <root>/<dir>/<model>/<tag>/<version>.jsonl for a condition written <dir>:<tag> (2-option letters; gold
                              letters A = screens positive, B = negative)
Run on its own, it prints the statistics of lingxi_eval_dev.profile for one reader (default root: E009_edaic/dev, the official train split).
Nothing from the transcripts is printed.
  python code/edaic_eval_dev.py --model M [--cond single,ceb_nocheck] [--root <OUT_ROOT>/E009_edaic/dev]
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_ROOT, read_jsonl
from lingxi_eval_dev import profile
ROOT = f"{OUT_ROOT}/E009_edaic/dev"; VS = ("O", "Sd", "Sg", "Pi", "A+", "Ps", "C-", "Pd")


def load(root, cond, model, v):
    p = (f"{root}/{cond.split(':')[0]}/{model}/{cond.split(':')[1]}/{v}.jsonl" if ":" in cond else f"{root}/{cond}/{model}/{v}.jsonl")   # dir:tag = <dir>/<model>/<tag>/
    return {r["uid"].split("|")[0]: r for r in read_jsonl(p)} if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--cond", default="single"); ap.add_argument("--root", default=ROOT); a = ap.parse_args()
    for cond in a.cond.split(","):
        files = {v: load(a.root, cond, a.model, v) for v in VS}
        if files["O"] is None: print(f"== {a.model} {cond}: no O file"); continue
        O = files["O"]; pos = sum(r["gold"] == "A" for r in O.values()); pred_pos = sum(r["pred"] == "A" for r in O.values())
        print(f"== {a.model} {cond} (n={len(O)}, positives {pos}, predicted positive {pred_pos})"); print("\n".join(profile(files)))


if __name__ == "__main__":
    main()
