"""LingxiDiag cases -> lettered N-option cases for score_mcq_zh.py: options = every candidate of the task in the fixed order of the names file
(A, B, C, ...), gold = the primary label's letter, gold_letters = the gold set's letters, option_codes / option_desc kept for the read-out.
Every cases_*.jsonl (and *_t4 / *_t2) of the directories --dirs under --root and of their set subdirectories gets a *_mcq.jsonl twin.
  python code/lingxi_mcq_cases.py --root <E007_lingxi12> [--dirs dev] [--sets setG,setQ]
"""
import argparse, glob, os, string, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, write_jsonl


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--sets", default="setG,setQ"); ap.add_argument("--dirs", default="dev"); a = ap.parse_args()
    names = {t: read_jsonl(os.path.join(a.root, f"names{t}.jsonl")) for t in ("12", "4", "2")}
    for d0 in a.dirs.split(","):
        dirs = [os.path.join(a.root, d0)] + [os.path.join(a.root, d0, s) for s in a.sets.split(",") if os.path.isdir(os.path.join(a.root, d0, s))]
        for d in dirs:
            for f in sorted(glob.glob(os.path.join(d, "cases_*.jsonl"))):
                if f.endswith("_mcq.jsonl"): continue
                base = os.path.basename(f)[:-6]; t = base.split("_t")[-1] if "_t" in base else "12"
                if t not in names: continue
                nm = names[t]; codes = [r["code"] for r in nm]; letters = list(string.ascii_uppercase[: len(codes)]); rows = []
                for c in read_jsonl(f):
                    gs = c.get("gold_set") or [c["code"]]; r = dict(c)
                    r.update({"options": {L: x["options"]["A"] for L, x in zip(letters, nm)}, "option_desc": {L: x.get("desc", "") for L, x in zip(letters, nm)}, "option_codes": dict(zip(letters, codes)),
                              "gold": letters[codes.index(gs[0])], "gold_letters": [letters[codes.index(g)] for g in gs if g in codes]}); rows.append(r)
                write_jsonl(f[:-6] + "_mcq.jsonl", rows); print(f"{f[:-6]}_mcq.jsonl {len(rows)} options={len(codes)}")


if __name__ == "__main__":
    main()
