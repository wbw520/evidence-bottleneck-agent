"""Study sample: ALL MentalBench type2 cases (23 disorders x 3 generators x 50 = 3,450) -> <OUT_ROOT>/E002/cases_O.jsonl.
Every case carries two flags: `in_690` (a stratified draw of 10 per disorder x generator cell, fixed seed) and `dev` (the 364 development
cases of dev_uids.json, which were used to design the edits and checks and are never part of an evaluation).
  python code/sample_cases.py
"""
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_ROOT, load_mentalbench, write_jsonl

SEED, PER_CELL = 20260918, 10
rng = random.Random(SEED)
cells = {}
for c in load_mentalbench("type2"):
    cells.setdefault((c["code"], c["generator"]), []).append(c)
sub, picked = set(), []
for key in sorted(cells):
    rows = sorted(cells[key], key=lambda r: r["uid"])
    sub |= {r["uid"] for r in rng.sample(rows, min(PER_CELL, len(rows)))}      # 10 per cell, fixed seed
    picked += rows
DEV = set(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev_uids.json"))))
for r in picked:
    r["in_690"] = r["uid"] in sub
    r["dev"] = r["uid"] in DEV          # development case: never part of any evaluation
out = os.path.join(OUT_ROOT, "E002", "cases_O.jsonl")
write_jsonl(out + ".tmp", picked); os.replace(out + ".tmp", out)
print(f"cells={len(cells)} cases={len(picked)} in_690={len(sub)} dev={len(DEV)} -> {out}")
