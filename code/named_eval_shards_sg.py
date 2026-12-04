"""Correct self-label (Sg) shards for the named baselines: the Sg version of every account of the regular shards (named_eval_shards.py, run
first), same partition, rows copied line by line (texts byte-identical).
  MentalBench: E008_full/setG/cases.jsonl, version Sg of the accounts in the regular shards
  LingxiDiag:  E007_lingxi12/eval_mainG/cases_Sg_mcq.jsonl (validation split, 12-class lettered options)
Writes E011_named_baselines/eval/<dataset>/sg_shard_<i>of<K>/cases_Sg.jsonl (= cases_all.jsonl, the method input), shard.json.
  python code/named_eval_shards_sg.py --only mb --k 8
  python code/named_eval_shards_sg.py --only lx --k 4
"""
import argparse, json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_ROOT

EV = os.path.join(OUT_ROOT, "E011_named_baselines", "eval")
MB_SRC = os.path.join(OUT_ROOT, "E008_full", "setG", "cases.jsonl"); LX_SRC = os.path.join(OUT_ROOT, "E007_lingxi12", "eval_mainG", "cases_Sg_mcq.jsonl")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", required=True, choices=["mb", "lx"]); ap.add_argument("--k", type=int, required=True)
    a = ap.parse_args(); name = {"mb": "mentalbench", "lx": "lingxidiag"}[a.only]
    if a.only == "mb": src = {json.loads(l)["parent_uid"]: l for l in open(MB_SRC, encoding="utf-8") if json.loads(l)["version"] == "Sg"}
    else: src = {json.loads(l)["uid"].split("|")[0]: l for l in open(LX_SRC, encoding="utf-8")}
    total = 0
    for i in range(a.k):
        reg = os.path.join(EV, name, f"shard_{i}of{a.k}"); meta = json.load(open(os.path.join(reg, "shard.json")))
        parents = [p for p in (meta.get("parents") or meta["uids"]) if p in src]; total += len(parents)
        d = os.path.join(EV, name, f"sg_shard_{i}of{a.k}"); os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "cases_Sg.jsonl"), "w", encoding="utf-8") as f: f.writelines(src[p] for p in parents)
        shutil.copyfile(os.path.join(d, "cases_Sg.jsonl"), os.path.join(d, "cases_all.jsonl"))
        json.dump({"source": MB_SRC if a.only == "mb" else LX_SRC, "regular_shard": reg, "parents": parents}, open(os.path.join(d, "shard.json"), "w"), indent=1, ensure_ascii=False)
        print(f"{d}: Sg {len(parents)}")
    print(f"{name}: {total} Sg cases")


if __name__ == "__main__":
    main()
