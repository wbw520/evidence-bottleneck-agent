"""Criterion shards for the named baselines: C- (criterion removal) and Pd (deletion placebo) of the accounts that enter the criterion
influence, in the SAME partition as the O / Sd / Pi shards (named_eval_shards.py, run first), rows copied line by line (texts byte-identical).
  MentalBench: E008_full/setG/cases.jsonl, accounts whose C- AND Pd passed the edit checks (E003/setG/checks_third.jsonl) - the pairs of
               paper_table_influence.py
  LingxiDiag:  E007_lingxi12/eval_mainG/setG/cases_{C-,Pd}_mcq.jsonl, dialogues that have both versions, 12-class lettered options
Writes E011_named_baselines/eval/<dataset>/crit_shard_<i>of<K>/cases_{O,C-,Pd}.jsonl (O = the originals of these accounts, copied from the
regular shard, so that the original is read out in the same job), cases_all.jsonl (C-, Pd: the method input), shard.json.
  python code/named_eval_shards_crit.py --only mb --k 8
  python code/named_eval_shards_crit.py --only lx --k 4
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_ROOT

EV = os.path.join(OUT_ROOT, "E011_named_baselines", "eval")
MB_SRC = os.path.join(OUT_ROOT, "E008_full", "setG", "cases.jsonl"); MB_CHECKS = os.path.join(OUT_ROOT, "E003", "setG", "checks_third.jsonl")
LX_SRC = os.path.join(OUT_ROOT, "E007_lingxi12", "eval_mainG", "setG", "cases_{v}_mcq.jsonl")
VERSIONS = ["C-", "Pd"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", required=True, choices=["mb", "lx"]); ap.add_argument("--k", type=int, required=True)
    a = ap.parse_args(); name = {"mb": "mentalbench", "lx": "lingxidiag"}[a.only]
    if a.only == "mb":
        lines = open(MB_SRC, encoding="utf-8").readlines(); rows = [json.loads(l) for l in lines]
        ok = {(r["parent_uid"], r["version"]) for r in map(json.loads, open(MB_CHECKS)) if r["pass"]}
        src = {v: {r["parent_uid"]: l for l, r in zip(lines, rows) if r["version"] == v and (r["parent_uid"], v) in ok} for v in VERSIONS}
    else:
        src = {v: {json.loads(l)["uid"].split("|")[0]: l for l in open(LX_SRC.format(v=v), encoding="utf-8")} for v in VERSIONS}
    pairs = set(src["C-"]) & set(src["Pd"]); total = 0
    for i in range(a.k):
        reg = os.path.join(EV, name, f"shard_{i}of{a.k}"); meta = json.load(open(os.path.join(reg, "shard.json")))
        parents = [p for p in (meta.get("parents") or meta["uids"]) if p in pairs]; ks = set(parents); total += len(parents)
        o_lines = [l for l in open(os.path.join(reg, "cases_O.jsonl"), encoding="utf-8") if json.loads(l)["uid"] in ks]
        assert len(o_lines) == len(parents), (len(o_lines), len(parents))
        d = os.path.join(EV, name, f"crit_shard_{i}of{a.k}"); os.makedirs(d, exist_ok=True)
        by_v = {"O": o_lines, **{v: [src[v][p] for p in parents] for v in VERSIONS}}
        for v, ls in by_v.items():
            with open(os.path.join(d, f"cases_{v}.jsonl"), "w", encoding="utf-8") as f: f.writelines(ls)
        with open(os.path.join(d, "cases_all.jsonl"), "w", encoding="utf-8") as f:
            for v in VERSIONS: f.writelines(by_v[v])
        json.dump({"source": MB_SRC if a.only == "mb" else LX_SRC, "regular_shard": reg, "parents": parents}, open(os.path.join(d, "shard.json"), "w"), indent=1, ensure_ascii=False)
        print(f"{d}: O {len(o_lines)}, C- {len(by_v['C-'])}, Pd {len(by_v['Pd'])}")
    assert total == len(pairs), (total, len(pairs)); print(f"{name}: {total} parents with C- and Pd")


if __name__ == "__main__":
    main()
