"""Shards for the named baselines (WiseMind, MAGI, DSM5AgentFlow): the lettered cases of the evaluation accounts, versions O / Sd / Pi, rows
copied line by line (texts byte-identical), split by account into K shards so that one job stays short.
  MentalBench: E008_full/setG/cases.jsonl, the accounts with edited versions in that file (the evaluation accounts)
  LingxiDiag:  E007_lingxi12/eval_mainG/cases_{O,Sd,Pi}_mcq.jsonl (validation split, 12-class lettered options)
Writes E011_named_baselines/eval/<dataset>/shard_<i>of<K>/cases_{O,Sd,Pi}.jsonl, cases_all.jsonl (O, Sd, Pi concatenated: the method input), shard.json.
  python code/named_eval_shards.py --only mb --k 8
  python code/named_eval_shards.py --only lx --k 4
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_ROOT

EV = os.path.join(OUT_ROOT, "E011_named_baselines", "eval")
MB_SRC = os.path.join(OUT_ROOT, "E008_full", "setG", "cases.jsonl")
LX_SRC = os.path.join(OUT_ROOT, "E007_lingxi12", "eval_mainG", "cases_{v}_mcq.jsonl")
VERSIONS = ["O", "Sd", "Pi"]


def write(dirn, by_v, meta):
    os.makedirs(dirn, exist_ok=True)
    for v in VERSIONS:
        with open(os.path.join(dirn, f"cases_{v}.jsonl"), "w", encoding="utf-8") as f: f.writelines(by_v[v])
    with open(os.path.join(dirn, "cases_all.jsonl"), "w", encoding="utf-8") as f:
        for v in VERSIONS: f.writelines(by_v[v])
    json.dump(meta, open(os.path.join(dirn, "shard.json"), "w"), indent=1, ensure_ascii=False)
    print(f"{dirn}: " + ", ".join(f"{v} {len(by_v[v])}" for v in VERSIONS))


def shard(parents, k):
    parents = sorted(parents); n = len(parents)
    return [parents[i * n // k:(i + 1) * n // k] for i in range(k)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", required=True, choices=["mb", "lx"]); ap.add_argument("--k", type=int, required=True)
    a = ap.parse_args()
    if a.only == "mb":
        lines = open(MB_SRC, encoding="utf-8").readlines(); rows = [json.loads(l) for l in lines]
        evalp = {r["parent_uid"] for r in rows if r["version"] != "O"}
        have = {v: {r["parent_uid"] for r in rows if r["version"] == v} for v in VERSIONS}
        parents = sorted(p for p in evalp if all(p in have[v] for v in VERSIONS))
        print(f"MentalBench: {len(evalp)} evaluation parents, {len(parents)} with O, Sd and Pi")
        for i, part in enumerate(shard(parents, a.k)):
            ks = set(part)
            by_v = {v: [l for l, r in zip(lines, rows) if r["parent_uid"] in ks and r["version"] == v] for v in VERSIONS}
            assert all(len(by_v[v]) == len(part) for v in VERSIONS), {v: len(by_v[v]) for v in VERSIONS}
            write(os.path.join(EV, "mentalbench", f"shard_{i}of{a.k}"), by_v, {"source": MB_SRC, "parents": part})
    else:
        src = {v: open(LX_SRC.format(v=v), encoding="utf-8").readlines() for v in VERSIONS}
        rows = {v: [json.loads(l) for l in src[v]] for v in VERSIONS}
        uids = [r["uid"] for r in rows["O"]]
        print(f"LingxiDiag: {len(uids)} dialogues")
        for i, part in enumerate(shard(uids, a.k)):
            ks = set(part)
            by_v = {v: [l for l, r in zip(src[v], rows[v]) if r["uid"].split("|")[0] in ks] for v in VERSIONS}
            assert all(len(by_v[v]) == len(part) for v in VERSIONS), {v: len(by_v[v]) for v in VERSIONS}
            write(os.path.join(EV, "lingxidiag", f"shard_{i}of{a.k}"), by_v, {"source": LX_SRC, "task": "12-class", "uids": part})


if __name__ == "__main__":
    main()
