"""Stratified subsample of cases: k parents per disorder, chosen by a hash of the uid (fixed, no seed to tune); all requested versions of each
chosen parent are concatenated into ONE cases file (uids carry the version suffix), so that a pipeline loads its model once.
Input: <root>/cases_O.jsonl and <root>/set<S>/cases_<v>.jsonl. Output: --out.
  python code/make_subsample.py --root <directory with cases_O.jsonl and set<S>/> --set G --versions O,C-,Pd,Sd,Sg,Pi,A+,Ps --per-code 3 --out sample.jsonl [--complete-only]
"""
import argparse, collections, hashlib, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--set", default="G"); ap.add_argument("--versions", required=True); ap.add_argument("--per-code", type=int, default=3)
    ap.add_argument("--out", required=True); ap.add_argument("--complete-only", action="store_true", help="only parents for which every requested version exists")
    a = ap.parse_args(); vs = a.versions.split(",")
    by_v = {v: {(r.get("parent_uid") or r["uid"]): r for r in read_jsonl(os.path.join(a.root, "cases_O.jsonl") if v == "O" else os.path.join(a.root, f"set{a.set}", f"cases_{v}.jsonl"))} for v in vs}
    parents = list(by_v["O"].values()) if "O" in by_v else read_jsonl(os.path.join(a.root, "cases_O.jsonl"))
    if a.complete_only: parents = [p for p in parents if all(p["uid"] in by_v[v] for v in vs)]
    per = collections.defaultdict(list)
    for p in sorted(parents, key=lambda p: hashlib.sha1(("subsample|" + p["uid"]).encode()).hexdigest()): per[p["code"]].append(p)
    chosen = [p for code in sorted(per) for p in per[code][: a.per_code]]; rows = []
    for p in chosen:
        for v in vs:
            r = by_v[v].get(p["uid"])
            if r: r = dict(r); r.setdefault("version", "O"); r.setdefault("parent_uid", p["uid"]); rows.append(r)
    write_jsonl(a.out, rows); n = collections.Counter(r["version"] for r in rows)
    print(f"{len(chosen)} parents from {len(per)} disorders -> {len(rows)} texts: " + ", ".join(f"{v} {n[v]}" for v in vs))


if __name__ == "__main__":
    main()
