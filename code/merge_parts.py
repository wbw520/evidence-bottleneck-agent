"""Assemble the model-written versions from generation shards: one make_perturbations.py output directory per set x group of versions x slice
of disorder codes, named <root>/parts/<S>_*/. For every set and version the cases_<v>.jsonl and rejects_<v>.jsonl of all shards are concatenated;
a parent that appears twice for one version is an error (that version is not written); the disorder codes covered are compared with the
originals and any gap is reported (the version is then written anyway and flagged incomplete). Nothing is edited.
Output: <root>/set<S>/cases_<v>.jsonl, rejects_<v>.jsonl and merge_manifest.json (which shard contributed what).
  python code/merge_parts.py --root <OUT_ROOT>/E003 --sets G,Q [--versions N,A-,...]
"""
import argparse, collections, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, write_jsonl


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--sets", default="G,Q"); ap.add_argument("--versions", default="")
    ap.add_argument("--parents", default="", help="the cases the shards were generated from (default: <root>/cases_eval.jsonl if present, else cases_O.jsonl)"); a = ap.parse_args()
    par = a.parents or (os.path.join(a.root, "cases_eval.jsonl") if os.path.exists(os.path.join(a.root, "cases_eval.jsonl")) else os.path.join(a.root, "cases_O.jsonl"))
    code = {c["uid"]: c["code"] for c in read_jsonl(par)}; all_codes = set(code.values()); ok_all = True
    for S in a.sets.split(","):
        parts = sorted(d for d in glob.glob(os.path.join(a.root, "parts", f"{S}_*")) if os.path.isdir(d)); versions = a.versions.split(",") if a.versions else sorted({os.path.basename(f)[6:-6] for d in parts for f in glob.glob(os.path.join(d, "cases_*.jsonl"))})
        out = os.path.join(a.root, f"set{S}"); os.makedirs(out, exist_ok=True); prov = {}
        for v in versions:
            rows, rej, seen, src = [], [], collections.Counter(), []
            for d in parts:
                f = os.path.join(d, f"cases_{v}.jsonl")
                if not os.path.exists(f): continue
                r_ = read_jsonl(f); j_ = read_jsonl(os.path.join(d, f"rejects_{v}.jsonl")) if os.path.exists(os.path.join(d, f"rejects_{v}.jsonl")) else []
                rows += r_; rej += j_; src.append({"part": os.path.basename(d), "cases": len(r_), "rejects": len(j_)})
                for r in r_ + j_: seen[r.get("parent_uid") or r["uid"].split("|")[0]] += 1
            dup = [u for u, n in seen.items() if n > 1]; covered = {code[u] for u in seen if u in code}; missing = sorted(all_codes - covered)
            if dup: print(f"set {S} {v}: {len(dup)} parents appear more than once - NOT written"); ok_all = False; continue
            write_jsonl(os.path.join(out, f"cases_{v}.jsonl"), rows); write_jsonl(os.path.join(out, f"rejects_{v}.jsonl"), rej)
            prov[v] = {"parts": src, "n_cases": len(rows), "n_rejects": len(rej), "parents_covered": len(seen), "codes_missing": missing}
            print(f"set {S} {v}: {len(rows)} rewrites + {len(rej)} rejects from {len(src)} shards, {len(seen)}/{len(code)} parents" + (f"  INCOMPLETE, codes missing: {missing}" if missing else ""))
            ok_all = ok_all and not missing
        json.dump(prov, open(os.path.join(out, "merge_manifest.json"), "w"), indent=1)
    print("complete" if ok_all else "incomplete")


if __name__ == "__main__":
    main()
