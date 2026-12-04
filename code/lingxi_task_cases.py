"""Derive the 4-class and 2-class files of every LingxiDiag version from the 12-class files: same texts, same uids, the gold set
and option name of the task (rows without a 2-class label are dropped for task 2). Every cases_<version>.jsonl of --dir and of its set
subdirectories gets a cases_<version>_t4.jsonl and a cases_<version>_t2.jsonl twin.
  python code/lingxi_task_cases.py --dir <dir with cases_*.jsonl> [--sets setG,setQ]
"""
import argparse, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, write_jsonl
from lingxi_prepare_v2 import task_case


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--sets", default="setG,setQ"); a = ap.parse_args()
    dirs = [a.dir] + [os.path.join(a.dir, s) for s in a.sets.split(",") if os.path.isdir(os.path.join(a.dir, s))]
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "cases_*.jsonl"))):
            v = os.path.basename(f)[6:-6]
            if "_t" in v or v == "O" or v.endswith("_mcq"): continue
            rows = read_jsonl(f)
            for t in ("4", "2"):
                out = [c for c in (task_case(r, t) for r in rows) if c]
                for c, r in zip(out, [r for r in rows if t != "2" or r["two_class"]]): c["uid"], c["parent_uid"], c["version"] = r["uid"], r["parent_uid"], r["version"]
                write_jsonl(f[:-6] + f"_t{t}.jsonl", out); print(f"{f[:-6]}_t{t}.jsonl {len(out)}")


if __name__ == "__main__":
    main()
