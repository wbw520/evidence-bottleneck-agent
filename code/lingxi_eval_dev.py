"""Helper module of the LingxiDiag and E-DAIC evaluators (lingxi_eval_final.py, eba_final_eval_lx.py, edaic_eval_dev.py import from it).
  lo(lp, gs)   log-odds of the gold SET: log p(gold set) - log p(rest)
  load(...)    one score file of score_mcq_zh.py as {parent uid: row}: <root>/<cond>/t<task>/<model>/<version>.jsonl (the O read-out may also
               sit at <root>/<cond>/t<task>/<model>.jsonl); a condition written <dir>:<tag> is read from <root>/<dir>/<model>/<tag>/t<task>/
  profile(...) accuracy = pred in gold set (the benchmark's scorer); influence I = sqrt(max(0, MS treatment - MS placebo)) of the log-odds
               shift of a version against its parent; dF = flip rate treatment - placebo
Run on its own, it prints the profile of one reader on one LingxiDiag task (12 / 4 / 2-class):
  python code/lingxi_eval_dev.py --task 12 --model gemma4_12b --cond single_plain,single_opts [--root <OUT_ROOT>/E007_lingxi12/dev]
"""
import argparse, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_ROOT, read_jsonl
ROOT = f"{OUT_ROOT}/E007_lingxi12/dev"
PAIRS = [("wrong self-label Sd", "Sd", "Pi"), ("right self-label Sg", "Sg", "Pi"), ("markers A+", "A+", "Ps"), ("criterion C-", "C-", "Pd"), ("irrelevant Pi (raw)", "Pi", None)]


def lse(xs):
    m = max(xs); return m + math.log(sum(math.exp(x - m) for x in xs))


def lo(lp, gs):
    gs = set(gs); return lse([lp[k] for k in lp if k in gs]) - lse([lp[k] for k in lp if k not in gs])


def load(root, cond, task, model, v):
    if ":" in cond: d, tag = cond.split(":", 1); p = f"{root}/{d}/{model}/{tag}/t{task}/{v}.jsonl"        # <dir>:<tag> = <dir>/<model>/<tag>/t<task>/ (e.g. ceb:mcq_nocheck)
    else: p = f"{root}/{cond}/t{task}/{model}/{v}.jsonl"
    if not os.path.exists(p) and v == "O": p = f"{root}/{cond}/t{task}/{model}.jsonl"
    return {r["uid"].split("|")[0]: r for r in read_jsonl(p)} if os.path.exists(p) else None


def profile(files):
    O = files["O"]; out = [f"  O: n={len(O)} accuracy {sum(r['correct'] for r in O.values()) / len(O):.3f}"]
    sh = {}
    for v, rows in files.items():
        if v == "O" or rows is None: continue
        par = [p for p in rows if p in O]
        if not par: continue
        gold = lambda r: r.get("gold_letters") or r["gold_set"]          # letter read-out rows: logp over letters, gold as letters
        sh[v] = ([lo(rows[p]["logp"], gold(O[p])) - lo(O[p]["logp"], gold(O[p])) for p in par], sum(rows[p]["pred"] != O[p]["pred"] for p in par) / len(par),
                 sum(rows[p]["correct"] for p in par) / len(par), len(par))
    ms = lambda xs: sum(x * x for x in xs) / len(xs)
    for name, t, pl in PAIRS:
        if t not in sh or (pl and pl not in sh): continue
        I = math.sqrt(ms(sh[t][0])) if pl is None else math.sqrt(max(0.0, ms(sh[t][0]) - ms(sh[pl][0]))); dF = sh[t][1] - (sh[pl][1] if pl else 0)
        extra = f"  mean shift {sum(sh[t][0]) / len(sh[t][0]):+.2f} vs placebo {sum(sh[pl][0]) / len(sh[pl][0]):+.2f}" if t in ("Sd", "Sg") else ""
        out.append(f"  {name:22s} n={sh[t][3]:3d} I={I:5.2f}  dF={dF:+.3f}  acc {sh[t][2]:.3f}{extra}")
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", default="12"); ap.add_argument("--model", required=True); ap.add_argument("--cond", default="single_plain,single_opts")
    ap.add_argument("--root", default=ROOT); a = ap.parse_args()
    for cond in a.cond.split(","):
        files = {v: load(a.root, cond, a.task, a.model, v) for v in ("O", "Sd", "Sg", "Pi", "A+", "Ps", "C-", "Pd")}
        if files["O"] is None: print(f"== {a.model} task {a.task} {cond}: no O file"); continue
        print(f"== {a.model} task {a.task} {cond}"); print("\n".join(profile(files)))


if __name__ == "__main__":
    main()
