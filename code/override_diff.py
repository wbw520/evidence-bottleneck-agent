"""Differential rule of the Evidence-Bottleneck Agent (EBA), applied to the decision: where the DSM-5 rule of differential_ceb.py reached a
conclusion between the two best candidates, that conclusion IS the decision; every other row keeps the base decision.
The rule yields an option, not a distribution. So that the row still carries a full distribution for the influence statistics, the
log-probabilities of two options are SWAPPED: the option chosen by the rule receives the log-probability of the previous arg-max, and the
previous arg-max receives the log-probability the chosen option had. The other options keep their values, so the row is a permutation of
the read-out's log-probabilities and not a new read-out. Rows the rule changed can be recognised by comparing with --base; the field
'differential_override' marks every row for which the rule reached a conclusion (also when it agrees with the base decision).
Input: --base, the decision scores (score_ceb.py); --diff-notes, the notes written by differential_ceb.py. Output: the score rows with
logp / pred / correct updated and 'differential_override' added.
  python code/override_diff.py --base scores.jsonl --diff-notes notes_diff.jsonl --out scores_override.jsonl"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, write_jsonl


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--diff-notes", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    used = {r["uid"]: r["differential"]["used"] for r in read_jsonl(a.diff_notes) if (r.get("differential") or {}).get("used")}; out = []; n = 0
    for r in read_jsonl(a.base):
        r = dict(r); u = used.get(r["uid"])
        if u and u != r["pred"]:
            lp = dict(r["logp"]); top = max(lp, key=lp.get); lp[top], lp[u] = lp[u], lp[top]; r["logp"] = lp; r["pred"] = u; r["correct"] = int(u == r["gold"]); n += 1
        r["differential_override"] = bool(u); out.append(r)
    write_jsonl(a.out, out); print(f"override: rule decided {len(used)} texts, changed the decision in {n} of {len(out)}")


if __name__ == "__main__":
    main()
