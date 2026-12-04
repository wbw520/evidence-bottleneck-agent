"""Label-redacted copy of a cases file (not used for the results in the paper): every sentence that names a diagnosis (agent_ceb.is_label, the
label filter of EBA; EBA is named ceb in file and option names) is removed by deleting its own span. Every other character of the account
(newlines, spacing) is untouched, so a text without a label sentence stays byte-identical: the read-out is sensitive to formatting, and
re-joining the split sentences with spaces changes some predictions on label-free accounts.
  python code/redact_cases.py --cases in.jsonl --out out.jsonl"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, write_jsonl
from agent_ceb import is_label, split_sentences


def redact(q):
    """The account with every diagnosis-label sentence deleted from its own span; every other character (newlines, spacing) stays as it was.
    Returns (text, number of sentences removed)."""
    n = 0
    for x in [x for x in split_sentences(q) if is_label(x)]:
        i = q.find(x)
        if i < 0: continue
        j = i + len(x)
        while j < len(q) and q[j] in " \t": j += 1            # and the spacing that followed it
        q = q[:i] + q[j:]; n += 1
    return q.strip(), n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cases", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    rows = read_jsonl(a.cases); n = 0; out = []
    for c in rows:
        q, k = redact(c["question"]); n += k; c = dict(c); c["question"] = q; out.append(c)
    write_jsonl(a.out, out); print(f"redacted: {len(out)} texts, {n} label sentences removed")


if __name__ == "__main__":
    main()
