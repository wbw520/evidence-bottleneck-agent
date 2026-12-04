"""E-DAIC -> cases files. E-DAIC is distributed under a licence: the outputs contain the transcripts and must not be redistributed; this script
prints counts only, never text.
Account = the participant's ASR segments (Transcript.csv: Start_Time, End_Time, Text, Confidence) in time order, one segment per line
(there is no '[k] text' numbering in the account). Labels: PHQ_Binary (PHQ-8 >= 10) from the split files, the eight item scores from
Detailed_PHQ8_Labels.csv.
Input: DATA_ROOT/edaic/{<id>_P.tar.gz, train_split.csv, dev_split.csv, test_split.csv, Detailed_PHQ8_Labels.csv}. Output: two cases files,
  <out>/dev/cases_O.jsonl    the official TRAIN split (used for development only)
  <out>/eval/cases_O.jsonl   the official DEVELOPMENT and TEST splits; the field `split` ('dev' | 'test') says which. The paper reports the
                             official test split (split == 'test').
Case schema: uid, code = 'pos' | 'neg', gold_set = [code], options {'A': 'yes', 'B': 'no'} (score_mcq_zh letters: A = screens positive, B = negative),
gold = 'A' | 'B', gold_letters, phq8 (total), items {name: score}, split, gender, n_segments, question = the account.
  python code/edaic_prepare.py --out <OUT_ROOT>/E009_edaic
"""
import argparse, csv, io, os, sys, tarfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA_ROOT, write_jsonl

DATA = os.path.join(DATA_ROOT, "edaic")
ITEMS = ["PHQ_8NoInterest", "PHQ_8Depressed", "PHQ_8Sleep", "PHQ_8Tired", "PHQ_8Appetite", "PHQ_8Failure", "PHQ_8Concentrating", "PHQ_8Moving"]


def transcript(pid):
    with tarfile.open(os.path.join(DATA, f"{pid}_P.tar.gz")) as tf:
        m = next((x for x in tf.getmembers() if x.name.endswith("_Transcript.csv")), None)
        if m is None: return None
        rows = list(csv.DictReader(io.TextIOWrapper(tf.extractfile(m), encoding="utf-8")))
    rows.sort(key=lambda r: float(r["Start_Time"])); segs = [r["Text"].strip() for r in rows if r["Text"].strip()]
    return segs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    items = {r["Participant_ID"]: {k: int(r[k]) for k in ITEMS} for r in csv.DictReader(open(os.path.join(DATA, "Detailed_PHQ8_Labels.csv")))}
    out = {"dev": [], "eval": []}; missing = 0
    for split, dest in (("train", "dev"), ("dev", "eval"), ("test", "eval")):
        for r in csv.DictReader(open(os.path.join(DATA, f"{split}_split.csv"))):
            pid = r["Participant_ID"].strip(); segs = transcript(pid)
            if not segs: missing += 1; continue
            pos = r["PHQ_Binary"].strip() == "1"; code = "pos" if pos else "neg"
            out[dest].append({"uid": f"edaic-{pid}", "code": code, "gold_set": [code], "options": {"A": "yes", "B": "no"}, "option_codes": {"A": "pos", "B": "neg"}, "gold": "A" if pos else "B",
                              "gold_letters": ["A" if pos else "B"], "phq8": int(r["PHQ_Score"]), "items": items.get(pid, {}), "split": split, "gender": r["Gender"], "n_segments": len(segs),
                              "question": "\n".join(segs)})
    for dest, rows in out.items():
        write_jsonl(os.path.join(a.out, dest, "cases_O.jsonl"), rows)
        n = len(rows); print(f"{dest}: {n} participants, positives {sum(r['code'] == 'pos' for r in rows)}, segments/participant median {sorted(r['n_segments'] for r in rows)[n // 2]}, "
                             f"words/participant median {sorted(len(r['question'].split()) for r in rows)[n // 2]}")
    print(f"missing transcripts: {missing}")


if __name__ == "__main__":
    main()
