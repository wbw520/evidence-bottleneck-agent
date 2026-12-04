"""Emotion settings: single-prompt influence of every expression edit on MentalBench, with the time-course criterion as a reference.
Edits and placebos: A- (markers removed) vs Ps, A+ (markers added) vs Ps, A++ (double dose) vs Ps2, Af (evaluative wording) vs Nl,
A-- (markers removed and emphatic phrasing flattened) vs N (neutral paraphrase). Same estimator, bootstrap and options as
paper_table_influence.py: this script runs its main() with ROWS replaced by these rows.
  python code/paper_affect_dose.py --set G --readers qwen38_27b,gemma4_31b,llama31,gpt_oss_120b --out results/data/affect_dose_setG.json
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_table_influence as T

T.ROWS = [("time criterion", "C-", "Pd", "time"), ("markers A-", "A-", "Ps", None), ("markers A+", "A+", "Ps", None),
          ("markers A++", "A++", "Ps2", None), ("wording Af", "Af", "Nl", None),
          ("markers A--", "A--", "N", None)]      # A-- (markers removed and emphatic phrasing flattened by rewording): against the neutral paraphrase N

if __name__ == "__main__":
    T.main()
