"""lingxi_eval_final.py with the prompt baselines as conditions: besides single, esc and red it reads <root>/single_instr (an added instruction),
<root>/single_think (reasoning over the account) and <root>/single_crit (criteria-guided prompt), and compares every condition with the single prompt.
  python code/lingxi_eval_baselines.py --root <eval dir> [--boot 2000] [--out <file.json>]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lingxi_eval_final as F
F.CONDS = {"single": "single_mcq", "esc": "ceb:mcq_esc", "red": "single_mcq_red", "instr": "single_instr", "think": "single_think", "crit": "single_crit"}
F.PAIRED = tuple(c for c in F.CONDS if c != "single")
if __name__ == "__main__":
    F.main()
