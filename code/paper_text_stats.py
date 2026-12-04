"""Three statistics quoted in the text, computed from the aggregate result files in <RESULTS_ROOT>/data:
  1. agreement of the influence estimates between the two rewriters (set G vs set Q): Pearson r over six influence measures for the ten
     single-prompt readers and the four EBA readers (the 9B / 12B readers have no evaluative-wording versions under EBA);
  2. the number of evaluations whose edited account had the same evidence record as the original, and how many of them changed the
     decision (MentalBench and LingxiDiag: four readers; E-DAIC: the two largest);
  3. the ordering counts: in how many of the ten readers a self-label has greater influence than a time-course / symptom criterion.
Reads table1_influence_set{G,Q}.json, final/table_mb_eba_set{G,Q}.json (paper_table_influence.py) and final/passes_bottleneck.json
(eba_passes_bottleneck.py). The medians across the eight readers of Fig. 1(b) are printed by paper_fig1_ring.py, the common-case counts by
paper_common_cases.py.
  python code/paper_text_stats.py
"""
import json, math
from common import RESULTS_ROOT

D = f"{RESULTS_ROOT}/data"
R10 = ["qwen38_27b", "gemma4_31b", "qwen35", "gemma4_12b", "gemma4_e4b", "llama31", "phi4", "granite", "falcon3", "gpt_oss_120b"]
R4 = R10[:4]; R2 = R10[:2]
MEASURES = ["symptom criterion", "time criterion", "wrong label Sd", "right label Sg", "irrelevant Pi", "wording Af"]


def readers(name): return json.load(open(f"{D}/{name}.json"))["readers"]


def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))


def main():
    G = {"single": readers("table1_influence_setG"), "eba": readers("final/table_mb_eba_setG")}
    Q = {"single": readers("table1_influence_setQ"), "eba": readers("final/table_mb_eba_setQ")}
    pairs = [(G[c][m][k]["value"], Q[c][m][k]["value"]) for c, ms in (("single", R10), ("eba", R4)) for m in ms for k in MEASURES
             if not (c == "eba" and k == "wording Af" and m in ("qwen35", "gemma4_12b"))]
    print(f"rewriter agreement: Pearson r = {pearson(*zip(*pairs)):.4f} over {len(pairs)} influence values (set G vs set Q)")

    b = json.load(open(f"{D}/final/passes_bottleneck.json")); same = changed = 0
    for ds, ms in (("mentalbench", R4), ("lingxidiag", R4), ("edaic", R2)):
        for m in ms:
            for row in b[ds][m].values():
                same += row["identical_input"]; changed += row["decision_changed_on_identical_input"]
    print(f"identical evidence record: {same:,} evaluations, {changed} with a changed decision")

    for S, T in (("G", G["single"]), ("Q", Q["single"])):
        n = lambda a, c: sum(T[m][a]["value"] > T[m][c]["value"] for m in R10)
        print(f"set {S}, readers (of {len(R10)}) in which the label outweighs the criterion: wrong label > time-course {n('wrong label Sd', 'time criterion')}, "
              f"> symptom {n('wrong label Sd', 'symptom criterion')}; correct label > time-course {n('right label Sg', 'time criterion')}, "
              f"> symptom {n('right label Sg', 'symptom criterion')}; symptom > time-course {n('symptom criterion', 'time criterion')}")


if __name__ == "__main__":
    main()
