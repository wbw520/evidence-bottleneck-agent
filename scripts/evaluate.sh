#!/usr/bin/env bash
# From score files to the aggregate results, tables and figures (CPU only). Each stage needs the runs of its dataset to be finished.
#   bash scripts/evaluate.sh <mentalbench|lingxidiag|edaic|named|hosted|clinician P1.json P2.json|tables|figures|text|all>
# Aggregates are written to $EBA_RESULTS/data, tables to $EBA_RESULTS/latex/tables, figures to $EBA_RESULTS/latex/figures.
set -euo pipefail
source "$(dirname "$0")/paths.sh"
ST=${1:?stage}; shift || true
D=$EBA_RESULTS/data; R4=qwen38_27b,qwen35,gemma4_31b,gemma4_12b
stage() {
  case $1 in
    mentalbench)
      for S in G Q; do run code/paper_table_influence.py --set $S --out $D/table1_influence_set$S.json; done                 # single prompt, ten readers
      for B in instr crit think; do run code/paper_table_influence.py --set G --cond scores_base_$B.jsonl --readers $R4 --out $D/table_mb_base_$B.json; done
      for S in G Q; do run code/paper_table_influence.py --set $S --root $OUT/E014_eba_final/mb --cond scores_eba.jsonl --readers $R4 --drop-rows "markers A+" --out $D/final/table_mb_eba_set$S.json
        run code/eba_final_eval_mb.py --set $S; done
      run code/paper_table_influence.py --set G --root $OUT/E014_eba_final/mb --cond scores_lever2.jsonl --readers $R4 --drop-rows "markers A+" --out $D/final/table_mb_lever2_setG.json   # decision step alone
      run code/paper_raw_shifts.py; run code/paper_markers_mean.py; run code/paper_common_cases.py; run code/paper_manipulation_checks.py
      run code/paper_affect_dose.py --set G --readers qwen38_27b,gemma4_31b,llama31,gpt_oss_120b --out $D/affect_dose_setG.json ;;
    lingxidiag)
      dry || mkdir -p $OUT/E007_lingxi12/analysis_mainG
      run code/lingxi_eval_baselines.py --root $OUT/E007_lingxi12/eval_mainG --out $OUT/E007_lingxi12/analysis_mainG/verdict_baselines.json
      run code/eba_final_eval_lx.py ;;
    edaic)
      run code/eba_final_eval_ed.py --readers qwen38_27b,gemma4_31b
      for c in single_instr single_crit single_think_l2; do run code/eba_final_eval_ed.py --cond $c --readers qwen38_27b,gemma4_31b; done ;;
    named) run code/named_eval_final.py ;;
    hosted) run code/api_eval.py ;;
    clinician) run code/clinician_annotation_score.py "$2" "$3" ;;
    tables) run code/eba_passes_bottleneck.py; run code/paper_make_tables.py; run code/paper_tables_final.py ;;
    figures) for f in fig1_ring fig3_ablation fig4_rewriter fig_bottleneck fig_diff fig_emotion; do run code/paper_$f.py; done ;;
    text) run code/paper_text_stats.py ;;
    *) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 1 ;;
  esac
}
if [ $ST = all ]; then for s in mentalbench lingxidiag edaic named hosted tables figures text; do stage $s; done; else stage $ST "$@"; fi
