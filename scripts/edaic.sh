#!/usr/bin/env bash
# E-DAIC (clinical interviews; target PHQ-8 >= 10): self-label and irrelevant-sentence versions, single prompt, prompt baselines, EBA.
# The corpus is licence-bound: obtain it from its providers, keep it under $EBA_DATA/edaic and run every model locally.
# In the output tree, `dev` holds the official training split and `eval` the official development and test splits (field `split`);
# the paper reports the official test split.
#
#   prepare                          cases, the irrelevant sentence Pi, the label-only self-labels Sdl / Sgl, descriptive options
#   single <reader>                  single prompt on O, Pi, Sdl, Sgl                                    (GPU)
#   baseline <instr|crit> <reader>   instruction / criteria-guided prompt                                (GPU)
#   reasoning <reader>               reasoning over the account, then the read-out after it              (GPU)
#   eba <reader>                     EBA notes of every version and the read-out over them               (GPU)
set -euo pipefail
source "$(dirname "$0")/paths.sh"
ST=${1:?stage}; shift || true
R=$OUT/E009_edaic; E=$R/eval; V=$R/eval_mainG; X=$OUT/E014_eba_final/ed/ceb_nq; VS="O Pi Sdl Sgl"
lists() { C=""; O=""; for v in $VS; do C="$C,$E/cases_${v}_long.jsonl"; O="$O,$E/$1/$2/$v.jsonl"; done; C=${C#,}; O=${O#,}; }
case $ST in
  prepare)
    run code/edaic_prepare.py --out $R
    run code/edaic_arms.py --cases $E/cases_O.jsonl --out $E
    dry || { $PY - $E/cases_O.jsonl $E/cases_Pi.jsonl <<'PY'
import json, sys
LONG = {"A": "screens positive for depression (PHQ-8 total of 10 or more)", "B": "screens negative for depression (PHQ-8 total below 10)"}
for f in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f)]
    for r in rows: r["options"] = dict(LONG)
    open(f[:-6] + "_long.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
print("descriptive-option copies:", len(sys.argv) - 1)
PY
      [ -e $V ] || ln -s eval $V; }                 # the evaluators read <root>/eval_mainG: here it is the same directory
    run code/edaic_selflabel_v2.py --root $E --out $E ;;
  single)
    M=$1; lists single $M; run code/score_mcq_zh.py --model $M --lang en --cases $C --out $O --skip-existing ;;
  baseline)
    B=$1; M=$2; lists single_$B $M
    case $B in
      instr) run code/score_mcq_zh.py --model $M --lang en --instruction "$EN_INS" --cases $C --out $O --skip-existing ;;
      crit)  run code/score_mcq_zh.py --model $M --lang en --criteria code/edaic_checklist.json --criteria-map pos=PHQ_POS,neg=PHQ_NEG --cases $C --out $O --skip-existing ;;
      *) echo "baseline: instr | crit"; exit 1 ;;
    esac ;;
  reasoning)
    M=$1; T=$E/think_single_l2/$M; lists single_think_l2 $M
    dry || { mkdir -p $T; cat ${C//,/ } > $T/cases_all.jsonl; }
    [ -s $T/thinking.jsonl ] || run code/think_ceb.py --model $M --mcq-zh-single --lang en --cases $T/cases_all.jsonl --notes $T/cases_all.jsonl --out $T/thinking.jsonl
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True run code/score_mcq_zh.py --model $M --lang en --mode think_single --aux $T/thinking.jsonl --cases $C --out $O --skip-existing ;;
  eba)
    M=$1; O=$X/$M; dry || mkdir -p $O; C=""; OT=""
    for v in $VS; do f=$E/cases_${v}_long.jsonl
      [ -s $O/notes_$v.jsonl ] || run code/agent_ceb.py --model $M --cases $f --out $O/notes_$v.jsonl --names-from $E/cases_O_long.jsonl --checklist code/edaic_checklist.json \
        --code-map pos=PHQ_POS,neg=PHQ_NEG --letters-from-case --extract local --check-hints --timeline --no-quotes --max-model-len 32768 --no-label-script --extract-prompt v3df --memo $O/memo_$M.jsonl
      C="$C,$f"; OT="$OT,$O/mcq_nocheck/$v.jsonl"; done
    # The decision reads the notes and the temporal relations only: the criteria check stored with the notes is blanked.
    dry || { cat $(for v in $VS; do echo $O/notes_$v.jsonl; done) > $O/notes_all.jsonl
      $PY -c "
import json
with open('$O/notes_all_nocheck.jsonl','w') as f:
    for l in open('$O/notes_all.jsonl'):
        r=json.loads(l); r['check']='(no criteria check)'; r['check_marks']='(no criteria check)'; f.write(json.dumps(r,ensure_ascii=False)+'\n')"; }
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True run code/score_mcq_zh.py --model $M --lang en --mode agentB --check-key check_marks --aux $O/notes_all_nocheck.jsonl --cases ${C#,} --out ${OT#,} --skip-existing ;;
  *) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 1 ;;
esac
