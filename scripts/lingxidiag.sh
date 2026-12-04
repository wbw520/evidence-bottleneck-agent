#!/usr/bin/env bash
# LingxiDiag (Chinese consultations; 12-, 4- and 2-class label sets): edits, single prompt, prompt baselines, EBA and the emotion edits.
# Every stage skips outputs that exist. Readers are the keys of code/common.py.
#
#   prepare                            cases of the validation split, script-written versions Sd / Sg / Pi
#   criterion-edits                    criterion removal C- and its deletion placebo Pd, written by Gemma-4-31B (set G)        (GPU)
#   views                              per-task and lettered copies of every case file
#   single <reader>                    single prompt, every version, three label sets                                           (GPU)
#   baseline <instr|crit> <reader>     instruction / criteria-guided prompt                                                     (GPU)
#   reasoning <reader>                 reasoning over the account, then the read-out after it (each label set with its own reasoning) (GPU)
#   emotion-edits <standard|dose>      expression edits by Gemma-4-31B with their checks: A+r, Psr, Af, Nl | A++r, Ps2r, A-r, A--r, Nr (GPU)
#   emotion-single <reader>            single prompt on the expression edits, 12-class                                          (GPU)
#   eba <reader> <notes1|notes2|readout>   EBA notes of O Sd Sg Pi C- Pd | of A+r Psr Af Nl | read-out over the notes            (GPU)
set -euo pipefail
source "$(dirname "$0")/paths.sh"
ST=${1:?stage}; shift || true
R=$OUT/E007_lingxi12; E=$R/eval; V=$R/eval_mainG; A=$R/eval_affect; D=$A/affectG; X=$OUT/E014_eba_final/lx/ceb
VS="O Sd Sg Pi C- Pd"; TASKS="12 4 2"; STD="A+r Psr Af Nl"; DOSE="A++r Ps2r A-r A--r Nr"
sfx() { [ "$1" = 12 ] && echo "" || echo "_t$1"; }
src() { case $1 in C-|Pd) echo $E/setG/cases_$1;; *) echo $E/cases_$1;; esac; }          # case file of a version, without suffix
lists() {                                                                                  # C / O: case and score files of condition $1 for reader $2
  C=""; O=""; for t in $TASKS; do for v in $VS; do C="$C,$(src $v)$(sfx $t)_mcq.jsonl"; O="$O,$E/$1/t$t/$2/$v.jsonl"; done; done; C=${C#,}; O=${O#,}; }
case $ST in
  prepare)
    run code/lingxi_prepare_v2.py --out $R
    dry || { mkdir -p $E; for t in $TASKS; do cp -n $R/eval_source/cases_O_t$t.jsonl $E/; done; cp -n $R/eval_source/cases_O_t12.jsonl $E/cases_O.jsonl
      [ -e $V ] || ln -s eval $V; }                 # the evaluators read <root>/eval_mainG: here it is the same directory
    run code/lingxi_script_arms.py --cases $E/cases_O.jsonl --out $E ;;
  criterion-edits)
    [ -s $E/setG/cases_Pd.jsonl ] || run code/lingxi_criterion_arms.py --model gemma4_31b --nonclin separate --cases $E/cases_O.jsonl --out $E/setG ;;
  views)
    run code/lingxi_task_cases.py --dir $E --sets setG; run code/lingxi_mcq_cases.py --root $R --sets setG --dirs eval ;;
  single)
    M=$1; lists single_mcq $M; run code/score_mcq_zh.py --model $M --cases $C --out $O --skip-existing ;;
  baseline)
    B=$1; M=$2; lists single_$B $M
    case $B in
      instr) run code/score_mcq_zh.py --model $M --instruction "$ZH_INS" --cases $C --out $O --skip-existing ;;
      crit)  TASKS=12; lists single_$B $M                 # the checklist holds the 12 ICD-10 categories: reported for the 12-class set
             run code/score_mcq_zh.py --model $M --criteria code/lingxi_checklist.json --cases $C --out $O --skip-existing ;;
      *) echo "baseline: instr | crit"; exit 1 ;;
    esac ;;
  reasoning)
    M=$1; T=$E/think_single/$M; dry || mkdir -p $T
    for t in $TASKS; do
      C=""; O=""; for v in $VS; do C="$C,$(src $v)$(sfx $t)_mcq.jsonl"; O="$O,$E/single_think/t$t/$M/$v.jsonl"; done; C=${C#,}; O=${O#,}
      dry || cat ${C//,/ } > $T/cases_t$t.jsonl
      [ -s $T/thinking_t$t.jsonl ] || run code/think_ceb.py --model $M --mcq-zh-single --cases $T/cases_t$t.jsonl --notes $T/cases_t$t.jsonl --out $T/thinking_t$t.jsonl
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True run code/score_mcq_zh.py --model $M --mode think_single --aux $T/thinking_t$t.jsonl --cases $C --out $O --skip-existing
    done ;;
  emotion-edits)
    # `standard` first: it also scores the originals; `dose` then adds its versions to the same check files (--only).
    case $1 in standard) ARMS=$STD; ONLY="";; dose) ARMS=$DOSE; ONLY="--only ${DOSE// /,}";; *) echo "emotion-edits: standard | dose"; exit 1;; esac
    ARMS=${ARMS// /,}; K="--constants code/affect_constants_lingxi.json"
    dry || { mkdir -p $D; for f in cases_O.jsonl cases_O_mcq.jsonl; do [ -e $A/$f ] || ln -s ../eval/$f $A/$f; done; }
    run code/rep_affect_arms.py --lang zh --cases $E/cases_O.jsonl --out $D --arms $ARMS
    run code/rep_affect_checks.py --lang zh --dir $D --root $A --stage affect $ONLY $K
    run code/rep_affect_checks.py --lang zh --dir $D --root $A --stage llm $ONLY
    run code/rep_affect_checks.py --lang zh --dir $D --root $A --stage assemble $K
    run code/rep_affect_checks.py --lang zh --dir $D --root $A --stage finalize
    dry || for v in ${ARMS//,/ }; do for s in "" _mcq; do ln -sf ../eval_affect/cases_$v$s.jsonl $E/cases_$v$s.jsonl; done; done ;;
  emotion-single)
    M=$1; C=""; O=""; for v in $STD $DOSE; do C="$C,$E/cases_${v}_mcq.jsonl"; O="$O,$E/single_mcq/t12/$M/$v.jsonl"; done
    run code/score_mcq_zh.py --model $M --cases ${C#,} --out ${O#,} --skip-existing ;;
  eba)
    M=$1; O=$X/$M; dry || mkdir -p $O
    notes() { local C="" N=""; for v in "$@"; do [ -s $O/notes_$v.jsonl ] || { C="$C,$(src $v).jsonl"; N="$N,$O/notes_$v.jsonl"; }; done
      [ -z "$C" ] || run code/lingxi_ceb.py --model $M --timeline --no-label-script --extract-prompt v3df --ckpt $O/ckpt_$M.jsonl --cases ${C#,} --out ${N#,}; }
    case $2 in
      notes1) notes $VS ;;
      notes2) dry || [ -s $O/notes_Pd.jsonl ] || { echo "Error: notes1 not finished"; exit 1; }; notes $STD ;;
      readout)
        # The decision reads the notes and the temporal relations only: the criteria check stored with the notes is blanked.
        dry || { for v in $VS $STD; do [ -s $O/notes_$v.jsonl ] || { echo "Error: notes_$v missing"; exit 1; }; done
          cat $(for v in $VS $STD; do echo $O/notes_$v.jsonl; done) > $O/notes_all.jsonl
          $PY -c "
import json
with open('$O/notes_all_nocheck.jsonl','w') as f:
    for l in open('$O/notes_all.jsonl'):
        r=json.loads(l); r['check_marks']='（未核查）'; r['check']='（未核查）'; f.write(json.dumps(r,ensure_ascii=False)+'\n')"; }
        CT=""; OT=""
        for v in $VS $STD; do CT="$CT,$(src $v)_mcq.jsonl"; OT="$OT,$O/mcq_nocheck/t12/$v.jsonl"; done
        for t in 4 2; do for v in $VS; do CT="$CT,$(src $v)$(sfx $t)_mcq.jsonl"; OT="$OT,$O/mcq_nocheck/t$t/$v.jsonl"; done; done
        run code/score_mcq_zh.py --model $M --mode agentB --check-key check_marks --aux $O/notes_all_nocheck.jsonl --cases ${CT#,} --out ${OT#,} --skip-existing ;;
      *) echo "eba: notes1 | notes2 | readout"; exit 1 ;;
    esac ;;
  *) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 1 ;;
esac
