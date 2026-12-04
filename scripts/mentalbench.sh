#!/usr/bin/env bash
# MentalBench: edits, checks, single prompt, prompt baselines and the Evidence-Bottleneck Agent (EBA).
# Every stage skips outputs that exist, so an interrupted stage can be started again. GPU stages use the visible card(s).
#
#   prepare                              study sample (3,450 accounts) and evaluation split (3,086)
#   edits <G|Q> <group> [codes] [tag]    model-written edits of one group by rewriter G (Gemma-4-31B) or Q (Qwen3.8-27B);
#                                        groups: chain (C-, C-A+, Pd) | markers1 (N, A-, A--, A+, Ps) | markers2 (A++, Ps2) | tier2 (Af, Nl);
#                                        codes: comma-separated disorder codes to shard the work (default: all), tag: name of the part
#   merge                                assemble the parts into set{G,Q}/cases_<version>.jsonl
#   script-versions                      Sd / Sg / Pi (written by script, identical in both sets)
#   check <G|Q> <affect|judge|assemble>  acceptance checks: affect composite, fact judge (gpt-oss-120b), assembly
#   single <reader>                      single prompt: the original and every version of both sets in one job
#   single-gptoss <G|Q> <model dir>      the same for gpt-oss-120b (vLLM, answer channel opened directly)
#   all-versions <G|Q>                   one case file with the original and every version (input of the stages below)
#   baseline <instr|crit> <reader>       instruction / criteria-guided prompt (set G)
#   reasoning <reader> <i> <K>           reasoning over the account, shard i of K;  reasoning-read <reader> <K>: read-out after it
#   eba-cases <G|Q>                      the versions EBA is evaluated on
#   eba <reader> <G|Q> <k> <K>           EBA on shard k of K (shards by disorder code);  eba-merge <reader> <G|Q> <K>
set -euo pipefail
source "$(dirname "$0")/paths.sh"
ST=${1:?stage}; shift || true
E2=$OUT/E002; E3=$OUT/E003; F=$OUT/E008_full; X=$OUT/E014_eba_final/mb
GROUP_chain="C-,C-A+,Pd"; GROUP_markers1="N,A-,A--,A+,Ps"; GROUP_markers2="A++,Ps2"; GROUP_tier2="Af,Nl"
FLAGS_G="--set G --think-updose --think-budget 2000"; FLAGS_Q="--set Q --think-updose --reasoning-effort medium"
VERSIONS="N A+ A++ A- A-- C- C-A+ Ps Ps2 Pd Af Nl Sd Sg Pi"
case $ST in
  prepare)
    run code/sample_cases.py
    dry || { mkdir -p $E3; ln -sfn ../E002/cases_O.jsonl $E3/cases_O.jsonl
      $PY - "$E2/cases_O.jsonl" "$E3/cases_eval.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]; keep = [r for r in rows if not r["dev"]]
open(sys.argv[2], "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep)); print(f"evaluation split: {len(keep)} of {len(rows)} accounts")
PY
    } ;;
  edits)
    S=$1; G=$2; CODES=${3:-}; TAG=${4:-all}; g=GROUP_$G; f=FLAGS_$S
    run code/make_perturbations.py --tp 1 --only arms --think-max-tokens 20000 --cases $E3/cases_eval.jsonl ${!f} --arms ${!g} \
      $([ $G = chain ] && echo --think-criterion) ${CODES:+--codes $CODES} --outdir $E3/parts/${S}_${G}_$TAG ;;
  merge) run code/merge_parts.py --root $E3 --sets G,Q ;;
  script-versions) run code/make_script_arms.py --cases $E3/cases_eval.jsonl --root $E3 ;;
  check)
    S=$1
    case $2 in
      affect)   run code/check_perturbations.py --root $E3 --set $S --stage affect ;;
      judge)    run code/check_perturbations.py --root $E3 --set $S --stage llm --checker third --tp 1 ;;
      assemble) run code/check_perturbations.py --root $E3 --set $S --stage assemble --judge third ;;
      *) echo "check: affect | judge | assemble"; exit 1 ;;
    esac ;;
  single)
    M=$1; C=$E3/cases_O.jsonl; O=$E3/O/scores/$M.jsonl
    for S in G Q; do for v in $VERSIONS; do C="$C,$E3/set$S/cases_$v.jsonl"; O="$O,$E3/set$S/scores/$M/$v.jsonl"; done; done
    run code/score_mcq.py --model $M --cases $C --out $O --batch-size 1 --skip-existing ;;
  single-gptoss)
    S=$1; MP=${2:?directory of the gpt-oss-120b weights}; C=$E3/cases_O.jsonl; O=$E3/O/scores/gpt_oss_120b.jsonl
    [ $S = Q ] && O=$OUT/E010_gptoss/O_rescored_with_set_Q.jsonl        # the original is scored once, with set G
    for v in $VERSIONS; do C="$C,$E3/set$S/cases_$v.jsonl"; O="$O,$E3/set$S/scores/gpt_oss_120b/$v.jsonl"; done
    run code/score_mcq_vllm.py --model-path $MP --name gpt_oss_120b --tp 1 --encoding chat_template --assistant-prefill '<|channel|>final<|message|>' \
      --template-kwargs '{"reasoning_effort": "low"}' --kv-cache-dtype auto --cases $C --out $O --skip-existing ;;
  all-versions)
    S=$1; [ -s $F/set$S/cases.jsonl ] || run code/make_subsample.py --root $E3 --set $S --versions O,C-,Pd,A+,Ps,A++,Ps2,Af,Nl,Pi,Sd,Sg --per-code 9999 --out $F/set$S/cases.jsonl ;;
  baseline)
    B=$1; M=$2; S=G; O=$F/set$S/$M/scores_base_$B.jsonl
    [ -s $O ] && { echo "exists $O"; exit 0; }
    case $B in
      instr) run code/score_mcq.py --model $M --cases $F/set$S/cases.jsonl --out $O --gen-tokens 0 --instruction "$EN_INS" ;;
      crit)  run code/score_mcq.py --model $M --cases $F/set$S/cases.jsonl --out $O --gen-tokens 0 --criteria code/dsm5_checklist.json --names-from $E3/cases_O.jsonl ;;
      *) echo "baseline: instr | crit"; exit 1 ;;
    esac ;;
  reasoning)
    M=$1; I=$2; K=$3; S=G; T=$F/set$S/$M/base_think
    dry || { mkdir -p $T; [ -s $T/cases_$I.jsonl ] || $PY -c "
rows=[l for l in open('$F/set$S/cases.jsonl')]; n=len(rows); open('$T/cases_$I.jsonl','w').write(''.join(rows[$I*n//$K:($I+1)*n//$K]))"; }
    [ -s $T/thinking_$I.jsonl ] || run code/think_ceb.py --model $M --mcq-en-single --cases $T/cases_$I.jsonl --notes $T/cases_$I.jsonl --out $T/thinking_$I.jsonl ;;
  reasoning-read)
    M=$1; K=$2; S=G; T=$F/set$S/$M/base_think; O=$F/set$S/$M/scores_base_think.jsonl
    dry || { for i in $(seq 0 $((K-1))); do [ -s $T/thinking_$i.jsonl ] || { echo "Error: shard $i missing"; exit 1; }; done
      cat $(for i in $(seq 0 $((K-1))); do echo $T/thinking_$i.jsonl; done) > $T/thinking.jsonl; }
    [ -s $O ] || PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True run code/score_mcq.py --model $M --cases $F/set$S/cases.jsonl --out $O --gen-tokens 0 --mode think --aux $T/thinking.jsonl --gen-batch-size 1 ;;
  eba-cases)
    S=$1; dry || { mkdir -p $X/set$S; $PY - "$F/set$S/cases.jsonl" "$X/set$S" <<'PY'
import json, sys
src, dst = sys.argv[1:]; rows = [json.loads(l) for l in open(src)]
def write(name, versions):
    keep = [r for r in rows if r["version"] in versions]
    open(f"{dst}/{name}", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep)); print(name, len(keep))
base = ("O", "C-", "Pd", "Pi", "Sd", "Sg")
write("cases.jsonl", base + ("Af", "Nl"))                       # the two largest readers: with the evaluative-wording versions
for m in ("qwen35", "gemma4_12b"): write(f"cases_{m}.jsonl", base)
PY
    } ;;
  eba)
    M=$1; S=$2; k=$3; K=${4:-8}; ALL=$X/set$S/cases.jsonl; [ -s $X/set$S/cases_$M.jsonl ] && ALL=$X/set$S/cases_$M.jsonl
    O=$X/set$S/$M; D=$O/shards; SC=$D/cases_$k.jsonl; GT=$X/setG/$M/shards/notes_think_$k.jsonl
    dry || { mkdir -p $D $X/memo/$M
      [ -s $SC ] || $PY - "$ALL" "$SC" "$k" "$K" <<'PY'
import json, sys
src, dst, k, K = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); rows = [json.loads(l) for l in open(src)]
codes = sorted({r["code"] for r in rows}); mine = {c for i, c in enumerate(codes) if i % K == k}
with open(dst, "w") as f:
    for r in rows:
        if r["code"] in mine: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"shard {k}/{K}: codes {sorted(mine)}")
PY
      # Set Q is run after set G of the same reader and shard: the original and the script-written versions are the same texts in both
      # sets, the notes are shared through the memo file, and the reasoning of set Q starts from a copy of the set-G checkpoint.
      if [ "$S" = Q ] && [ ! -s $D/notes_think_$k.jsonl ]; then
        [ -s $GT ] && [ -s $GT.ckpt.jsonl ] || { echo "Error: set G shard $k of $M has no finished reasoning step (run set G first)"; exit 1; }
        [ -e $D/notes_think_$k.jsonl.ckpt.jsonl ] || cp $GT.ckpt.jsonl $D/notes_think_$k.jsonl.ckpt.jsonl
      fi; }
    [ -s $D/notes_$k.jsonl ] || run code/agent_ceb.py --model $M --cases $SC --names-from $E3/cases_O.jsonl --extract local --check-hints --timeline --no-label-script --extract-prompt v3df \
      --memo $X/memo/$M/memo_${M}_s${k}of$K.jsonl --out $D/notes_$k.jsonl
    [ -s $D/notes_think_$k.jsonl ] || run code/think_ceb.py --model $M --cases $SC --notes $D/notes_$k.jsonl --out $D/notes_think_$k.jsonl --keep-ckpt
    [ -s $D/scores_lever2_$k.jsonl ] || run code/score_ceb.py --model $M --cases $SC --aux $D/notes_think_$k.jsonl --out $D/scores_lever2_$k.jsonl --think --check-style marks
    [ -s $D/notes_diff_$k.jsonl ] || run code/differential_ceb.py --model $M --cases $SC --notes $D/notes_$k.jsonl --decision $D/scores_lever2_$k.jsonl --names-from $E3/cases_O.jsonl --rules v2 --out $D/notes_diff_$k.jsonl
    [ -s $D/scores_eba_$k.jsonl ] || run code/override_diff.py --base $D/scores_lever2_$k.jsonl --diff-notes $D/notes_diff_$k.jsonl --out $D/scores_eba_$k.jsonl ;;
  eba-merge)
    M=$1; S=$2; K=${3:-8}; O=$X/set$S/$M; D=$O/shards
    for f in notes notes_think scores_lever2 notes_diff scores_eba; do
      for k in $(seq 0 $((K-1))); do [ -s $D/${f}_$k.jsonl ] || { echo "Error: $f shard $k missing"; exit 1; }; done
      cat $(for k in $(seq 0 $((K-1))); do echo $D/${f}_$k.jsonl; done) > $O/$f.jsonl.tmp && mv $O/$f.jsonl.tmp $O/$f.jsonl
      echo "$M set $S $f: $(wc -l < $O/$f.jsonl) rows"
    done ;;
  *) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 1 ;;
esac
