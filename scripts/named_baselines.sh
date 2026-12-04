#!/usr/bin/env bash
# Diagnostic-agent baselines for fixed accounts: the diagnostic steps of WiseMind, MAGI (PsyCoT) and DSM5AgentFlow, re-implemented in
# code/named_baselines.py from each paper and its released prompts, trees or code, with the same letter read-out appended.
# Readers in the paper: qwen38_27b, gemma4_31b. MentalBench (set G) uses K = 8 shards, LingxiDiag (12-class) K = 4.
# The third-party sources are not distributed: see "Diagnostic-agent baselines" in the README for the files expected under
# $EBA_OUT/E011_named_baselines/sources/.
#
#   shards <mb|lx> <K>                                        write the shard case files (CPU; after the single-prompt stages of the dataset)
#   run <mb|lx> <method> <reader> <base|sg|crit> <i> <K>      one shard: method trace, then the read-out after the trace       (GPU)
#       method: wisemind | magi | dsm5agentflow;  base = O, Sd, Pi;  sg = Sg;  crit = C-, Pd (after `base` of the same shard)
set -euo pipefail
source "$(dirname "$0")/paths.sh"
ST=${1:?stage}; shift || true
E=$OUT/E011_named_baselines/eval
BUDGETS="--budget-node 1024 --budget-magi 3072 --budget-obs 2048 --budget-diag 1536"
case $ST in
  shards)
    DS=$1; K=$2; for s in named_eval_shards named_eval_shards_sg named_eval_shards_crit; do run code/$s.py --only $DS --k $K; done ;;
  run)
    DS=$1; ME=$2; M=$3; G=$4; I=$5; K=$6
    case $DS in mb) N=mentalbench;; lx) N=lingxidiag;; *) echo "dataset: mb | lx"; exit 1;; esac
    case $ME in wisemind|magi|dsm5agentflow) ;; *) echo "method: wisemind | magi | dsm5agentflow"; exit 1;; esac
    case $G in base) P=""; VS="O Sd Pi";; sg) P="sg_"; VS="Sg";; crit) P="crit_"; VS="O C- Pd";; *) echo "group: base | sg | crit"; exit 1;; esac
    S=$E/$N/${P}shard_${I}of${K}; O=$E/$N/$ME/$M/${P}shard_${I}of${K}; REG=$E/$N/$ME/$M/shard_${I}of${K}; AUX=$O/traces.jsonl
    dry || { [ -s $S/cases_all.jsonl ] || { echo "Error: shard $S missing (run the shards stage first)"; exit 1; }; mkdir -p $O; }
    [ -s $O/traces.jsonl ] || run code/named_baselines.py --method $ME --model $M --cases $S/cases_all.jsonl --out $O/traces.jsonl $BUDGETS
    if [ $G = crit ]; then          # the original is read out again in this job, with its trace from the regular shard
      AUX=$O/traces_aux.jsonl
      dry || $PY - "$S/cases_O.jsonl" "$REG/traces.jsonl" "$O/traces.jsonl" "$AUX" <<'PY'
import json, sys
cases_o, reg, new, out = sys.argv[1:]; want = {json.loads(l)["uid"] for l in open(cases_o)}; n = 0
with open(out, "w") as f:
    for l in open(reg):
        if json.loads(l)["uid"] in want: f.write(l); n += 1
    assert n == len(want), f"originals without a trace in the regular shard: {len(want) - n}"
    for l in open(new): f.write(l)
print(f"read-out traces: {n} originals + the C- / Pd traces")
PY
    fi
    C=""; R=""; for v in $VS; do C="$C,$S/cases_$v.jsonl"; R="$R,$O/scores_$v.jsonl"; done; C=${C#,}; R=${R#,}
    case $DS in
      mb) PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True run code/score_mcq.py --model $M --cases $C --out $R --gen-tokens 0 --mode think --aux $AUX --gen-batch-size 1 --skip-existing ;;
      lx) PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True run code/score_mcq_zh.py --model $M --mode think_single --aux $AUX --cases $C --out $R --skip-existing ;;
    esac ;;
  *) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 1 ;;
esac
