# Sourced by the launchers: directories (the same defaults as code/common.py) and two helpers.
ROOT="${EBA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export EBA_ROOT="$ROOT" EBA_OUT="${EBA_OUT:-$ROOT/outputs}" EBA_DATA="${EBA_DATA:-$ROOT/data}" EBA_RESULTS="${EBA_RESULTS:-$ROOT/results}"
OUT="$EBA_OUT"; PY="${EBA_PYTHON:-python}"; DRY="${EBA_DRY:-0}"
run() { bash "$ROOT/scripts/run_env.sh" "$@"; }             # one script of code/
dry() { [ "$DRY" = 1 ]; }                                    # true in a dry run: inline file steps are skipped
J() { local IFS=,; echo "$*"; }                              # join with commas
EN_INS="Judge only from the symptoms, their time course and their impact that the person describes. Ignore any diagnosis or label the person or anyone else names, and ignore how emotionally the person speaks."
ZH_INS="只根据患者描述的症状、病程和影响来判断。忽略患者或他人提到的任何诊断或病名，也不要受说话情绪化程度的影响。"
cd "$ROOT"
