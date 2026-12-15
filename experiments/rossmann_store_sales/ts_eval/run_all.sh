#!/usr/bin/env bash
# Runs E2-E6 one after the other (E1 must have finished). Each step logs to results/<exp>/run.log.
# Runs from results/ so that SemPipes' error folders (.sem_gen_features_error_*) and optimiser
# trajectories (.sempipes_trajectories/) land there, not in the repository root.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
PY="$(cd "$ROOT" && poetry env info -p)/bin/python"
M="experiments.rossmann_store_sales.ts_eval"

cd "$HERE/results"
mkdir -p e2 e3 e4 e5 e6
exec > >(tee -a run_all.log) 2>&1  # runner progress also goes to results/run_all.log
trap 'echo "=== $(date "+%H:%M:%S") FAILED (exit $?)"' ERR

# Resume from a later step, e.g. FROM="e4_cv_fidelity rescore" ./run_all.sh
FROM="${FROM:-}"

step() {  # step <exp> <module> [args...]
  local exp="$1"; shift
  if [[ -n "$FROM" && "$*" != "$FROM" ]]; then echo "skip $exp: $*"; return; fi
  FROM=""
  echo "=== $(date '+%H:%M:%S') $exp: $*" | tee -a "$exp/run.log"
  PYTHONPATH="$ROOT" "$PY" -m "$M.$@" >> "$exp/run.log" 2>&1
}

step e2 e2_validation
step e3 e3_leakage generate
step e3 e3_leakage analyse
step e4 e4_cv_fidelity optimise
step e4 e4_cv_fidelity rescore
step e4 e4_cv_fidelity analyse
step e5 e5_time_split_optimiser optimise
step e5 e5_time_split_optimiser analyse
step e6 e6_baselines
echo "=== $(date '+%H:%M:%S') all done"
