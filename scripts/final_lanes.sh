#!/usr/bin/env bash
# Final (test-split) runs of E1-E6 in two lanes that respect the notebooks' dependencies:
#   lane 1: E1 -> E2 -> E3        (E2 reads E1_final, E3 reads E2_final)
#   lane 2: E6 -> E4 -> E5        (E5 reads E1_final, E2_final and E6_final; waits for lane 1's E2)
#   bash scripts/final_lanes.sh 1 ; bash scripts/final_lanes.sh 2
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
export AWM_GPU_FRACTION=0.32 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 AWM_PAS_JOBS=6
run() {
  echo "[lanes] $(date -u +%T) start $1"
  if papermill "notebooks/$2" "artifacts/runs/$1_final.ipynb" -p FINAL True > "artifacts/logs/$1_final.out" 2>&1; then
    echo "[lanes] $(date -u +%T) done $1"
  else
    echo "[lanes] $(date -u +%T) FAILED $1"
  fi
}
if [[ "$1" == 1 ]]; then
  run E1 E1_predictive_benchmark.ipynb
  run E2 E2_intervention_probes.ipynb
  touch artifacts/logs/.E2_final_done
  run E3 E3_incision_confounding.ipynb
else
  run E6 E6_semisynthetic_oracle.ipynb
  run E4 E4_policy_cross_eval.ipynb
  while [[ ! -f artifacts/logs/.E2_final_done ]]; do sleep 60; done
  run E5 E5_ablations.ipynb
fi
