#!/usr/bin/env bash
# Third recovery pass (17 Nov): E5_final with a bigger GPU share, and E6 phase 2, side by side.
#   bash scripts/final_rest4.sh {e5|p2}
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
ulimit -n 65536 2>/dev/null || ulimit -n 4096
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 AWM_PAS_JOBS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=artifacts/logs
log() { echo "[rest4 $1] $(date -u +%T) $2"; }
case "$1" in
  e5)
    log e5 "start E5"
    if AWM_GPU_FRACTION=0.6 papermill notebooks/E5_ablations.ipynb artifacts/runs/E5_final.ipynb -p FINAL True > $L/E5_final.out 2>&1
    then log e5 "done E5"; else log e5 "FAILED E5"; fi ;;
  p2)
    log p2 "start e6_phase2"
    if AWM_GPU_FRACTION=0.2 python scripts/e6_phase2.py --final --n-jobs 10 --device cuda > $L/e6_phase2.out 2>&1
    then log p2 "done e6_phase2"; else log p2 "FAILED e6_phase2"; fi ;;
esac
