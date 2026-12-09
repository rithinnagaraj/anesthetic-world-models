#!/usr/bin/env bash
# Second recovery pass (16 Nov). Fixed per-process GPU caps that sum below the L4's 22 GB, so no job can
# starve another: E1 0.50 + transformer policy 0.45 = 21 GB; later E5 0.32 + phase-2 0.20 + decomposition 0.10.
#   bash scripts/final_rest2.sh {e1|tp|e5|p2}
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 AWM_PAS_JOBS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=artifacts/logs
log() { echo "[rest2 $1] $(date -u +%T) $2"; }
nb() { AWM_GPU_FRACTION=$3 papermill "notebooks/$2" "artifacts/runs/$1_final.ipynb" -p FINAL True > "$L/$1_final.out" 2>&1; }

case "$1" in
  e1)
    log e1 "start E1"
    if nb E1 E1_predictive_benchmark.ipynb 0.90; then log e1 "done E1"; touch $L/.E1_final_done; else log e1 "FAILED E1"; fi ;;
  tp)
    while [[ ! -f $L/.E1_final_done ]]; do sleep 60; done  # E1 needs ~11 GB, a transformer policy >10 GB: not together
    export AWM_GPU_FRACTION=0.95 OMP_NUM_THREADS=4  # a transformer policy needs >13 GB: runs alone
    for try in 1 2; do
      mapfile -t CMDS < <(python scripts/status.py --group phase2 --commands)
      for cmd in "${CMDS[@]}"; do
        f="$L/phase2/$(echo "$cmd" | sed 's/^python scripts\///; s/\.py//; s/ --/_/g; s/ /_/g').log"
        log tp "start: $cmd"
        if $cmd --device cuda > "$f" 2>&1; then log tp "done"; else log tp "FAILED"; fi
      done
    done ;;
  e5)
    while [[ ! -f $L/.E1_final_done || ! -f $L/.E2_final_done ]] || ! python scripts/status.py --group phase2 | head -1 | grep -q "36/36"; do sleep 120; done
    log e5 "start E5"; nb E5 E5_ablations.ipynb 0.32 && log e5 "done E5" || log e5 "FAILED E5" ;;
  p2)
    until python scripts/status.py --group phase2 | head -1 | grep -q "36/36"; do sleep 300; done
    log p2 "start e6_phase2"
    AWM_GPU_FRACTION=0.2 AWM_PAS_JOBS=10 python scripts/e6_phase2.py --final --n-jobs 10 --device cuda > $L/e6_phase2.out 2>&1 \
      && log p2 "done e6_phase2" || log p2 "FAILED e6_phase2"
    AWM_GPU_FRACTION=0.1 python scripts/e5_decompose.py --final --device cuda > $L/e5_decompose_final.out 2>&1 \
      && log p2 "done e5_decompose final" || log p2 "FAILED e5_decompose final" ;;
esac
