#!/usr/bin/env bash
# Recovery scheduler for the final runs (15 Nov): reruns what ran out of GPU memory and chains the rest.
# Every GPU job waits for enough free GPU memory, under one lock so two jobs never start together.
#   bash scripts/final_rest.sh e1   # E1_final rerun (bigger GPU share)
#   bash scripts/final_rest.sh tp   # the 6 transformer phase-2 policies, one after another
#   bash scripts/final_rest.sh l2   # after E6_final: E4_final, then E5_final once E1_final and E2_final are done
#   bash scripts/final_rest.sh p2   # once all 36 phase-2 policies exist: e6_phase2.py --final, e5_decompose.py --final
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 AWM_PAS_JOBS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=artifacts/logs
log() { echo "[rest $1] $(date -u +%T) $2"; }

free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }

# gated NEED_MB CMD...: wait (holding the lock) for NEED_MB free, start CMD, hold the lock 4 min while it allocates.
gated() {
  local need=$1; shift
  exec 9>/tmp/awm_gpu.lock
  flock 9
  while (( $(free_mb) < need )); do sleep 60; done
  "$@" 9>&- &
  local pid=$!
  sleep 240
  flock -u 9; exec 9>&-
  wait $pid
}

nb() {  # nb E NOTEBOOK FRACTION
  AWM_GPU_FRACTION=$3 papermill "notebooks/$2" "artifacts/runs/$1_final.ipynb" -p FINAL True > "$L/$1_final.out" 2>&1
}

case "$1" in
  e1)
    for try in 1 2 3; do
      log e1 "start E1 (try $try)"
      if gated 9000 nb E1 E1_predictive_benchmark.ipynb 0.45; then log e1 "done E1"; touch $L/.E1_final_done; break; fi
      log e1 "FAILED E1"; sleep 300
    done ;;
  tp)
    for dv in semisynth_a2 semisynth_b; do for s in 0 1 2; do
      cmd="python scripts/train_policy.py --world-model transformer --seed $s --wm-seed 1 --data-version $dv --device cuda"
      f="$L/phase2/train_policy_world-model_transformer_seed_${s}_wm-seed_1_data-version_${dv}.log"
      for try in 1 2 3; do
        log tp "start transformer s$s $dv (try $try)"
        if OMP_NUM_THREADS=1 gated 7500 $cmd > "$f" 2>&1; then log tp "done"; break; fi
        log tp "FAILED"; sleep 300
      done
    done; done ;;
  l2)
    while pgrep -f "papermill notebooks/E6_semi" > /dev/null; do sleep 60; done
    log l2 "E6_final finished: $(grep -c -i traceback $L/E6_final.out) tracebacks"
    log l2 "start E4"; gated 7500 nb E4 E4_policy_cross_eval.ipynb 0.32 && log l2 "done E4" || log l2 "FAILED E4"
    while [[ ! -f $L/.E1_final_done || ! -f $L/.E2_final_done ]]; do sleep 60; done
    log l2 "start E5"; gated 7500 nb E5 E5_ablations.ipynb 0.32 && log l2 "done E5" || log l2 "FAILED E5" ;;
  p2)
    until python scripts/status.py --group phase2 | head -1 | grep -q "36/36"; do sleep 300; done
    log p2 "start e6_phase2"
    AWM_GPU_FRACTION=0.2 AWM_PAS_JOBS=10 gated 5000 python scripts/e6_phase2.py --final --n-jobs 10 --device cuda > $L/e6_phase2.out 2>&1 \
      && log p2 "done e6_phase2" || log p2 "FAILED e6_phase2"
    AWM_GPU_FRACTION=0.1 gated 3000 python scripts/e5_decompose.py --final --device cuda > $L/e5_decompose_final.out 2>&1 \
      && log p2 "done e5_decompose final" || log p2 "FAILED e5_decompose final" ;;
esac
