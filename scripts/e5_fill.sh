#!/usr/bin/env bash
# Dynamic tail scheduler for E5 (replaces shard 0 wrapper): start each pending job when fewer than 3
# training processes are running (checked twice, 120 s apart, so a shard wrapper between jobs is not raced).
cd "$(dirname "$0")/.."
source .venv/bin/activate
JOBS=("hybrid_residual_sees_dose 0 semisynth_b" "hybrid_no_pk 0 semisynth_b")
for j in "${JOBS[@]}"; do
  read -r m s dv <<< "$j"
  while true; do
    n1=$(pgrep -fc "scripts/train_world_model.py"); sleep 120; n2=$(pgrep -fc "scripts/train_world_model.py")
    [[ $n1 -lt 3 && $n2 -lt 3 ]] && break
  done
  log="artifacts/logs/e5/train_world_model_model_${m}_seed_${s}_data-version_${dv}.log"
  echo "[e5_fill] $(date -u) start $m seed $s $dv -> $log"
  python scripts/train_world_model.py --model "$m" --seed "$s" --data-version "$dv" --device cuda > "$log" 2>&1 &
  sleep 300
done
wait
echo "[e5_fill] $(date -u) done"; python scripts/status.py --group e5
