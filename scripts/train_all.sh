#!/usr/bin/env bash
# Queue every missing training run of one group, sequentially, logging each job to a file.
#
#   bash scripts/train_all.sh --group main [--dry-run] [--device cuda] [--shard K/N]
#
# Groups (defined in scripts/status.py): main, phase, policies, ablations, semisynth, e5.
# --shard K/N runs only every N-th missing job starting at job K (K = 0..N-1), so N copies can share the GPU.
# Existing checkpoints are skipped. Run it under nohup/tmux to survive a closed terminal:
#   nohup bash scripts/train_all.sh --group main > artifacts/logs/main.out 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."

GROUP=""
DRY=0
DEVICE="auto"
SHARD="0/1"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --group) GROUP="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --device) DEVICE="$2"; shift 2 ;;
    --shard) SHARD="$2"; shift 2 ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
done
[[ -z "$GROUP" ]] && { echo "usage: $0 --group {main,phase,policies,ablations,semisynth,e5} [--dry-run]"; exit 2; }

PY="${PYTHON:-python}"
LOGDIR="artifacts/logs/$GROUP"
mkdir -p "$LOGDIR"

K="${SHARD%/*}"; N="${SHARD#*/}"
mapfile -t CMDS < <("$PY" scripts/status.py --group "$GROUP" --commands | awk -v k="$K" -v n="$N" '(NR - 1) % n == k')
echo "[train_all] group=$GROUP shard=$SHARD: ${#CMDS[@]} missing job(s)"
i=0
for cmd in "${CMDS[@]}"; do
  i=$((i + 1))
  full="${cmd/#python/$PY} --device $DEVICE"
  if [[ $DRY -eq 1 ]]; then
    echo "$full"
    continue
  fi
  name=$(echo "$cmd" | sed -E 's/python scripts\///; s/\.py//; s/--//g; s/ +/_/g')
  log="$LOGDIR/${name}.log"
  echo "[train_all] ($i/${#CMDS[@]}) $full  -> $log"
  if ! $full > "$log" 2>&1; then
    echo "[train_all] FAILED: $full (see $log)"
  fi
done
"$PY" scripts/status.py --group "$GROUP"
