#!/bin/bash
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SIM="$REPO/simulator"
R="$REPO/runs/causal_control"
PY="${PYTHON:-python}"
arm=$1; k=$2
OUT=$R/$arm/seed$k
extra=()
if [ "$arm" = treatment ]; then
  extra=(--set train.credit_blocked_arrivals=true --set train.pressure_shaping=0.13 --set train.burn_in_seconds=120)
elif [ "$arm" = noshape ]; then
  extra=(--set train.credit_blocked_arrivals=true --set train.pressure_shaping=0.0 --set train.burn_in_seconds=120)
fi
cd "$SIM" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$R/logs"
start=$(date +%s)
nice -n 10 $PY scripts/train_agent.py --config configs/agent.yaml \
  --out "$OUT" --seeds 1 --seed-index "$k" --set train.episodes=6000 "${extra[@]}" \
  > "$R/logs/${arm}_seed$k.log" 2>&1
echo "$arm seed$k exit $? $(( $(date +%s) - start ))s" >> "$R/logs/done.txt"
