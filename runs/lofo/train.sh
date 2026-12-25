#!/bin/bash
set -eu
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PYTHON:-python3}"
mkdir -p "${1:?usage: train.sh OUTPUT_FOLDER}"
OUT="$(cd "$1" && pwd)"
cd "$REPO/simulator"

WAX_TRAIN='[{kind: waxman, n: 30, beta: 0.30, name: lofo_wax30}, {kind: waxman, n: 60, beta: 0.12, name: lofo_wax60}, {kind: waxman, n: 100, beta: 0.07, name: lofo_wax100}]'
WAX_VAL='[{kind: waxman, n: 50, beta: 0.16, name: lofo_wax50v}]'
BA_TRAIN='[{kind: barabasi_albert, n: 30, m: 2, name: lofo_ba30}, {kind: barabasi_albert, n: 60, m: 2, name: lofo_ba60}, {kind: barabasi_albert, n: 100, m: 2, name: lofo_ba100}]'
BA_VAL='[{kind: barabasi_albert, n: 50, m: 2, name: lofo_ba50v}]'

run_arm () {
  mkdir -p "$OUT/$1"
  for i in $(seq 0 $((${SEEDS:-10} - 1))); do
    OMP_NUM_THREADS=1 "$PY" scripts/train_agent.py --config configs/agent.yaml \
      --set "data.splits.train=$2" --set "data.splits.val=$3" \
      --set "train.episodes=${EPISODES:-6000}" \
      --seeds 1 --seed-index "$i" \
      --out "$OUT/$1/s$i" > "$OUT/$1/s$i.log" 2>&1 &
  done
}

run_arm trainwax "$WAX_TRAIN" "$WAX_VAL"
run_arm trainba "$BA_TRAIN" "$BA_VAL"
wait
