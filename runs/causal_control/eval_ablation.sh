#!/bin/bash
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SIM="$REPO/simulator"
R="$REPO/runs/causal_control"
PY="${PYTHON:-python}"
T=$(for k in 0 1 2 3 4 5 6 7 8 9; do printf "%s/treatment/seed%d/best.pt, " "$R" $k; done | sed 's/, $//')
C=$(for k in 0 1 2 3 4; do printf "%s/control/seed%d/best.pt, " "$R" $k; done | sed 's/, $//')
N=$(for k in 0 1 2 3 4; do printf "%s/noshape/seed%d/best.pt, " "$R" $k; done | sed 's/, $//')
cd "$SIM" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$R/logs"
for pair in 0.3:0.3 0.6:0.6 1:1.0 1.5:1.5 2:2.0; do
  name=${pair%%:*}; val=${pair##*:}
  nice -n 10 $PY scripts/run_e4.py --config configs/e4_online.yaml \
    --out "$R/eval_ablation/load_$name" --quiet \
    --set "data.poisson_load=$val" \
    --set "data.splits.test=[{kind: named, name: usnet}]" \
    --set "solvers=[{name: yen_filter, k: 32}, {name: min_sum_util, k: 32, candidates: 8}, bw_pruned_dijkstra, {name: gtn, as: gtn_treatment, checkpoints: [$T]}, {name: gtn, as: gtn_control, checkpoints: [$C]}, {name: gtn, as: gtn_noshape, checkpoints: [$N]}]" \
    --set "decompose.full=gtn_treatment" > "$R/logs/eval_ablation_load_$name.log" 2>&1 &
done
wait
echo "ABL_EVAL_DONE $(date)" >> "$R/logs/done.txt"
