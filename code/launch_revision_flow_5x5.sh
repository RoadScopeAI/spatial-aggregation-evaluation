#!/bin/sh
# Matched sum/mean detector-flow operator cube: 5 hierarchies x 5 seeds x 5 supports.
set -eu
PROJECT_ROOT=${PROJECT_ROOT:-$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)}
PYTHON=${PYTHON:-python}
GPUS=${GPUS:-"0 1 2 3"}
cd ${PROJECT_ROOT}/code
task_file=${PROJECT_ROOT}/results/revision_flow_5x5_tasks.tsv
: > "$task_file"
for hierarchy_seed in 0 101 202 303 404; do
  for seed in 0 1 2 3 4; do
    for support in 307 160 80 40 20; do
      for aggregation in sum mean; do
        printf '%s\t%s\t%s\t%s\n' "$aggregation" "$hierarchy_seed" "$seed" "$support" >> "$task_file"
      done
    done
  done
done

run_cell() {
  gpu=$1; aggregation=$2; hierarchy_seed=$3; seed=$4; support=$5
  out="${PROJECT_ROOT}/results/verified_pems04_flow_${aggregation}"
  mkdir -p "$out/logs"
  jitter=0.030
  [ "$hierarchy_seed" = 0 ] && jitter=0.000
  partition="nested_agglomerative_j$(printf '%.3f' "$jitter")_h${hierarchy_seed}"
  stem="PeMS04-Flow_${partition}_dcrnn_observed_k${support}_seed${seed}"
  if [ -n "${SCHEDULER_DRY_RUN_DIR:-}" ]; then
    mkdir -p "$SCHEDULER_DRY_RUN_DIR"
    : > "$SCHEDULER_DRY_RUN_DIR/${aggregation}_${stem}"
    return 0
  fi
  if ${PYTHON} revision_flow_cell_complete.py \
      "$out/${stem}.result.json" "$out/${stem}.audit.json" "$out/${stem}.history.json" \
      --aggregation "$aggregation" --hierarchy-seed "$hierarchy_seed" \
      --training-seed "$seed" --support-count "$support"; then
    echo "skip schema-complete $aggregation $stem"; return 0
  fi
  CUDA_VISIBLE_DEVICES=$gpu ${PYTHON} run_verified_flow.py \
    --dataset PeMS04-Flow --supports 20 40 80 160 307 --k "$support" \
    --hierarchy-seed "$hierarchy_seed" --edge-weight-jitter "$jitter" \
    --model dcrnn --graph observed --seed "$seed" --flow-aggregation "$aggregation" \
    --hidden-dim 64 --max-epochs 100 --patience 15 --batch-size 256 --device cuda \
    --output-dir "$out" > "$out/logs/revision_${aggregation}_h${hierarchy_seed}_s${seed}_k${support}.log" 2>&1
}
worker() {
  gpu=$1; index=0
  while IFS="$(printf '\t')" read -r aggregation hierarchy_seed seed support; do
    claim="$claim_dir/task_$index"
    if mkdir "$claim" 2>/dev/null; then
      run_cell "$gpu" "$aggregation" "$hierarchy_seed" "$seed" "$support"
    fi
    index=$((index + 1))
  done < "$task_file"
}
claim_dir="${PROJECT_ROOT}/results/.revision_flow_claims_$$"
mkdir "$claim_dir"
worker_pids=""
for gpu in $GPUS; do
  worker "$gpu" &
  worker_pids="$worker_pids $!"
done
status=0
for pid in $worker_pids; do
  if ! wait "$pid"; then status=1; fi
done
for claim in "$claim_dir"/*; do [ ! -d "$claim" ] || rmdir "$claim"; done
rmdir "$claim_dir"
[ "$status" -eq 0 ]
