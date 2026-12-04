#!/bin/sh
# Full fixed-target context curves over pre-registered target sets and graph variants.
set -eu
PROJECT_ROOT=${PROJECT_ROOT:-$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)}
PYTHON=${PYTHON:-python}
: "${DATASET:?set DATASET=METR-LA or PeMS-Bay}"
: "${MODEL:?set MODEL=dcrnn or MODEL=gwn}"
GPUS=${GPUS:-"0 1 2 3"}
TARGET_SET_COUNT=${TARGET_SET_COUNT:-8}
# The final artifact gate is pre-registered for eight target sets. Never let
# an older waiter environment silently launch only the former five-set pilot.
if [ "$TARGET_SET_COUNT" -lt 8 ]; then TARGET_SET_COUNT=8; fi

case "$DATASET:$MODEL" in
  METR-LA:dcrnn) contexts="207 160 80 40 20"; max_epochs=300; patience=20; slug=metr_la ;;
  METR-LA:gwn) contexts="207 160 80 40 20"; max_epochs=200; patience=20; slug=metr_la ;;
  PeMS-Bay:dcrnn) contexts="325 160 80 40 20"; max_epochs=200; patience=20; slug=pems_bay ;;
  PeMS-Bay:gwn) contexts="325 160 80 40 20"; max_epochs=100; patience=15; slug=pems_bay ;;
  *) echo "unsupported DATASET:MODEL=$DATASET:$MODEL" >&2; exit 2 ;;
esac
manifest="${PROJECT_ROOT}/results/revision_manifests/${slug}_target_sets.json"
out="${PROJECT_ROOT}/results/revision_fixed_target_${slug}_${MODEL}"
cd ${PROJECT_ROOT}/code
primary_schema_sentinel=${PROJECT_ROOT}/results/revision_primary_schema_complete.flag
while [ ! -s "$primary_schema_sentinel" ]; do sleep 60; done
mkdir -p "$out/logs"

task_file="$out/tasks.tsv"
if [ "${REUSE_TASK_FILE:-0}" = 1 ]; then
  expected_tasks=$((TARGET_SET_COUNT * 5 * 5 * 4))
  actual_tasks=$(wc -l < "$task_file")
  if [ "$actual_tasks" -ne "$expected_tasks" ]; then
    echo "refusing to reuse incomplete task file: $actual_tasks/$expected_tasks" >&2
    exit 2
  fi
else
  : > "$task_file"
  set_index=0
  while [ "$set_index" -lt "$TARGET_SET_COUNT" ]; do
    target_set_id=$(printf 'stratified_%02d' "$set_index")
    for seed in 0 1 2 3 4; do
      # Keep every modulo shard balanced across graph variants. With five
      # contexts, graph-major ordering rotates each variant across all GPUs.
      for graph in observed graph_off identity shuffled; do
        for context in $contexts; do
          printf '%s\t%s\t%s\t%s\n' "$target_set_id" "$seed" "$context" "$graph" >> "$task_file"
        done
      done
    done
    set_index=$((set_index + 1))
  done
fi

run_cell() {
  gpu=$1; target_set_id=$2; seed=$3; context=$4; graph=$5
  stem="${DATASET}_fixed_target10_${target_set_id}_context${context}_${MODEL}_${graph}_seed${seed}"
  if [ -n "${SCHEDULER_DRY_RUN_DIR:-}" ]; then
    mkdir -p "$SCHEDULER_DRY_RUN_DIR"
    : > "$SCHEDULER_DRY_RUN_DIR/$stem"
    return 0
  fi
  if ${PYTHON} revision_fixed_cell_complete.py \
      "$out/${stem}.result.json" "$out/${stem}.audit.json" "$out/${stem}.history.json" \
      --dataset "$DATASET" --model "$MODEL" --target-set-id "$target_set_id" \
      --training-seed "$seed" --context-nodes "$context" --graph-variant "$graph"; then
    echo "skip schema-complete $stem"; return 0
  fi
  log="$out/logs/${target_set_id}_${MODEL}_${graph}_s${seed}_context${context}.log"
  CUDA_VISIBLE_DEVICES=$gpu ${PYTHON} run_fixed_verified_speed.py \
    --dataset "$DATASET" --target-count 10 --target-manifest "$manifest" --target-set-id "$target_set_id" \
    --contexts $contexts --context "$context" --model "$MODEL" --graph "$graph" --seed "$seed" \
    --hidden-dim 64 --max-epochs "$max_epochs" --patience "$patience" --batch-size 256 \
    --device cuda --output-dir "$out" > "$log" 2>&1
}

shard_worker() {
  gpu=$1; worker_index=$2; worker_count=$3; index=0
  while IFS="$(printf '\t')" read -r target_set_id seed context graph; do
    if [ $((index % worker_count)) -eq "$worker_index" ]; then
      run_cell "$gpu" "$target_set_id" "$seed" "$context" "$graph"
    fi
    index=$((index + 1))
  done < "$task_file"
}
dynamic_worker() {
  gpu=$1; index=0
  while IFS="$(printf '\t')" read -r target_set_id seed context graph; do
    claim="$claim_dir/task_$index"
    if mkdir "$claim" 2>/dev/null; then
      run_cell "$gpu" "$target_set_id" "$seed" "$context" "$graph"
    fi
    index=$((index + 1))
  done < "$task_file"
}
if [ -n "${SHARD_INDEX:-}" ]; then
  : "${SHARD_COUNT:?set SHARD_COUNT when SHARD_INDEX is set}"
  case "$GPUS" in *" "*) echo "recovery mode requires exactly one GPU" >&2; exit 2 ;; esac
  shard_worker "$GPUS" "$SHARD_INDEX" "$SHARD_COUNT"
else
  claim_dir="$out/.dynamic_claims_$$"
  mkdir "$claim_dir"
  worker_pids=""
  for gpu in $GPUS; do
    dynamic_worker "$gpu" &
    echo "worker gpu=$gpu pid=$!"
    worker_pids="$worker_pids $!"
  done
  status=0
  for pid in $worker_pids; do
    if ! wait "$pid"; then status=1; fi
  done
  for claim in "$claim_dir"/*; do [ ! -d "$claim" ] || rmdir "$claim"; done
  rmdir "$claim_dir"
  [ "$status" -eq 0 ]
fi
