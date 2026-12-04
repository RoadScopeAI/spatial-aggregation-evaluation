#!/bin/bash
set -u

PHASE=${1:?usage: run_extension_cells.sh permutation-smoke|permutation-full|adaptive-smoke|adaptive-full|graphfree-smoke|graphfree-full}
case "$PHASE" in
  permutation-smoke) EXPERIMENT=permutation; MODE=smoke ;;
  permutation-full) EXPERIMENT=permutation; MODE=full ;;
  adaptive-smoke) EXPERIMENT=adaptive; MODE=smoke ;;
  adaptive-full) EXPERIMENT=adaptive; MODE=full ;;
  graphfree-smoke) EXPERIMENT=graphfree; MODE=smoke ;;
  graphfree-full) EXPERIMENT=graphfree; MODE=full ;;
  *) echo "unknown phase: $PHASE" >&2; exit 2 ;;
esac

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CODE="$ROOT/code/extensions"
export PYTHONPATH="$ROOT/code:$ROOT/code/extensions${PYTHONPATH:+:$PYTHONPATH}"
RESULTS_ROOT="$ROOT/runs/extensions/${PHASE}_results"
PYTHON="${PYTHON:-python}"
read -r -a GPUS <<< "${GPU_IDS:-0 1 2 3}"
mkdir -p "$RESULTS_ROOT"
trap 'printf "%s\n" "$?" > "$RESULTS_ROOT/.exit_status"' EXIT
cd "$CODE" || exit 2

TASKS=()
if [[ "$EXPERIMENT" == permutation ]]; then
  if [[ "$MODE" == smoke ]]; then
    SHUFFLES=(1); TARGET_SETS=(00); TRAINING_SEEDS=(0)
  else
    SHUFFLES=(1 2 3 4); TARGET_SETS=(00 01 02 03 04 05 06 07); TRAINING_SEEDS=(0 1 2 3 4)
  fi
  for shuffle in "${SHUFFLES[@]}"; do
    for target_set in "${TARGET_SETS[@]}"; do
      for training_seed in "${TRAINING_SEEDS[@]}"; do
        for context in 325 160 80 40 20; do
          TASKS+=("PeMS-Bay|gwn|stratified_${target_set}|${training_seed}|${context}|shuffled|${shuffle}")
        done
      done
    done
  done
elif [[ "$EXPERIMENT" == adaptive ]]; then
  if [[ "$MODE" == smoke ]]; then
    TARGET_SETS=(00); TRAINING_SEEDS=(0)
  else
    TARGET_SETS=(00 01 02 03 04 05 06 07); TRAINING_SEEDS=(0 1 2 3 4)
  fi
  for dataset in METR-LA PeMS-Bay; do
    if [[ "$dataset" == METR-LA ]]; then full_support=207; else full_support=325; fi
    for graph in observed graph_off; do
      for target_set in "${TARGET_SETS[@]}"; do
        for training_seed in "${TRAINING_SEEDS[@]}"; do
          for context in "$full_support" 160 80 40 20; do
            TASKS+=("${dataset}|adaptive_gwn|stratified_${target_set}|${training_seed}|${context}|${graph}|0")
          done
        done
      done
    done
  done
else
  if [[ "$MODE" == smoke ]]; then
    TARGET_SETS=(00); TRAINING_SEEDS=(0)
  else
    TARGET_SETS=(00 01 02 03 04 05 06 07); TRAINING_SEEDS=(0 1 2 3 4)
  fi
  for dataset in METR-LA PeMS-Bay; do
    if [[ "$dataset" == METR-LA ]]; then full_support=207; else full_support=325; fi
    for target_set in "${TARGET_SETS[@]}"; do
      for training_seed in "${TRAINING_SEEDS[@]}"; do
        for context in "$full_support" 160 80 40 20; do
          TASKS+=("${dataset}|graph_free_attention|stratified_${target_set}|${training_seed}|${context}|graph_free|0")
        done
      done
    done
  done
fi
if [[ "${PRINT_TASKS_ONLY:-0}" == 1 ]]; then
  printf '%s\n' "${TASKS[@]}"
  exit 0
fi
printf '%s\n' "${TASKS[@]}" > "$RESULTS_ROOT/tasks.txt"
echo 0 > "$RESULTS_ROOT/.next_task"
: > "$RESULTS_ROOT/failures.txt"

run_cell() {
  local gpu=$1 task=$2
  local dataset model target_set training_seed context graph shuffle
  IFS='|' read -r dataset model target_set training_seed context graph shuffle <<< "$task"
  local slug="${dataset,,}"
  slug=${slug//-/_}
  if [[ "$EXPERIMENT" == permutation ]]; then
    out="$RESULTS_ROOT/seed_${shuffle}"
  else
    out="$RESULTS_ROOT/${slug}"
  fi
  local stem="${dataset}_fixed_target10_${target_set}_context${context}_${model}_${graph}_seed${training_seed}"
  mkdir -p "$out/logs"
  if "$PYTHON" validate_extension_cell.py "$out/$stem.result.json" "$out/$stem.audit.json" "$out/$stem.history.json" \
      --dataset "$dataset" --model "$model" --target-set-id "$target_set" --training-seed "$training_seed" \
      --context-nodes "$context" --graph-variant "$graph" --shuffle-seed "$shuffle" >/dev/null 2>&1; then
    echo "skip complete $stem"
    return 0
  fi
  if [[ "$dataset" == METR-LA ]]; then
    max_epochs=200; patience=20; full_support=207
  else
    max_epochs=100; patience=15; full_support=325
  fi
  if [[ "$MODE" == smoke ]]; then
    max_epochs=1; patience=1
  fi
  local manifest="$ROOT/results/revision_manifests/${slug}_target_sets.json"
  echo "start gpu=$gpu $stem shuffle=$shuffle"
  if CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" run_fixed_verified_speed.py \
      --dataset "$dataset" --registry "$ROOT/code/primary_dataset_registry.json" \
      --target-count 10 --target-manifest "$manifest" --target-set-id "$target_set" \
      --contexts 20 40 80 160 "$full_support" --context "$context" --model "$model" --graph "$graph" \
      --seed "$training_seed" --shuffle-seed "$shuffle" --hidden-dim 64 --max-epochs "$max_epochs" \
      --patience "$patience" --batch-size 256 --device cuda --output-dir "$out" \
      > "$out/logs/$stem.log" 2>&1; then
    if "$PYTHON" validate_extension_cell.py "$out/$stem.result.json" "$out/$stem.audit.json" "$out/$stem.history.json" \
        --dataset "$dataset" --model "$model" --target-set-id "$target_set" --training-seed "$training_seed" \
        --context-nodes "$context" --graph-variant "$graph" --shuffle-seed "$shuffle" >/dev/null 2>&1; then
      echo "done gpu=$gpu $stem"
    else
      echo "$task" >> "$RESULTS_ROOT/failures.txt"
      echo "FAILED validation $stem"
    fi
  else
    echo "$task" >> "$RESULTS_ROOT/failures.txt"
    echo "FAILED gpu=$gpu $stem"
  fi
}

worker() {
  local gpu=$1
  exec 8>"$RESULTS_ROOT/.queue.lock"
  while true; do
    flock -x 8
    local index
    index=$(cat "$RESULTS_ROOT/.next_task")
    if (( index >= ${#TASKS[@]} )); then
      flock -u 8
      break
    fi
    local task=${TASKS[$index]}
    echo $((index + 1)) > "$RESULTS_ROOT/.next_task"
    flock -u 8
    run_cell "$gpu" "$task"
  done
}

pids=()
for gpu in "${GPUS[@]}"; do
  worker "$gpu" > "$RESULTS_ROOT/worker_gpu${gpu}.log" 2>&1 &
  pids+=("$!")
  echo "worker gpu=$gpu pid=$!"
done
for pid in "${pids[@]}"; do
  wait "$pid"
done

failure_count=$(wc -l < "$RESULTS_ROOT/failures.txt")
completed=$(find "$RESULTS_ROOT" -name '*.result.json' -type f | wc -l)
echo "phase=$PHASE tasks=${#TASKS[@]} result_files=$completed failures=$failure_count"
if (( failure_count > 0 || completed != ${#TASKS[@]} )); then
  exit 3
fi
if [[ "$MODE" == full ]]; then
  if [[ "$EXPERIMENT" == permutation ]]; then
    "$PYTHON" analyze_rebuttal_extensions.py permutation \
      --original-results "$ROOT/results/revision_fixed_target_pems_bay_gwn" \
      --extension-root "$RESULTS_ROOT" --output "$RESULTS_ROOT/permutation_summary.json"
  elif [[ "$EXPERIMENT" == adaptive ]]; then
    "$PYTHON" analyze_rebuttal_extensions.py adaptive \
      --results-root "$RESULTS_ROOT" --output "$RESULTS_ROOT/adaptive_summary.json"
  else
    "$PYTHON" analyze_graphfree_baseline.py \
      --original-root "$ROOT/results" \
      --adaptive-root "$ROOT/runs/extensions/adaptive-full_results" \
      --graphfree-root "$RESULTS_ROOT" --output "$RESULTS_ROOT/graphfree_summary.json"
  fi
fi
