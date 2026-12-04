#!/bin/bash
set -u

MODE=${1:?usage: run_common_timestamp_experiment.sh smoke|full}
if [[ "$MODE" != smoke && "$MODE" != full ]]; then
  echo "mode must be smoke or full" >&2
  exit 2
fi

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CODE="$ROOT/code/extensions"
export PYTHONPATH="$ROOT/code:$ROOT/code/extensions${PYTHONPATH:+:$PYTHONPATH}"
RESULTS_ROOT="$ROOT/runs/common_timestamp/${MODE}_results"
PYTHON="${PYTHON:-python}"
read -r -a GPUS <<< "${GPU_IDS:-0 1 2 3}"
mkdir -p "$RESULTS_ROOT"
trap 'printf "%s\n" "$?" > "$RESULTS_ROOT/.exit_status"' EXIT
cd "$CODE" || exit 2

TASKS=()
if [[ "$MODE" == smoke ]]; then
  HIERARCHIES=("0:0.0")
  TRAINING_SEEDS=(0)
else
  HIERARCHIES=("0:0.0" "101:0.03" "202:0.03" "303:0.03" "404:0.03")
  TRAINING_SEEDS=(0 1 2 3 4)
fi
for family in METR-LA:dcrnn METR-LA:gwn PeMS-Bay:dcrnn PeMS-Bay:gwn; do
  dataset=${family%%:*}
  model=${family##*:}
  if [[ "$dataset" == METR-LA ]]; then
    full_support=207
  else
    full_support=325
  fi
  for hierarchy in "${HIERARCHIES[@]}"; do
    hierarchy_seed=${hierarchy%%:*}
    jitter=${hierarchy##*:}
    for training_seed in "${TRAINING_SEEDS[@]}"; do
      for support in "$full_support" 160 80 40 20; do
        TASKS+=("$dataset|$model|$hierarchy_seed|$jitter|$training_seed|$support|$full_support")
      done
    done
  done
done
printf '%s\n' "${TASKS[@]}" > "$RESULTS_ROOT/tasks.txt"
echo 0 > "$RESULTS_ROOT/.next_task"
: > "$RESULTS_ROOT/failures.txt"
exec 9>"$RESULTS_ROOT/.queue.lock"

run_cell() {
  local gpu=$1 task=$2
  local dataset model hierarchy_seed jitter training_seed support full_support
  IFS='|' read -r dataset model hierarchy_seed jitter training_seed support full_support <<< "$task"
  local family="${dataset,,}_${model}"
  family=${family//-/_}
  local out="$RESULTS_ROOT/formal_aggregation_${family}"
  local partition
  partition=$(printf 'nested_agglomerative_j%.3f_h%s' "$jitter" "$hierarchy_seed")
  local stem="${dataset}_${partition}_${model}_observed_k${support}_seed${training_seed}"
  mkdir -p "$out/logs"
  if "$PYTHON" revision_cell_complete.py "$out/$stem.result.json" "$out/$stem.audit.json" "$out/$stem.history.json" >/dev/null 2>&1 && \
     "$PYTHON" - "$out/$stem.prediction.npz" <<"PY" >/dev/null 2>&1
import sys
import numpy as np
with np.load(sys.argv[1], allow_pickle=False) as z:
    assert set(z.files) == {"prediction", "target", "persistence", "target_observed", "target_start_indices"}
    assert z["prediction"].size and z["prediction"].shape == z["target"].shape == z["persistence"].shape == z["target_observed"].shape
PY
  then
    echo "skip complete $stem"
    return 0
  fi
  case "$dataset:$model" in
    METR-LA:dcrnn) max_epochs=300; patience=20 ;;
    METR-LA:gwn) max_epochs=200; patience=20 ;;
    PeMS-Bay:dcrnn) max_epochs=200; patience=20 ;;
    PeMS-Bay:gwn) max_epochs=100; patience=15 ;;
  esac
  if [[ "$MODE" == smoke ]]; then
    max_epochs=1
    patience=1
  fi
  local supports="20 40 80 160 $full_support"
  echo "start gpu=$gpu $stem"
  if CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" run_clean_verified_speed.py \
      --dataset "$dataset" --registry "$ROOT/code/primary_dataset_registry.json" \
      --supports $supports --k "$support" --model "$model" \
      --graph observed --seed "$training_seed" --hierarchy-seed "$hierarchy_seed" \
      --edge-weight-jitter "$jitter" --hidden-dim 64 --max-epochs "$max_epochs" \
      --patience "$patience" --batch-size 256 --device cuda --save-predictions \
      --output-dir "$out" > "$out/logs/$stem.log" 2>&1; then
    echo "done gpu=$gpu $stem"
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
completed=$(find "$RESULTS_ROOT" -name '*.prediction.npz' -type f | wc -l)
echo "mode=$MODE tasks=${#TASKS[@]} prediction_files=$completed failures=$failure_count"
if (( failure_count > 0 || completed != ${#TASKS[@]} )); then
  exit 3
fi
analysis_args=()
if [[ "$MODE" == smoke ]]; then
  analysis_args+=(--smoke)
fi
"$PYTHON" common_timestamp_analysis.py \
  --results-root "$RESULTS_ROOT" \
  --output-prefix "$RESULTS_ROOT/common_timestamp" \
  "${analysis_args[@]}"
