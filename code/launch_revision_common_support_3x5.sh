#!/bin/sh
set -eu
PROJECT_ROOT=${PROJECT_ROOT:-$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)}
PYTHON=${PYTHON:-python}
GPUS=${GPUS:-"0 1 2 3"}
cd ${PROJECT_ROOT}/code
task_file=${PROJECT_ROOT}/results/revision_common_support_tasks.tsv
: > "$task_file"
for dataset in METR-LA PeMS-Bay; do
  for hierarchy_seed in 0 101 202; do
    jitter=0.03; [ "$hierarchy_seed" = 0 ] && jitter=0.0
    for seed in 0 1 2 3 4; do
      printf '%s\t%s\t%s\t%s\n' "$dataset" "$hierarchy_seed" "$jitter" "$seed" >> "$task_file"
    done
  done
done
run_cell() {
  gpu=$1; dataset=$2; hierarchy_seed=$3; jitter=$4; seed=$5
  case "$dataset" in
    METR-LA) supports="20 40 80 160 207"; coarse="20 40 80 160"; fine=207; epochs=300; patience=20; slug=metr_la ;;
    PeMS-Bay) supports="20 40 80 160 325"; coarse="20 40 80 160"; fine=325; epochs=200; patience=20; slug=pems_bay ;;
    *) exit 2 ;;
  esac
  out="${PROJECT_ROOT}/results/common_support_${slug}_dcrnn"
  mkdir -p "$out/logs"
  partition="nested_agglomerative_j$(printf '%.3f' "$jitter")_h${hierarchy_seed}"
  if [ -n "${SCHEDULER_DRY_RUN_DIR:-}" ]; then
    mkdir -p "$SCHEDULER_DRY_RUN_DIR"
    : > "$SCHEDULER_DRY_RUN_DIR/${dataset}_${partition}_seed${seed}"
    return 0
  fi
  if ${PYTHON} revision_common_group_complete.py \
      --results-root ${PROJECT_ROOT}/results \
      --dataset "$dataset" --hierarchy-seed "$hierarchy_seed" --training-seed "$seed"; then
    echo "skip schema-complete $dataset $partition seed=$seed"; return 0
  fi
  CUDA_VISIBLE_DEVICES=$gpu ${PYTHON} run_common_support_verified_speed.py \
    --dataset "$dataset" --supports $supports --coarse-supports $coarse \
    --hierarchy-seed "$hierarchy_seed" --edge-weight-jitter "$jitter" \
    --model dcrnn --seed "$seed" --hidden-dim 64 --max-epochs "$epochs" \
    --patience "$patience" --batch-size 256 --device cuda --output-dir "$out" \
    > "$out/logs/revision_h${hierarchy_seed}_s${seed}.log" 2>&1
}
worker() {
  gpu=$1; index=0
  while IFS="$(printf '\t')" read -r dataset hierarchy_seed jitter seed; do
    claim="$claim_dir/task_$index"
    if mkdir "$claim" 2>/dev/null; then
      run_cell "$gpu" "$dataset" "$hierarchy_seed" "$jitter" "$seed"
    fi
    index=$((index + 1))
  done < "$task_file"
}
claim_dir="${PROJECT_ROOT}/results/.revision_common_claims_$$"
mkdir "$claim_dir"
worker_pids=""
for gpu in $GPUS; do worker "$gpu" & worker_pids="$worker_pids $!"; done
status=0
for pid in $worker_pids; do
  if ! wait "$pid"; then status=1; fi
done
for claim in "$claim_dir"/*; do [ ! -d "$claim" ] || rmdir "$claim"; done
rmdir "$claim_dir"
[ "$status" -eq 0 ]
