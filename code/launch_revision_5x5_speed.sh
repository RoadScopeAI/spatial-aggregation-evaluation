#!/bin/sh
# Resume-safe expansion to five hierarchy constructions and five training seeds.
set -eu
PROJECT_ROOT=${PROJECT_ROOT:-$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)}
PYTHON=${PYTHON:-python}

: "${DATASET:?set DATASET=METR-LA or PeMS-Bay}"
: "${MODEL:?set MODEL=dcrnn or MODEL=gwn}"
GPUS=${GPUS:-"0 1 2 3"}

case "$DATASET:$MODEL" in
  METR-LA:dcrnn)
    supports="207 160 80 40 20"; max_epochs=300; patience=20
    out=${PROJECT_ROOT}/results/formal_aggregation_metr_la_dcrnn ;;
  METR-LA:gwn)
    supports="207 160 80 40 20"; max_epochs=200; patience=20
    out=${PROJECT_ROOT}/results/formal_aggregation_metr_la_gwn ;;
  PeMS-Bay:dcrnn)
    supports="325 160 80 40 20"; max_epochs=200; patience=20
    out=${PROJECT_ROOT}/results/formal_aggregation_pems_bay_dcrnn ;;
  PeMS-Bay:gwn)
    supports="325 160 80 40 20"; max_epochs=100; patience=15
    out=${PROJECT_ROOT}/results/formal_aggregation_pems_bay_gwn ;;
  *) echo "unsupported DATASET:MODEL=$DATASET:$MODEL" >&2; exit 2 ;;
esac

cd ${PROJECT_ROOT}/code
mkdir -p "$out/logs"
task_file="$out/revision_5x5_tasks.tsv"
: > "$task_file"
for hierarchy_seed in 0 101 202 303 404; do
  jitter=0.03
  [ "$hierarchy_seed" = 0 ] && jitter=0.0
  for training_seed in 0 1 2 3 4; do
    for support in $supports; do
      printf '%s\t%s\t%s\t%s\n' "$hierarchy_seed" "$jitter" "$training_seed" "$support" >> "$task_file"
    done
  done
done

run_cell() {
  gpu=$1; hierarchy_seed=$2; jitter=$3; training_seed=$4; support=$5
  partition="nested_agglomerative_j$(printf '%.3f' "$jitter")_h${hierarchy_seed}"
  stem="${DATASET}_${partition}_${MODEL}_observed_k${support}_seed${training_seed}"
  if ${PYTHON} revision_cell_complete.py \
      "$out/${stem}.result.json" "$out/${stem}.audit.json" "$out/${stem}.history.json"; then
    echo "skip schema-complete $stem"
    return 0
  fi
  log="$out/logs/revision_${MODEL}_h${hierarchy_seed}_s${training_seed}_k${support}.log"
  echo "start gpu=$gpu $stem"
  CUDA_VISIBLE_DEVICES=$gpu ${PYTHON} run_clean_verified_speed.py \
    --dataset "$DATASET" --supports $supports --k "$support" --model "$MODEL" \
    --graph observed --seed "$training_seed" --hierarchy-seed "$hierarchy_seed" \
    --edge-weight-jitter "$jitter" --hidden-dim 64 --max-epochs "$max_epochs" \
    --patience "$patience" --batch-size 256 --device cuda --output-dir "$out" \
    > "$log" 2>&1
}

worker() {
  gpu=$1; worker_index=$2; worker_count=$3; index=0
  while IFS="$(printf '\t')" read -r hierarchy_seed jitter training_seed support; do
    if [ $((index % worker_count)) -eq "$worker_index" ]; then
      run_cell "$gpu" "$hierarchy_seed" "$jitter" "$training_seed" "$support"
    fi
    index=$((index + 1))
  done < "$task_file"
}

worker_count=$(printf '%s\n' $GPUS | wc -l)
worker_index=0
for gpu in $GPUS; do
  worker "$gpu" "$worker_index" "$worker_count" &
  echo "worker gpu=$gpu pid=$!"
  worker_index=$((worker_index + 1))
done
wait

${PYTHON} experiment_manifest.py \
  --manifest-output ${PROJECT_ROOT}/results/revision_5x5_primary_manifest.json \
  --results-dir \
    ${PROJECT_ROOT}/results/formal_aggregation_metr_la_dcrnn \
    ${PROJECT_ROOT}/results/formal_aggregation_metr_la_gwn \
    ${PROJECT_ROOT}/results/formal_aggregation_pems_bay_dcrnn \
    ${PROJECT_ROOT}/results/formal_aggregation_pems_bay_gwn \
  --verification-output ${PROJECT_ROOT}/results/revision_5x5_primary_verification.json \
  --allow-missing
