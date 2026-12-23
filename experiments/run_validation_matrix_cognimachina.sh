#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 5 ]]; then
  echo "Usage:"
  echo "  $0 DATASET_PATH CHECKPOINT_PATH [all|VARIANT] [GPU_INDEX] [BATCH_LIMIT]"
  echo
  echo "Variants:"
  echo "  dense"
  echo "  global100"
  echo "  global50"
  echo "  per_partition50"
  echo "  global50_mlp"
  echo "  per_partition50_mlp"
  exit 2
fi

dataset_path="$1"
checkpoint_path="$2"
requested_variant="${3:-all}"
gpu_index="${4:-0}"
batch_limit="${5:-1.0}"

if [[ ! -d "$dataset_path" ]]; then
  echo "Dataset directory not found: $dataset_path"
  exit 2
fi

if [[ ! -f "$checkpoint_path" ]]; then
  echo "Checkpoint not found: $checkpoint_path"
  exit 2
fi

cd "$(dirname "$0")/.."
mkdir -p experiments/logs/cognimachina_full_validation

all_variants=(
  dense
  global100
  global50
  per_partition50
  global50_mlp
  per_partition50_mlp
)

if [[ "$requested_variant" == "all" ]]; then
  variants=("${all_variants[@]}")
else
  valid=false
  for candidate in "${all_variants[@]}"; do
    if [[ "$requested_variant" == "$candidate" ]]; then
      valid=true
      break
    fi
  done

  if [[ "$valid" != true ]]; then
    echo "Unknown variant: $requested_variant"
    exit 2
  fi

  variants=("$requested_variant")
fi

for variant in "${variants[@]}"; do
  log_path="experiments/logs/cognimachina_full_validation/${variant}.log"

  if [[ -f "$log_path" ]] &&
     grep -q "COGNIMACHINA RUN COMPLETED: ${variant}" "$log_path"; then
    echo "Skipping completed variant: ${variant}"
    continue
  fi

  echo
  echo "============================================================"
  echo "COGNIMACHINA FULL VALIDATION: ${variant}"
  echo "============================================================"

  PYTHONPATH=. python -u experiments/validation_cognimachina_gpu.py \
    +run_variant="${variant}" \
    +model/maxvit_yolox=default \
    dataset=gen1 \
    dataset.path="${dataset_path}" \
    checkpoint="${checkpoint_path}" \
    hardware.gpus="${gpu_index}" \
    model.backbone.embed_dim=32 \
    model.backbone.partition_split_32=1 \
    model.fpn.depth=0.33 \
    dataset.sequence_length=21 \
    +batch_size.train=8 \
    +hardware.num_workers.train=6 \
    +validation.limit_val_batches="${batch_limit}" \
    2>&1 | tee "$log_path"

  echo "COGNIMACHINA RUN COMPLETED: ${variant}" | tee -a "$log_path"
done

echo
echo "Requested Cognimachina validation runs completed successfully."
