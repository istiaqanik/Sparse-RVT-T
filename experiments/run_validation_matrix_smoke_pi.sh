#!/usr/bin/env bash
set -euo pipefail

# Usage:
# bash experiments/run_validation_matrix_smoke_pi.sh DATASET_PATH CHECKPOINT_PATH

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 DATASET_PATH CHECKPOINT_PATH"
  exit 2
fi

if [[ ! -d "$1/val" ]]; then
  echo "Gen1 validation directory not found: $1/val"
  exit 2
fi

if [[ ! -f "$2" ]]; then
  echo "Checkpoint not found: $2"
  exit 2
fi

dataset_path="$(realpath "$1")"
checkpoint_path="$(realpath "$2")"

cd "$(dirname "$0")/.."
mkdir -p experiments/logs/validation_matrix_smoke

variants=(
  dense
  global100
  global50
  per_partition50
  global50_mlp
  per_partition50_mlp
)

for variant in "${variants[@]}"; do
  echo
  echo "============================================================"
  echo "PI SMOKE TEST: ${variant}"
  echo "============================================================"

  PYTHONPATH=. python -u experiments/validation_cognimachina_gpu.py \
    +run_variant="${variant}" \
    +validation_accelerator=cpu \
    +model/maxvit_yolox=default \
    dataset=gen1 \
    dataset.path="${dataset_path}" \
    checkpoint="${checkpoint_path}" \
    model.backbone.embed_dim=32 \
    model.backbone.partition_split_32=1 \
    model.fpn.depth=0.33 \
    dataset.sequence_length=21 \
    +batch_size.train=8 \
    +hardware.num_workers.train=6 \
    +validation.limit_val_batches=1 \
    2>&1 | tee \
      "experiments/logs/validation_matrix_smoke/${variant}.log"
done

echo
echo "All six Pi smoke tests completed successfully."
