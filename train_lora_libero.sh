#!/bin/bash
# OpenVLA LoRA fine-tuning on LIBERO-Spatial (no_noops RLDS dataset)
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPENVLA="$SCRIPT_DIR/openvla"
DATA_ROOT="$SCRIPT_DIR/datasets"
OUTPUT="$SCRIPT_DIR/runs/lora_libero_spatial"
ADAPTER_TMP="$SCRIPT_DIR/runs/adapter_tmp"

echo "=== OpenVLA LoRA Fine-Tuning: LIBERO-Spatial ==="
echo "Model: openvla/openvla-7b (local: $SCRIPT_DIR/models/openvla-7b)"
echo "Data:  $DATA_ROOT/modified_libero_rlds"
echo "Out:   $OUTPUT"
echo ""

mkdir -p "$OUTPUT" "$ADAPTER_TMP"

cd "$OPENVLA"

WANDB_DISABLED=true micromamba run -n vla-env torchrun \
  --standalone \
  --nnodes 1 \
  --nproc-per-node 1 \
  vla-scripts/finetune.py \
  --vla_path "$SCRIPT_DIR/models/openvla-7b" \
  --data_root_dir "$DATA_ROOT/modified_libero_rlds" \
  --dataset_name libero_spatial_no_noops \
  --run_root_dir "$OUTPUT" \
  --adapter_tmp_dir "$ADAPTER_TMP" \
  --lora_rank 32 \
  --batch_size 4 \
  --grad_accumulation_steps 4 \
  --learning_rate 5e-4 \
  --image_aug True \
  --max_steps 1000 \
  --save_steps 500
