# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This repo sets up LoRA fine-tuning of **OpenVLA-7B** (a Vision-Language-Action model) on the **LIBERO** robotics manipulation benchmark. The two main subprojects are:

- `openvla/` — the OpenVLA training/inference codebase (Prismatic VLMs backbone)
- `LIBERO/` — the LIBERO lifelong robot learning benchmark (task environments, eval)

Pre-trained model lives in `models/openvla-7b/`, datasets in `datasets/`, training outputs in `runs/`.

## Environment

All Python commands must run inside the `vla-env` micromamba environment:

```bash
micromamba run -n vla-env <command>
```

## Common Commands

**LoRA fine-tuning on LIBERO-Spatial** (main workflow):
```bash
bash train_lora_libero.sh
```

**Manual fine-tuning invocation** (from `openvla/`):
```bash
micromamba run -n vla-env torchrun --standalone --nnodes 1 --nproc-per-node 1 \
  vla-scripts/finetune.py \
  --vla_path ../models/openvla-7b \
  --data_root_dir ../datasets/modified_libero_rlds \
  --dataset_name libero_spatial_no_noops \
  --run_root_dir ../runs/lora_libero_spatial \
  --adapter_tmp_dir ../runs/adapter_tmp \
  --lora_rank 32 --batch_size 4 --grad_accumulation_steps 4 \
  --learning_rate 5e-4 --image_aug True --max_steps 1000 --save_steps 500
```

**Inference / deployment server** (from `openvla/`):
```bash
micromamba run -n vla-env python vla-scripts/deploy.py --vla_path ../models/openvla-7b
```

**Linting** (from `openvla/`):
```bash
micromamba run -n vla-env make check       # black + ruff (read-only)
micromamba run -n vla-env make autoformat  # black + ruff with fixes
```

## Architecture

### Data Flow

```
LIBERO raw demo → RLDS format (datasets/modified_libero_rlds/)
                        ↓
         prismatic/vla/datasets/dataset.py   (RLDS loader)
                        ↓
         prismatic/vla/action_tokenizer.py   (continuous actions → 256-bin discrete tokens)
                        ↓
         vla-scripts/finetune.py             (LoRA training via HF PEFT)
                        ↓
         runs/lora_libero_spatial/           (adapter checkpoints)
```

### Key Modules

| Path | Role |
|------|------|
| `openvla/vla-scripts/finetune.py` | LoRA fine-tuning entry point; uses HF PEFT + DDP |
| `openvla/vla-scripts/train.py` | Full training from scratch using FSDP |
| `openvla/vla-scripts/deploy.py` | FastAPI REST inference server |
| `openvla/prismatic/conf/vla.py` | Draccus dataclass configs for VLA experiments |
| `openvla/prismatic/vla/action_tokenizer.py` | Maps continuous actions ↔ discrete token IDs |
| `openvla/prismatic/vla/datasets/rlds/oxe/configs.py` | Per-dataset RLDS feature configs (30 KB) |
| `openvla/prismatic/vla/datasets/rlds/oxe/mixtures.py` | Dataset mixture definitions (OXE, Bridge, LIBERO, etc.) |
| `openvla/prismatic/models/registry.py` | Vision backbone + LLM combinations |
| `openvla/prismatic/extern/hf/` | HuggingFace AutoClass compatibility layer |
| `LIBERO/libero/benchmark/` | LIBERO task suite definitions |
| `LIBERO/libero/envs/` | MuJoCo simulation environments |

### Model Architecture

OpenVLA-7B uses the `prism-dinosiglip-224px` backbone: dual vision encoders (DINOv2 + SigLIP) fused and projected into a LLaMA-2 language model. Actions are decoded autoregressively as discrete tokens (256 bins per action dimension), then de-tokenized back to continuous values via `action_tokenizer.py`.

### Adding a New Dataset

1. Add RLDS feature config to `prismatic/vla/datasets/rlds/oxe/configs.py`
2. Add dataset-specific transforms to `prismatic/vla/datasets/rlds/oxe/transforms.py`
3. Register the dataset (or mixture) in `prismatic/vla/datasets/rlds/oxe/mixtures.py`
4. Pass `--dataset_name <your_name>` to `finetune.py`

### Config System

Training hyperparameters are managed via **draccus** dataclasses in `prismatic/conf/`. CLI flags in `finetune.py` / `train.py` override dataclass defaults. VLA experiment presets live in `prismatic/conf/vla.py` under `VLARegistry`.
