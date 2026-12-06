#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Clean Z-Image TriFlow Training Launch Script
#   - [0, 1] (`t`):       CM loss (with DDE) + DMD optimization for few-step gen
#   - [1, 2] (`2 - t`):   Real FM anchor loss (against frozen teacher CFG)
#   - [2, 3] (`2 + t`):   Fake score loss (on student [0, 1] predictions)
#
# Replace all `your_*_path/...` placeholders below before running.
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

# ---- Paths (EDIT THESE) ----
export MODEL_NAME="${MODEL_NAME:-your_model_path/Z-Image}"
# Optional custom init checkpoints (set to "NONE" to load directly from MODEL_NAME/transformer)
export STUDENT_INIT_CKPT="${STUDENT_INIT_CKPT:-your_model_path/warmup_checkpoint/student.pt}"
export TEACHER_CKPT="${TEACHER_CKPT:-your_model_path/teacher_checkpoint/student.pt}"
export TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-your_data_path/images}"
export TRAIN_DATA_META="${TRAIN_DATA_META:-your_data_path/metadata.json}"
export OUTPUT_DIR="${OUTPUT_DIR:-your_output_path/z_image_triflow}"
export LOCAL_OUTPUT_DIR="${LOCAL_OUTPUT_DIR:-your_local_tmp_path/z_image_triflow}"
# Optional cached negative prompt embedding (.pt); leave empty to auto-generate in OUTPUT_DIR
export NEG_EMBED_PATH="${NEG_EMBED_PATH:-}"

# Multi-dataset example (JSON lists of matching lengths):
# export TRAIN_DATA_DIR='["your_data_path/dataset_a/images","your_data_path/dataset_b/images"]'
# export TRAIN_DATA_META='["your_data_path/dataset_a/metadata.json","your_data_path/dataset_b/metadata.json"]'

# ---- Distributed Launch Settings ----
NUM_GPUS="${NUM_GPUS:-8}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

# ---- DMD Loss Space & Rollout NFE ----
# DMD_SPACE: "v" = velocity-space contrast (Eq. 7-8, default), "x0" = normalized x0-space DMD2
# DMD_NUM_STEPS: >0 (e.g. 4) = fixed-NFE on-policy DMD2 rollout from pure noise; 0 = off-policy single-step
DMD_SPACE="${DMD_SPACE:-v}"
DMD_NUM_STEPS="${DMD_NUM_STEPS:-4}"

EXTRA_ARGS=()
if [[ -n "${STUDENT_INIT_CKPT}" && "${STUDENT_INIT_CKPT}" != "NONE" ]]; then
  EXTRA_ARGS+=(--transformer_path "${STUDENT_INIT_CKPT}")
fi
if [[ -n "${TEACHER_CKPT}" && "${TEACHER_CKPT}" != "NONE" ]]; then
  EXTRA_ARGS+=(--teacher_transformer_path "${TEACHER_CKPT}")
fi
if [[ -n "${LOCAL_OUTPUT_DIR}" ]]; then
  EXTRA_ARGS+=(--local_output_dir "${LOCAL_OUTPUT_DIR}")
fi
if [[ -n "${NEG_EMBED_PATH}" ]]; then
  EXTRA_ARGS+=(--precomputed_negative_prompt_embed_path "${NEG_EMBED_PATH}")
fi

torchrun \
  --nproc_per_node="${NUM_GPUS}" \
  --nnodes="${NNODES}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  train.py \
  --pretrained_model_name_or_path="${MODEL_NAME}" \
  --train_data_dir="${TRAIN_DATA_DIR}" \
  --train_data_meta="${TRAIN_DATA_META}" \
  --output_dir="${OUTPUT_DIR}" \
  --use_precomputed_latents \
  --image_sample_size=1024 \
  --train_batch_size=4 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=8 \
  --num_train_epochs=10 \
  --learning_rate=1e-5 \
  --lr_scheduler="constant_with_warmup" \
  --lr_warmup_steps=0 \
  --adam_beta1=0.0 \
  --adam_beta2=0.999 \
  --adam_weight_decay=0.0 \
  --adam_epsilon=1e-8 \
  --max_grad_norm=1.0 \
  --mixed_precision="bf16" \
  --gradient_checkpointing \
  --vae_mini_batch=2 \
  --seed=42 \
  --t_mean=0.8 \
  --t_std=1.6 \
  --facm_uniform_start_step=50000 \
  --facm_uniform_end_step=100000 \
  --cfgw=3.0 \
  --glow=0.0 \
  --ghigh=1.0 \
  --negative_prompt="bad detailed, blurry, low quality, empty, bad composition" \
  --delta_t=0.005 \
  --p=0.5 \
  --train_shift=3.0 \
  --fm_shift=3.0 \
  --cm_shift=3.0 \
  --dmd_space="${DMD_SPACE}" \
  --dmd_num_steps="${DMD_NUM_STEPS}" \
  --dmd_ratio=3 \
  --fm_weight=1.0 \
  --cm_weight=1.0 \
  --fake_weight=1.0 \
  --dmd_weight=2.0 \
  --checkpointing_steps=500 \
  --validation_steps=100 \
  --log_interval=10 \
  --loss_grad_norm_steps=1000 \
  --enable_validation \
  --num_validation_samples=4 \
  "${EXTRA_ARGS[@]}" \
  "$@"
