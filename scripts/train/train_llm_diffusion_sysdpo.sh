#!/bin/bash
# Training script for LLM + Diffusion SysDPO
# Example usage: ./scripts/train/train_diffusion_sysdpo.sh

# Optional: Set HF_TOKEN if using gated models
# export HF_TOKEN="${HF_TOKEN:-your_token_here}"
export TOKENIZERS_PARALLELISM=false

# Run training
accelerate launch --config_file "configs/llm_diffusion/fsdp_config.yaml" sysdpo/llm_diffusion/train.py \
  --pretrained_model_name_or_path="runwayml/stable-diffusion-v1-5" \
  --pretrained_lm_model_name_or_path="meta-llama/Meta-Llama-3-8B-Instruct" \
  --lm_lora \
  --output_dir="$TRAINING_OUTPUT_DIR/llm_diffusion" \
  --dataset_name=$DATASET_NAME \
  --image_folder=$IMAGE_FOLDER \
  --report_to=wandb \
  --resume_from_checkpoint="" \
  --train_batch_size=1 \
  --dataloader_num_workers=16 \
  --gradient_accumulation_steps=128 \
  --num_train_epochs=50 \
  --lm_lr_scheduler="ReduceLROnPlateau" \
  --lr_scheduler="linear" \
  --lr_warmup_steps=200 \
  --learning_rate=1e-6 \
  --lm_learning_rate=1e-7 \
  --scale_lr \
  --checkpointing_steps=50 \
  --max_train_steps=100 \
  --beta_dpo=5000 \
  --lm_beta_dpo=0.5 \
  --tracker_project_name="sysdpo" \
