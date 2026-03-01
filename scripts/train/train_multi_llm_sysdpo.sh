#!/bin/bash
# Training script for Multi-LLM SysDPO
# Example usage: ./scripts/train/train_llm_sysdpo.sh

# Run training
accelerate launch sysdpo/multi_llm/train.py \
  --output_model_path="Qwen/Qwen1.5-1.8B-Chat" \
  --mid_model_path_list="Qwen/Qwen1.5-1.8B-Chat" \
  --lora \
  --output_dir="$TRAINING_OUTPUT_DIR/multi_llm" \
  --dataset_name="Intel/orca_dpo_pairs" \
  --mid_learning_rate=1e-7 \
  --output_learning_rate=1e-7 \
  --mid_warmup_steps=20 \
  --output_warmup_steps=20 \
  --beta=0.5 \
  --eps=1e-7 \
  --rounds=1 \
  --test_split=0.05 \
  --num_epochs=2 \
  --num_sample=2 \
  --num_beams=2 \
  --diversity_penalty=20.0 \
  --num_beam_groups=2 \
  --batch_size=1 \
  --max_tokens=256 \
  --gradient_accumulation_steps=64 \
  --checkpoint_steps=10 \
  --max_train_steps=70 \
  --mixed_precision=bf16 \
  --report_to=wandb \
  --tracker_project_name="sysdpo"

