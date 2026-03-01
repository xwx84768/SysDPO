#!/bin/bash
# Dataset generation script for LLM + Diffusion SysDPO
# This script generates training datasets by running SysDiffusion and scoring with Regressor

# Required: Set REGRESSOR_PATH (download from link below)
# Regressor model: Download from https://drive.google.com/file/d/1sGkNf1oDgTOOn98YflUKGmKvqDeyLNb4/view?usp=drive_link
# Source/Citation: Latent2im (https://github.com/KelestZ/Latent2im) - Zhuang et al., ICLR 2021
# See README.md for full citation

# Run dataset generation
python sysdpo/llm_diffusion/generate_dataset.py \
  --prompts_file="./datasets/examples/prompts.json" \
  --output_dir="$DATASET_OUTPUT_DIR" \
  --regressor_path="$REGRESSOR_PATH" \
  --lm_model_path="meta-llama/Meta-Llama-3-8B-Instruct" \
  --diffusion_path="stabilityai/stable-diffusion-xl-base-1.0" \
  --sample_num=4 \
  --img_num=3 \
  --master_port=12355 \
  --test_split=0.1 \
  --random_seed=42 \
  --use_fp16

python sysdpo/llm_diffusion/prepare_dataset.py \
    --dataset_file="$DATASET_OUTPUT_DIR/dataset_log.json" \
    --output_csv="$DATASET_OUTPUT_DIR/dataset_train.csv" \
    --test_prompts_file="$DATASET_OUTPUT_DIR/test_prompts.json" \
    --min_score_diff=0.02


echo "Dataset generation complete!"
echo "Images saved to: $DATASET_OUTPUT_DIR/images"
echo "Training CSV saved to: $DATASET_OUTPUT_DIR/dataset_train.csv"
echo "Log JSON saved to: $DATASET_OUTPUT_DIR/dataset_log.json"
echo "Test prompts saved to: $DATASET_OUTPUT_DIR/test_prompts.json"