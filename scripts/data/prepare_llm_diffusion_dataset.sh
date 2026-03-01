#!/bin/bash
# Script to prepare dataset for LLM + Diffusion SysDPO training
# 
# This script converts evaluation results into training dataset format.
#
# Usage:
#   ./scripts/data/prepare_diffusion_dataset.sh
#
# Note: The actual script is located at sysdpo/llm_diffusion/prepare_dataset.py
# This shell script is a convenience wrapper.

# Run the dataset preparation script
python sysdpo/llm_diffusion/prepare_dataset.py \
    --dataset_file="./data/eval_results.json" \
    --output_csv="./data/dataset_train.csv" \
    --test_prompts_file="$TEST_PROMPTS_FILE" \
    --min_score_diff=0.02

OUTPUT_CSV="./data/dataset_train.csv"
echo ""
echo "Dataset preparation complete!"
echo "Output CSV: $OUTPUT_CSV"
echo ""


