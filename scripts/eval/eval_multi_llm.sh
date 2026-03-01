#!/bin/bash
# Evaluation script for Multi-LLM SysDPO
# Example usage:
#   OUTPUT_MODEL_PATH=... REFERENCE_MODELS_PATHS=... OUTPUT_PATH=./outputs/eval python sysdpo/multi_llm/eval.py ...
#
# To evaluate a trained checkpoint, set OUTPUT_MODEL_PATH to a checkpoint directory
# (e.g. $TRAINING_OUTPUT_DIR/sample_toge_0.5_2_QQ/model_70/output_model_Qwen/Qwen1.5-1.8B-Chat).
# To evaluate a pretrained HuggingFace model, set the paths to the model ID
# (e.g. "Qwen/Qwen1.5-1.8B-Chat").

set -e

mkdir -p "$OUTPUT_PATH"

# Step 1: evaluate trained model
python sysdpo/multi_llm/eval.py \
    --master-port 12357 \
    --output-model-path="$OUTPUT_MODEL_PATH" \
    --output-folder="$OUTPUT_PATH" \
    --reference-models-paths="$REFERENCE_MODELS_PATHS" \
    --temperature 0 \
    --rounds 1

STEP1_FOLDER=$(cat "$OUTPUT_PATH/.last_run")

# Step 2: evaluate baseline (pretrained model without fine-tuning)
python sysdpo/multi_llm/eval.py \
    --master-port 12357 \
    --output-model-path="Qwen/Qwen1.5-1.8B-Chat" \
    --output-folder="$OUTPUT_PATH" \
    --reference-models-paths="Qwen/Qwen1.5-1.8B-Chat" \
    --temperature 0 \
    --rounds 1

STEP2_FOLDER=$(cat "$OUTPUT_PATH/.last_run")

# Step 3: compare with alpaca_eval
alpaca_eval \
    --model_outputs "$STEP1_FOLDER/log.json" \
    --reference_outputs "$STEP2_FOLDER/log.json" \
    --output_path "$OUTPUT_PATH" \
    > "$OUTPUT_PATH/stdout.txt"
