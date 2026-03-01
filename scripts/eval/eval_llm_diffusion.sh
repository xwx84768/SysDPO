#!/bin/bash
# Evaluation script for LLM + Diffusion SysDPO
# Example usage: ./scripts/eval/eval_diffusion.sh

# Run evaluation
python sysdpo/llm_diffusion/eval.py \
  --model_path="$MODEL_PATH" \
  --model_name="$MODEL_NAME" \
  --unet_path="$UNET_PATH" \
  --output_path="$OUTPUT_PATH" \
  --diffusion_path="runwayml/stable-diffusion-v1-5" \
  --test_prompts_file="$TEST_PROMPTS_FILE" \
  --regressor_path="$REGRESSOR_PATH" \
  --port="$MASTER_PORT"
echo ""
echo "Evaluation complete!"
echo "Results saved to: $OUTPUT_PATH"

# Compute ordering accuracy and average score
echo ""
echo "Computing eval ratio metrics..."
python -m sysdpo.llm_diffusion.eval_ratio "$OUTPUT_PATH/log.json"

