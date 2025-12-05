#!/bin/bash
# Run inference with the hybrid pipeline

set -e

# Default values
TASK=${1:-humaneval}
MAX_REFINEMENTS=${2:-3}
OUTPUT_DIR=${3:-./results}

echo "=================================="
echo "Running Hybrid Pipeline Inference"
echo "Task: $TASK"
echo "Max Refinements: $MAX_REFINEMENTS"
echo "Output: $OUTPUT_DIR"
echo "=================================="

python -m src.evaluation.evaluate_code \
    --task $TASK \
    --ar_model Qwen/Qwen2.5-Coder-7B-Instruct \
    --prm_model Qwen/Qwen2.5-Math-7B-PRM800K \
    --editor_model GSAI-ML/LLaDA-8B-Instruct \
    --max_refinements $MAX_REFINEMENTS \
    --output_dir $OUTPUT_DIR \
    --verbose

echo "=================================="
echo "Inference complete!"
echo "Results saved to: $OUTPUT_DIR"
echo "=================================="
