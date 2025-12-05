#!/bin/bash
# Run full evaluation on all benchmarks

set -e

OUTPUT_DIR=${1:-./results/full_eval}

echo "=================================="
echo "Running Full Evaluation Suite"
echo "Output: $OUTPUT_DIR"
echo "=================================="

# Create output directory
mkdir -p $OUTPUT_DIR

# Code benchmarks
echo ""
echo "--- HumanEval ---"
python -m src.evaluation.evaluate_code \
    --task humaneval \
    --ar_model Qwen/Qwen2.5-Coder-7B-Instruct \
    --prm_model Qwen/Qwen2.5-Math-7B-PRM800K \
    --editor_model GSAI-ML/LLaDA-8B-Instruct \
    --max_refinements 3 \
    --output_dir $OUTPUT_DIR/humaneval \
    --verbose

echo ""
echo "--- MBPP ---"
python -m src.evaluation.evaluate_code \
    --task mbpp \
    --ar_model Qwen/Qwen2.5-Coder-7B-Instruct \
    --prm_model Qwen/Qwen2.5-Math-7B-PRM800K \
    --editor_model GSAI-ML/LLaDA-8B-Instruct \
    --max_refinements 3 \
    --output_dir $OUTPUT_DIR/mbpp \
    --verbose

# Math benchmarks
echo ""
echo "--- GSM8K ---"
python -m src.evaluation.evaluate_math \
    --task gsm8k \
    --ar_model Qwen/Qwen2.5-Math-7B-Instruct \
    --prm_model Qwen/Qwen2.5-Math-7B-PRM800K \
    --editor_model GSAI-ML/LLaDA-8B-Instruct \
    --max_refinements 3 \
    --output_dir $OUTPUT_DIR/gsm8k \
    --verbose

echo ""
echo "--- MATH ---"
python -m src.evaluation.evaluate_math \
    --task math \
    --ar_model Qwen/Qwen2.5-Math-7B-Instruct \
    --prm_model Qwen/Qwen2.5-Math-7B-PRM800K \
    --editor_model GSAI-ML/LLaDA-8B-Instruct \
    --max_refinements 3 \
    --output_dir $OUTPUT_DIR/math \
    --verbose

echo "=================================="
echo "Full evaluation complete!"
echo "Results saved to: $OUTPUT_DIR"
echo "=================================="
