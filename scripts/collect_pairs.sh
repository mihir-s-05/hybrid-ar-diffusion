#!/bin/bash
# Collect wrong->right training pairs for editor

set -e

echo "=================================="
echo "Collecting Wrong->Right Pairs"
echo "=================================="

python src/training/collect_pairs.py \
    --ar_model Qwen/Qwen2.5-Coder-7B-Instruct \
    --dataset humaneval \
    --num_samples_per_problem 16 \
    --temperature 0.7 \
    --output_dir ./data/wrong_right_pairs \
    --verbose

echo "=================================="
echo "Pair collection complete!"
echo "=================================="
