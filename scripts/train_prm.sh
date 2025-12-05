#!/bin/bash
# Train Process Reward Model on Math-Shepherd

set -e

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

echo "=================================="
echo "Training Process Reward Model"
echo "=================================="

accelerate launch --num_processes 8 src/training/train_prm.py \
    --model_name_or_path Qwen/Qwen2.5-Math-7B \
    --dataset_name trl-lib/math_shepherd \
    --output_dir ./checkpoints/prm-qwen-7b \
    --num_train_epochs 2 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --learning_rate 2e-5 \
    --warmup_ratio 0.1 \
    --logging_steps 10 \
    --save_steps 500 \
    --bf16 \
    --report_to wandb

echo "=================================="
echo "PRM training complete!"
echo "=================================="
