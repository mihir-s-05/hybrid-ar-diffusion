#!/bin/bash
# Train diffusion editor on wrong->right pairs

set -e

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

echo "=================================="
echo "Training Diffusion Editor"
echo "=================================="

accelerate launch --num_processes 8 src/training/train_editor.py \
    --base_model GSAI-ML/LLaDA-8B-Base \
    --training_data ./data/wrong_right_pairs \
    --output_dir ./checkpoints/editor-llada-8b \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-5 \
    --mask_ratio_min 0.3 \
    --mask_ratio_max 0.7 \
    --bf16 \
    --report_to wandb

echo "=================================="
echo "Editor training complete!"
echo "=================================="
