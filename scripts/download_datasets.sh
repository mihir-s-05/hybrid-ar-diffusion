#!/bin/bash
# Download all required datasets

set -e

# Create data directory
mkdir -p data

echo "=================================="
echo "Downloading datasets..."
echo "=================================="

# HumanEval
echo "Downloading HumanEval..."
huggingface-cli download openai/openai_humaneval --repo-type dataset --local-dir data/humaneval

# MBPP
echo "Downloading MBPP..."
huggingface-cli download google-research-datasets/mbpp --repo-type dataset --local-dir data/mbpp

# GSM8K
echo "Downloading GSM8K..."
huggingface-cli download openai/gsm8k --repo-type dataset --local-dir data/gsm8k

# Math-Shepherd (for PRM training)
echo "Downloading Math-Shepherd..."
huggingface-cli download peiyi9979/math-shepherd-mistral-7b-prm --repo-type dataset --local-dir data/math_shepherd

# MATH (competition math)
echo "Downloading MATH..."
huggingface-cli download hendrycks/competition_math --repo-type dataset --local-dir data/math

echo "=================================="
echo "All datasets downloaded!"
echo "=================================="
