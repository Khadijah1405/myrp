#!/bin/bash

# Set up environment
export CUDA_VISIBLE_DEVICES=3  # Match your GPU_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate rp

# Create logs directory
mkdir -p logs3

# Run training with logging
echo "Starting training at $(date)"
python finetuninggptcode3.py inference 2>&1 | tee logs3/training_$(date +%Y%m%d_%H%M%S).log
echo "Training finished at $(date)"