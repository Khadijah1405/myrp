#!/bin/bash

# Set up environment
export CUDA_VISIBLE_DEVICES=1  # Match your GPU_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate medical_new

# Create logs directory
mkdir -p logsfull

# Run training with logging
echo "Starting training at $(date)"
python finetuninggptcode.py 2>&1 | tee logsfull/training_$(date +%Y%m%d_%H%M%S).log
echo "Training finished at $(date)"