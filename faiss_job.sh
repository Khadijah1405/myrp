#!/bin/bash
#SBATCH --job-name=medical_ccs_finetune
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=medical_ccs_%j.out
#SBATCH --error=medical_ccs_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=khsh060f@example.com

# Print job information
echo "Job ID: $SLURM_JOB_ID"
echo "Job started at: $(date)"
echo "Running on node: $(hostname)"
echo "Working directory: $(pwd)"

# Load conda environment
echo "Activating conda environment..."
source /tmp/conda_envs_khsh060f/medical_new/bin/activate

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=6
export PYTHONUNBUFFERED=1

# Set offline mode to avoid authentication issues
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1

# Print GPU information
echo "GPU Information:"
nvidia-smi

# Change to working directory
cd /home/h2/khsh060f/rp

# Set input file
export INPUT_CSV=textfinal_hcup_categories_FIXEDsmall.csv

# Check if input file exists
if [ ! -f "$INPUT_CSV" ]; then
    echo "ERROR: Input file $INPUT_CSV not found!"
    echo "Available files:"
    ls -la *.csv
    exit 1
fi

echo "Input file: $INPUT_CSV"
echo "File size: $(du -h $INPUT_CSV)"

# Run the fine-tuning
echo "Starting medical CCS fine-tuning..."
echo "Command: python finetuningsingleccsprimary1.py"
echo "----------------------------------------"

python finetuningsingleccsprimary1.py

# Check exit status
if [ $? -eq 0 ]; then
    echo "Fine-tuning completed successfully!"
    echo "Output files:"
    ls -la medical_ccs_lora_optimized_single/
else
    echo "Fine-tuning failed with exit code $?"
fi

# Print final GPU memory usage
echo "Final GPU memory usage:"
nvidia-smi

# Print job completion info
echo "Job completed at: $(date)"
echo "Total runtime: $(date -d@$SECONDS -u +%H:%M:%S)"
