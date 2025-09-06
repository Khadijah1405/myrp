#!/bin/bash
#SBATCH --job-name=medical-ccs-inference
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16         
#SBATCH --mem=128G                 
#SBATCH --gres=gpu:h100:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/medical_ccs_%j.log 
#SBATCH --error=logs/medical_ccs_%j.err

# Use your existing horse workspace
export WORKSPACE_DIR="/data/horse/ws/khsh060f-rp-workspace/medical-ccs"
export WANDB_DIR="$WORKSPACE_DIR/wandb"
export OUTPUT_DIR="$WORKSPACE_DIR/outputs"
export MODEL_CACHE="$WORKSPACE_DIR/model_cache"
export DATA_DIR="$WORKSPACE_DIR/data"

# Create directories if they don't exist
mkdir -p "$WANDB_DIR" "$OUTPUT_DIR" "$MODEL_CACHE" "$WORKSPACE_DIR/logs"

# Set environment variables for your script
export HCUP_MAPPINGS="$DATA_DIR/final_hcup_mappings.csv"
export INPUT_CSV="$DATA_DIR/textfinal_hcup_categories_FIXED.csv"
export MAX_SAMPLES="1000"
export HF_HOME="$MODEL_CACHE"

# Load modules - adjust based on available modules
module purge
module load foss/2023b
module load Python/3.11.5

# Create and activate environment
python -m venv "$WORKSPACE_DIR/medical_env"
source "$WORKSPACE_DIR/medical_env/bin/activate"

# Install required packages
echo "Installing required packages..."
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets accelerate
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install pandas numpy scikit-learn sentence-transformers wandb

# Change to workspace directory
cd "$WORKSPACE_DIR"

# GPU and system info
echo "==== GPU Info ===="
nvidia-smi
echo "==== System Info ===="
echo "Node: $(hostname)"
echo "Date: $(date)"
echo "Working directory: $(pwd)"
echo "Python version: $(python --version)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "CUDA version: $(python -c 'import torch; print(torch.version.cuda)')"
echo "===================="

# Check if data files exist
echo "Checking data files..."
ls -la "$DATA_DIR/"

# Start the job
echo "Starting Medical CCS Inference..."
python quicktestsingleccs.py inference

echo "Job finished."

# Copy results to logs directory
cp *.json *.jsonl "$WORKSPACE_DIR/outputs/" 2>/dev/null || true

echo "Results saved in $WORKSPACE_DIR/outputs/"