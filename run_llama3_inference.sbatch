#!/bin/bash
#SBATCH --job-name=llama3_inference
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.out

set -euo pipefail

### 0) Use your long-lived HORSE workspace (99 days)
# Make sure it's extended once outside jobs:
#   ws_extend -F horse rp-workspace 99
WS_DIR="$(readlink -f "$HOME/ws/horse/khsh060f-rp-workspace")"
echo "Using HORSE workspace: $WS_DIR"

### 1) Put all run outputs in HORSE workspace
LOG_DIR="${WS_DIR}/logs"
export WANDB_DIR="${WS_DIR}/wandb"
export CHECKPOINT_DIR="${WS_DIR}/checkpoints"
mkdir -p "$LOG_DIR" "$WANDB_DIR" "$CHECKPOINT_DIR"

### 2) Modules / Python env
module load Python/3.10.18
# IMPORTANT: activate the env's *activate* script
source /tmp/conda_envs_khsh060f/rp/bin/activate

### 3) Debug info (optional)
echo "==== GPU Info ===="
nvidia-smi || true
echo "=================="
python -V

### 4) Resume from latest checkpoint if any
LATEST_CKPT="$(ls -t "$CHECKPOINT_DIR" 2>/dev/null | head -n1 || true)"

if [[ -n "${LATEST_CKPT:-}" ]]; then
  echo "Resuming from checkpoint: ${CHECKPOINT_DIR}/${LATEST_CKPT}"
  python quicktestsingleccs.py inference \
    --resume_from_checkpoint "${CHECKPOINT_DIR}/${LATEST_CKPT}" \
    --output_dir "${CHECKPOINT_DIR}" \
    | tee -a "${LOG_DIR}/inference_${SLURM_JOB_ID}.log"
else
  echo "No checkpoint found. Starting fresh..."
  python quicktestsingleccs.py inference \
    --output_dir "${CHECKPOINT_DIR}" \
    | tee -a "${LOG_DIR}/inference_${SLURM_JOB_ID}.log"
fi

echo "Job finished."