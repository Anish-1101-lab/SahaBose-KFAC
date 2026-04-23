#!/bin/bash

# --- Slurm Configuration ---
#SBATCH --job-name=squad-full
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%j_squad_full.log
#SBATCH --error=logs/%j_squad_full.err

# 1. Create logs directory
mkdir -p logs

echo "Starting FULL SQuAD job $SLURM_JOB_ID on $(hostname) at $(date)"

# 2. Environment Setup
if [ -d "venv" ]; then
    source venv/bin/activate
    # Force latest packages for Gemma-2 stability
    pip install -U transformers peft accelerate
else
    echo "Error: venv not found."
    exit 1
fi

# 3. Verify Hardware
nvidia-smi

# 4. Run Training on FULL SQuAD dataset
echo "Launching training script with stability fixes (warmup + grad clipping)..."
python train_squad_llama.py \
    --use-wandb \
    --wandb-project saber-squad-full-scale \
    --dataset-size 0 \
    --eval-size 0 \
    --batch-size 4 \
    --learning-rate 5e-6 \
    --warmup-ratio 0.1 \
    --epochs 1

echo "Job finished at $(date)"
