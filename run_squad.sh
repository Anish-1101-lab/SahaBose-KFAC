#!/bin/bash

# --- Slurm Configuration ---
#SBATCH --job-name=saber-squad-llama
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%j_squad_train.log
#SBATCH --error=logs/%j_squad_train.err

# 1. Create logs directory if it doesn't exist
mkdir -p logs

echo "Starting job $SLURM_JOB_ID on $(hostname) at $(date)"

# 2. Fix Environment (Recreate venv if paths are broken or missing)
# We check if VIRTUAL_ENV in activate points to the current directory
if [ -d "venv" ]; then
    VENV_PATH=$(grep "VIRTUAL_ENV=" venv/bin/activate | cut -d'=' -f2 | tr -d '"')
    CURRENT_DIR=$(pwd)
    if [[ "$VENV_PATH" != *"$CURRENT_DIR"* ]]; then
        echo "Detected broken venv paths (pointing to $VENV_PATH). Recreating..."
        rm -rf venv
    fi
fi

if [ ! -d "venv" ]; then
    echo "Creating fresh virtual environment with Python 3.12..."
    python3.12 -m venv venv
    source venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt
else
    echo "Activating existing virtual environment..."
    source venv/bin/activate
fi

# 3. Verify Hardware
nvidia-smi

# 4. Run Training
# Note: Using dataset-size 20000 and eval-size 3000 as requested for scaling.
echo "Launching training script..."
python train_squad_llama.py \
    --use-wandb \
    --wandb-project saber-squad-evaluation \
    --dataset-size 20000 \
    --eval-size 3000 \
    --batch-size 4 \
    --epochs 1

echo "Job finished at $(date)"

