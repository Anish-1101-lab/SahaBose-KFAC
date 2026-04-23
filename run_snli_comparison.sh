#!/bin/bash

# Configuration
MODEL_NAME="google/gemma-2-9b"
DATASET_SIZE=500
EVAL_SIZE=100
EPOCHS=1
BATCH_SIZE=1
LR=2e-4
OUTPUT_DIR="./snli_comparison_results"

# Available Optimizers: adamw, saber, shampoo, soap, ekfac, caspr

echo "Starting SNLI Optimizer Comparison Sweep..."
echo "Model: $MODEL_NAME"
echo "Dataset Size: $DATASET_SIZE | Batch Size: $BATCH_SIZE | LR: $LR"
echo "Optimizers: adamw saber shampoo soap ekfac caspr"

python train_snli_llama.py \
    --model-name "$MODEL_NAME" \
    --dataset-size "$DATASET_SIZE" \
    --eval-size "$EVAL_SIZE" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --learning-rate "$LR" \
    --output-dir "$OUTPUT_DIR" \
    --optimizers adamw saber shampoo soap ekfac caspr \
    --use-wandb \
    --wandb-project "snli-second-order-comparison"

echo "Sweep complete. Results available in $OUTPUT_DIR"
