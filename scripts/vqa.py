"""
VQAv2 fine-tuning: PaliGemma + LoRA, optimizer comparison.

Compares SAHABOSE-KFAC, Vanilla KFAC, EKFAC, Shampoo, and AdamW tracking:
- Clock time
- Peak VRAM (CUDA only)
- CLM cross-entropy loss on answer tokens (eval proxy, not VQA accuracy)
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import sys
import time
from typing import Optional

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import (
    AutoProcessor,
    PaliGemmaForConditionalGeneration,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

# --- local ---
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sahabose_kfac import (
    SahaboseKFAC,
    audit_sahabose_coverage,
    format_sahabose_coverage,
    validate_sahabose_coverage,
)
from utils import load_config, plot_two_panel_metrics

# ==============================================================================
# CONFIG - module-level defaults
# These constants are placeholders only. At runtime, main() loads the YAML
# specified via --config and overwrites every constant here using `global`
# declarations before any helper function runs.
# To change values, edit configs/vqa.yaml - not this block.
# ==============================================================================

OPTIMIZERS_TO_RUN = ["adamw", "sahabose", "kfac", "ekfac", "shampoo"]

MODEL_NAME = "google/paligemma-3b-mix-224"
TRAIN_REPO = "Multimodal-Fatima/VQAv2_train"
VAL_RATIO = 0.1

MAX_TRAIN_SAMPLES = 20_000
MAX_VAL_SAMPLES = 5_000
MAX_LENGTH = 256
MAP_NUM_PROC = 4

LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "v_proj"]

EPOCHS = 1
BATCH_SIZE = 4
EVAL_BATCH_SIZE = 4
GRAD_ACCUM = 4
BF16 = True
LOG_INTERVAL = 50
NUM_WORKERS = min(4, os.cpu_count() or 1)
PREFETCH_FACTOR = 2
PIN_MEMORY = True

ADAMW_LR = 5e-5
ADAMW_WEIGHT_DECAY = 0.01
ADAMW_WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0

SAHABOSE_LR = 1e-4
SAHABOSE_DAMPING = 0.1
SAHABOSE_UPDATE_FREQ = 10
SAHABOSE_MOMENTUM = 0.9
SAHABOSE_WEIGHT_DECAY = 0.01
SAHABOSE_WARMUP_STEPS = 200
SAHABOSE_MAX_FULL_FACTOR_DIM = 2048
SAHABOSE_ENABLE_BOSE = True
SAHABOSE_LP_TAIL = 10.0
SAHABOSE_MASS_TARGET = 0.7

KFAC_LR = 1e-4
KFAC_DAMPING = 0.1
KFAC_UPDATE_FREQ = 10
KFAC_MOMENTUM = 0.9
KFAC_WEIGHT_DECAY = 0.01
KFAC_WARMUP_STEPS = 200
KFAC_MAX_FULL_FACTOR_DIM = 2048

EKFAC_LR = 1e-4
EKFAC_MOMENTUM = 0.9
EKFAC_WEIGHT_DECAY = 0.01
EKFAC_UPDATE_FREQ = 10
EKFAC_EPSILON = 1e-4
EKFAC_MAX_FULL_FACTOR_DIM = 2048

SHAMPOO_LR = 1e-4
SHAMPOO_MOMENTUM = 0.9
SHAMPOO_WEIGHT_DECAY = 0.01
SHAMPOO_UPDATE_FREQ = 10
SHAMPOO_EPSILON = 1e-4
SHAMPOO_MAX_FULL_FACTOR_DIM = 2048

SEED = 42
OUTPUT_DIR = "./vqa_results"

OPTIMIZER_COLORS = {
    "adamw": "#3498DB",
    "kfac": "#F39C12",
    "sahabose": "#2ECC71",
    "ekfac": "#16A085",
    "shampoo": "#8E44AD",
}


# ==============================================================================
# DATASET
# ==============================================================================


def format_vqav2_fatima(example: dict) -> dict:
    return {
        "image": example["image"],
        "question": example["question"],
        "answer": example.get("multiple_choice_answer") or "",
    }


class VQACollator:
    def __init__(self, processor, max_length: int = MAX_LENGTH):
        self.processor = processor
        self.max_length = max_length

    def __call__(self, examples: list[dict]) -> dict:
        images = []
        for ex in examples:
            image = ex["image"]
            if not isinstance(image, Image.Image):
                image = Image.fromarray(image)
            images.append(image.convert("RGB"))

        texts = [f"<image> {ex['question']}\n{ex['answer']}" for ex in examples]
        batch = self.processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
        )

        labels = batch["input_ids"].clone()
        newline_ids = self.processor.tokenizer.encode("\n", add_special_tokens=False)
        if newline_ids:
            newline_id = newline_ids[0]
            for row_idx in range(labels.shape[0]):
                row = labels[row_idx].tolist()
                try:
                    sep_pos = row.index(newline_id)
                    labels[row_idx, : sep_pos + 1] = -100
                except ValueError:
                    pass

        # Mask padding tokens so they don't contribute to the loss
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        batch["labels"] = labels
        return batch


# ==============================================================================
# DIAGNOSTICS
# ==============================================================================


def _mean_or_none(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return None
    return sum(values) / len(values)


def aggregate_diagnostics(optimizer) -> dict:
    history = getattr(optimizer, "diagnostics_history", None)
    if not history:
        return {"max_logdet": 0.0, "mean_kappa": 0.0, "mean_kstar": 0.0, "mean_reff": 0.0}

    if "factor_type" in history[0]:
        factors = [d for d in history if "_annealed" in (d.get("factor_type") or "")]
        if not factors:
            factors = [d for d in history if "_raw" in (d.get("factor_type") or "")]
    else:
        factors = history

    if not factors:
        return {"max_logdet": 0.0, "mean_kappa": 0.0, "mean_kstar": 0.0, "mean_reff": 0.0}

    return {
        "max_logdet": max(d["log_det"] for d in factors),
        "mean_kappa": _mean_or_none([d.get("kappa") for d in factors]),
        "mean_kstar": _mean_or_none([d.get("k_star") for d in factors]),
        "mean_reff": _mean_or_none([d.get("reff", 0.0) for d in factors]),
    }


# ==============================================================================
# MODEL / OPTIMIZER
# ==============================================================================


def build_lora_model():
    use_bf16 = BF16 and torch.cuda.is_available()
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float32,
        device_map="auto",
    )

    vision_module = getattr(model, "vision_tower", None) or getattr(
        getattr(model, "model", None), "vision_tower", None
    )
    if vision_module is None:
        raise AttributeError("Could not find the PaliGemma vision tower.")

    for param in vision_module.parameters():
        param.requires_grad = False

    lora_cfg = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model


def build_optimizer(model, opt_name: str):
    coverage_summary = audit_sahabose_coverage(model)

    if opt_name == "adamw":
        return None, {"lr": ADAMW_LR, "weight_decay": ADAMW_WEIGHT_DECAY}, coverage_summary

    if opt_name == "sahabose":
        coverage_summary = validate_sahabose_coverage(model, label="PaliGemma VQA SAHABOSE-KFAC")
        opt = SahaboseKFAC(
            model,
            lr=SAHABOSE_LR,
            damping=SAHABOSE_DAMPING,
            update_freq=SAHABOSE_UPDATE_FREQ,
            momentum=SAHABOSE_MOMENTUM,
            weight_decay=SAHABOSE_WEIGHT_DECAY,
            warmup_steps=SAHABOSE_WARMUP_STEPS,
            enable_bose=SAHABOSE_ENABLE_BOSE,
            lp_tail=SAHABOSE_LP_TAIL,
            mass_target=SAHABOSE_MASS_TARGET,
            max_full_factor_dim=SAHABOSE_MAX_FULL_FACTOR_DIM,
            trainable_only=True,
            lora_only=True,
            enable_diagnostics=True,
            diagnostics_interval=SAHABOSE_UPDATE_FREQ,
        )
        return opt, {"lr": SAHABOSE_LR, "damping": SAHABOSE_DAMPING, "enable_bose": True}, coverage_summary

    if opt_name == "kfac":
        coverage_summary = validate_sahabose_coverage(model, label="PaliGemma VQA Vanilla KFAC")
        opt = SahaboseKFAC(
            model,
            lr=KFAC_LR,
            damping=KFAC_DAMPING,
            update_freq=KFAC_UPDATE_FREQ,
            momentum=KFAC_MOMENTUM,
            weight_decay=KFAC_WEIGHT_DECAY,
            warmup_steps=KFAC_WARMUP_STEPS,
            enable_bose=False,
            max_full_factor_dim=KFAC_MAX_FULL_FACTOR_DIM,
            trainable_only=True,
            lora_only=True,
            enable_diagnostics=True,
            diagnostics_interval=KFAC_UPDATE_FREQ,
        )
        return opt, {"lr": KFAC_LR, "damping": KFAC_DAMPING, "enable_bose": False}, coverage_summary

    if opt_name == "ekfac":
        from optims import EKFAC
        opt = EKFAC(
            model,
            lr=EKFAC_LR,
            momentum=EKFAC_MOMENTUM,
            weight_decay=EKFAC_WEIGHT_DECAY,
            update_freq=EKFAC_UPDATE_FREQ,
            epsilon=EKFAC_EPSILON,
            max_full_factor_dim=EKFAC_MAX_FULL_FACTOR_DIM,
            trainable_only=True,
        )
        return opt, {"lr": EKFAC_LR, "epsilon": EKFAC_EPSILON}, coverage_summary

    if opt_name == "shampoo":
        from optims import Shampoo
        opt = Shampoo(
            [p for p in model.parameters() if p.requires_grad],
            lr=SHAMPOO_LR,
            momentum=SHAMPOO_MOMENTUM,
            weight_decay=SHAMPOO_WEIGHT_DECAY,
            update_freq=SHAMPOO_UPDATE_FREQ,
            epsilon=SHAMPOO_EPSILON,
            max_full_factor_dim=SHAMPOO_MAX_FULL_FACTOR_DIM,
        )
        return opt, {"lr": SHAMPOO_LR, "epsilon": SHAMPOO_EPSILON}, coverage_summary

    raise ValueError(f"Unknown optimizer: {opt_name!r}")


def build_training_args(opt_name: str, output_dir: str) -> TrainingArguments:
    is_second_order = opt_name in {"sahabose", "kfac", "ekfac", "shampoo"}
    use_bf16 = BF16 and torch.cuda.is_available()
    lr_map = {
        "adamw": ADAMW_LR, "sahabose": SAHABOSE_LR,
        "kfac": KFAC_LR, "ekfac": EKFAC_LR, "shampoo": SHAMPOO_LR,
    }
    wd_map = {
        "adamw": ADAMW_WEIGHT_DECAY, "sahabose": SAHABOSE_WEIGHT_DECAY,
        "kfac": KFAC_WEIGHT_DECAY, "ekfac": EKFAC_WEIGHT_DECAY, "shampoo": SHAMPOO_WEIGHT_DECAY,
    }
    params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "evaluation_strategy" if "evaluation_strategy" in params else "eval_strategy"
    kwargs = {
        "output_dir": output_dir,
        "num_train_epochs": EPOCHS,
        "per_device_train_batch_size": BATCH_SIZE,
        "per_device_eval_batch_size": EVAL_BATCH_SIZE,
        "gradient_accumulation_steps": GRAD_ACCUM,
        "learning_rate": lr_map.get(opt_name, ADAMW_LR),
        "weight_decay": wd_map.get(opt_name, 0.0),
        "warmup_ratio": 0.0 if is_second_order else ADAMW_WARMUP_RATIO,
        "lr_scheduler_type": "constant" if is_second_order else "cosine",
        "bf16": use_bf16,
        "max_grad_norm": MAX_GRAD_NORM if opt_name == "adamw" else 0.0,
        "save_strategy": "no",
        "logging_steps": LOG_INTERVAL,
        "seed": SEED,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_num_workers": NUM_WORKERS,
        "dataloader_pin_memory": PIN_MEMORY and torch.cuda.is_available(),
    }
    kwargs[eval_key] = "epoch"
    if NUM_WORKERS > 0:
        kwargs["dataloader_prefetch_factor"] = PREFETCH_FACTOR
    return TrainingArguments(**kwargs)


# ==============================================================================
# TRAINING
# ==============================================================================


class VQAMetricsCallback(TrainerCallback):
    def __init__(self):
        self.train_losses: list[float] = []
        self.eval_losses: list[float] = []
        self._t0 = 0.0

    def on_train_begin(self, args, state, control, **kwargs):
        self._t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.train_losses.append(float(logs["loss"]))

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics and "eval_loss" in metrics:
            self.eval_losses.append(float(metrics["eval_loss"]))


def reset_vram():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        return True
    return False


def peak_vram_mb() -> Optional[float]:
    if not torch.cuda.is_available():
        return None
    return float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2)


def run_training_for_optimizer(opt_name, model, train_dataset, eval_dataset, collator) -> dict:
    print("\n" + "=" * 50)
    print(f"RUNNING OPTIMIZER: {opt_name}")
    print("=" * 50)

    reset_vram()
    optimizer, hp, coverage_summary = build_optimizer(model, opt_name)

    print("  Hyperparams:", hp)
    print(f"  {format_sahabose_coverage(coverage_summary)}")

    training_args = build_training_args(
        opt_name, os.path.join(OUTPUT_DIR, opt_name)
    )
    if opt_name == "adamw":
        training_args.optim = "adamw_torch"

    history_cb = VQAMetricsCallback()
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        callbacks=[history_cb],
        optimizers=(optimizer, None) if optimizer is not None else (None, None),
    )

    t0 = time.time()
    train_out = trainer.train()
    eval_result = trainer.evaluate()
    total_time = time.time() - t0

    diag = aggregate_diagnostics(optimizer) if optimizer is not None else {}

    return {
        "time": total_time,
        "peak_mem": peak_vram_mb(),
        "train_loss": getattr(train_out, "training_loss", None),
        "eval_loss": eval_result.get("eval_loss"),
        "history": {"train": history_cb.train_losses, "eval": history_cb.eval_losses},
        "coverage": coverage_summary,
        **diag,
    }


# ==============================================================================
# ENTRY POINT
# ==============================================================================


def parse_args():
    parser = argparse.ArgumentParser(description="VQAv2 PaliGemma optimizer benchmark")
    parser.add_argument("--config", required=True, metavar="PATH",
                        help="Path to YAML config file (e.g. configs/vqa.yaml)")
    return load_config(parser.parse_args().config)


def maybe_select(dataset, max_samples):
    if max_samples is None:
        return dataset
    return dataset.select(range(min(int(max_samples), len(dataset))))


def main():
    _cfg = parse_args()

    global OPTIMIZERS_TO_RUN, MODEL_NAME, TRAIN_REPO, VAL_RATIO
    global MAX_TRAIN_SAMPLES, MAX_VAL_SAMPLES, MAX_LENGTH, MAP_NUM_PROC
    global LORA_RANK, LORA_ALPHA, LORA_DROPOUT, LORA_TARGETS
    global EPOCHS, BATCH_SIZE, EVAL_BATCH_SIZE, GRAD_ACCUM, BF16, LOG_INTERVAL
    global NUM_WORKERS, PREFETCH_FACTOR, PIN_MEMORY, SEED, OUTPUT_DIR
    global ADAMW_LR, ADAMW_WEIGHT_DECAY, ADAMW_WARMUP_RATIO, MAX_GRAD_NORM
    global SAHABOSE_LR, SAHABOSE_DAMPING, SAHABOSE_UPDATE_FREQ, SAHABOSE_MOMENTUM
    global SAHABOSE_WEIGHT_DECAY, SAHABOSE_WARMUP_STEPS, SAHABOSE_MAX_FULL_FACTOR_DIM
    global SAHABOSE_ENABLE_BOSE, SAHABOSE_LP_TAIL, SAHABOSE_MASS_TARGET
    global KFAC_LR, KFAC_DAMPING, KFAC_UPDATE_FREQ, KFAC_MOMENTUM
    global KFAC_WEIGHT_DECAY, KFAC_WARMUP_STEPS, KFAC_MAX_FULL_FACTOR_DIM
    global EKFAC_LR, EKFAC_MOMENTUM, EKFAC_WEIGHT_DECAY, EKFAC_UPDATE_FREQ
    global EKFAC_EPSILON, EKFAC_MAX_FULL_FACTOR_DIM
    global SHAMPOO_LR, SHAMPOO_MOMENTUM, SHAMPOO_WEIGHT_DECAY, SHAMPOO_UPDATE_FREQ
    global SHAMPOO_EPSILON, SHAMPOO_MAX_FULL_FACTOR_DIM

    OPTIMIZERS_TO_RUN        = _cfg.optimizers_to_run
    MODEL_NAME               = _cfg.model_name
    TRAIN_REPO               = _cfg.train_repo
    VAL_RATIO                = _cfg.val_ratio
    MAX_TRAIN_SAMPLES        = _cfg.max_train_samples
    MAX_VAL_SAMPLES          = _cfg.max_val_samples
    MAX_LENGTH               = _cfg.max_length
    MAP_NUM_PROC             = _cfg.map_num_proc
    LORA_RANK                = _cfg.lora_rank
    LORA_ALPHA               = _cfg.lora_alpha
    LORA_DROPOUT             = _cfg.lora_dropout
    LORA_TARGETS             = _cfg.lora_targets
    EPOCHS                   = _cfg.epochs
    BATCH_SIZE               = _cfg.batch_size
    EVAL_BATCH_SIZE          = _cfg.eval_batch_size
    GRAD_ACCUM               = _cfg.grad_accum
    BF16                     = _cfg.bf16
    LOG_INTERVAL             = _cfg.log_interval
    NUM_WORKERS              = _cfg.num_workers
    PREFETCH_FACTOR          = _cfg.prefetch_factor
    PIN_MEMORY               = _cfg.pin_memory
    SEED                     = _cfg.seed
    OUTPUT_DIR               = _cfg.output_dir
    ADAMW_LR                 = _cfg.adamw_lr
    ADAMW_WEIGHT_DECAY       = _cfg.adamw_weight_decay
    ADAMW_WARMUP_RATIO       = _cfg.adamw_warmup_ratio
    MAX_GRAD_NORM            = _cfg.max_grad_norm
    SAHABOSE_LR              = _cfg.sahabose_lr
    SAHABOSE_DAMPING         = _cfg.sahabose_damping
    SAHABOSE_UPDATE_FREQ     = _cfg.sahabose_update_freq
    SAHABOSE_MOMENTUM        = _cfg.sahabose_momentum
    SAHABOSE_WEIGHT_DECAY    = _cfg.sahabose_weight_decay
    SAHABOSE_WARMUP_STEPS    = _cfg.sahabose_warmup_steps
    SAHABOSE_MAX_FULL_FACTOR_DIM = _cfg.sahabose_max_full_factor_dim
    SAHABOSE_ENABLE_BOSE     = _cfg.sahabose_enable_bose
    SAHABOSE_LP_TAIL         = _cfg.sahabose_lp_tail
    SAHABOSE_MASS_TARGET     = _cfg.sahabose_mass_target
    KFAC_LR                  = _cfg.kfac_lr
    KFAC_DAMPING             = _cfg.kfac_damping
    KFAC_UPDATE_FREQ         = _cfg.kfac_update_freq
    KFAC_MOMENTUM            = _cfg.kfac_momentum
    KFAC_WEIGHT_DECAY        = _cfg.kfac_weight_decay
    KFAC_WARMUP_STEPS        = _cfg.kfac_warmup_steps
    KFAC_MAX_FULL_FACTOR_DIM = _cfg.kfac_max_full_factor_dim
    EKFAC_LR                 = _cfg.ekfac_lr
    EKFAC_MOMENTUM           = _cfg.ekfac_momentum
    EKFAC_WEIGHT_DECAY       = _cfg.ekfac_weight_decay
    EKFAC_UPDATE_FREQ        = _cfg.ekfac_update_freq
    EKFAC_EPSILON            = _cfg.ekfac_epsilon
    EKFAC_MAX_FULL_FACTOR_DIM = _cfg.ekfac_max_full_factor_dim
    SHAMPOO_LR               = _cfg.shampoo_lr
    SHAMPOO_MOMENTUM         = _cfg.shampoo_momentum
    SHAMPOO_WEIGHT_DECAY     = _cfg.shampoo_weight_decay
    SHAMPOO_UPDATE_FREQ      = _cfg.shampoo_update_freq
    SHAMPOO_EPSILON          = _cfg.shampoo_epsilon
    SHAMPOO_MAX_FULL_FACTOR_DIM = _cfg.shampoo_max_full_factor_dim

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = True

    print(f"Loading {TRAIN_REPO} ...")
    raw = load_dataset(TRAIN_REPO, split="train")
    split = raw.train_test_split(test_size=VAL_RATIO, seed=SEED)
    raw_train = maybe_select(split["train"], MAX_TRAIN_SAMPLES)
    raw_val = maybe_select(split["test"], MAX_VAL_SAMPLES)
    print(f"Train: {len(raw_train):,} | Val: {len(raw_val):,}")

    map_kwargs = {"desc": "Formatting VQAv2"}
    if MAP_NUM_PROC > 1:
        map_kwargs["num_proc"] = MAP_NUM_PROC
    train_ds = raw_train.map(format_vqav2_fatima, **map_kwargs)
    eval_ds  = raw_val.map(format_vqav2_fatima, **map_kwargs)

    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    collator = VQACollator(processor, max_length=MAX_LENGTH)

    results = {}
    for opt_name in OPTIMIZERS_TO_RUN:
        model = build_lora_model()
        res = run_training_for_optimizer(opt_name, model, train_ds, eval_ds, collator)
        results[opt_name] = res

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n\n" + "=" * 80)
    print("COMPARISON RESULTS:")
    print("=" * 80)
    header = f"{'Metric':<20}" + "".join([f" | {opt:<13}" for opt in OPTIMIZERS_TO_RUN])
    print(header)
    print("-" * len(header))

    def row(label, key, fmt=".4f"):
        return f"{label:<20}" + "".join(
            [f" | {results[opt].get(key, 0) or 0:{fmt}<13}" for opt in OPTIMIZERS_TO_RUN]
        )

    print(row("Time (seconds)", "time", ".2f"))
    if any(results[opt].get("peak_mem") for opt in OPTIMIZERS_TO_RUN):
        print(row("Peak VRAM (MB)", "peak_mem", ".2f"))
    print(row("Train Loss", "train_loss"))
    print(row("Eval Loss", "eval_loss"))
    print(row("Max LogDet", "max_logdet", ".2f"))
    print(row("Mean Kappa", "mean_kappa", ".2f"))
    print(row("Mean k*", "mean_kstar", ".2f"))
    print(row("Mean r_eff", "mean_reff", ".2f"))
    print("=" * 80)

    plot_two_panel_metrics(
        {opt: results[opt]["history"] for opt in OPTIMIZERS_TO_RUN},
        save_plot=os.path.join(OUTPUT_DIR, "vqa_loss_curves.png"),
        suptitle="VQAv2: PaliGemma Optimizer Comparison",
        left_metric="train",
        left_title="Training Loss",
        left_xlabel="Log step index",
        left_ylabel="Cross-Entropy Loss",
        right_metric="eval",
        right_title="Validation Loss (CLM)",
        right_xlabel="Epoch",
        right_ylabel="Cross-Entropy Loss",
        optimizer_colors=OPTIMIZER_COLORS,
    )


if __name__ == "__main__":
    main()
