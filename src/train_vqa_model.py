"""
VQAv2 fine-tuning: PaliGemma + LoRA with shared optimizer plumbing.

This script follows the same optimizer integration pattern as the other
multimodal training entrypoints in `src/`:

- SABER/KFAC come from `src/saber-optim/` via `saber_optim_loader.py`
- EKFAC / Shampoo come from the lightweight local `src/saber/` package
- AdamW uses the Trainer built-in path

The dataset and collator remain VQA-specific, but optimizer construction,
coverage validation, profiler wiring, and result reporting now match the rest
of the repo.
"""

from __future__ import annotations

import json
import os
import time
from typing import Optional

import torch
import torch.nn as nn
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

from profiler_toolbox import create_profiler_session, should_profile_optimizer
from run_utils import prepare_run_dir
from saber_coverage import audit_saber_coverage, format_saber_coverage, validate_saber_coverage
from saber_optim_loader import load_saber_kfac
from train_script_utils import parse_runtime_args_with_profiler, plot_two_panel_metrics

SaberKFAC = load_saber_kfac()


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

OPTIMIZERS_TO_RUN = ["adamw", "saber", "kfac", "ekfac", "shampoo"]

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

SABER_LR = 1e-4
SABER_DAMPING = 0.1
SABER_UPDATE_FREQ = 10
SABER_MOMENTUM = 0.9
SABER_WEIGHT_DECAY = 0.01
SABER_WARMUP_STEPS = 200
SABER_MAX_FULL_FACTOR_DIM = 2048
SABER_ENABLE_BOSE = True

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
OPTIMIZER_COLORS = {
    "adamw": "#3498DB",
    "kfac": "#F39C12",
    "saber": "#2ECC71",
    "ekfac": "#16A085",
    "shampoo": "#8E44AD",
}


# -----------------------------------------------------------------------------
# Dataset helpers
# -----------------------------------------------------------------------------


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

        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        batch["labels"] = labels
        return batch


# -----------------------------------------------------------------------------
# Model / optimizer helpers
# -----------------------------------------------------------------------------


def build_lora_model():
    use_bf16 = BF16 and torch.cuda.is_available()
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float32,
        device_map="auto",
    )

    vision_module = None
    if hasattr(model, "vision_tower"):
        vision_module = model.vision_tower
    elif hasattr(model, "model") and hasattr(model.model, "vision_tower"):
        vision_module = model.model.vision_tower

    if vision_module is None:
        raise AttributeError(
            "Could not find the PaliGemma vision tower. Expected `model.vision_tower` "
            "or `vision_tower` on the loaded model."
        )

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


def audit_saber_coverage_vqa(model) -> dict:
    return audit_saber_coverage(model)


def validate_saber_coverage_vqa(model) -> dict:
    return validate_saber_coverage(
        model,
        label="PaliGemma VQA SABER-KFAC/KFAC comparison",
    )


def _mean_or_none(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return None
    return sum(values) / len(values)


def unwrap_optimizer(optimizer):
    current = optimizer
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if hasattr(current, "diagnostics_history"):
            return current
        next_opt = getattr(current, "optimizer", None)
        if next_opt is None:
            return current
        current = next_opt
    return optimizer


def summarize_optimizer_diagnostics(optimizer) -> dict:
    optimizer = unwrap_optimizer(optimizer)
    history = getattr(optimizer, "diagnostics_history", None)
    if not history:
        return {
            "diagnostics_count": 0,
            "mean_kappa": None,
            "mean_k_star": None,
            "mean_log_det": None,
        }

    return {
        "diagnostics_count": len(history),
        "mean_kappa": _mean_or_none([d.get("kappa") for d in history]),
        "mean_k_star": _mean_or_none([d.get("k_star") for d in history]),
        "mean_log_det": _mean_or_none([d.get("log_det") for d in history]),
    }


def format_optimizer_diagnostics(diag_summary: dict) -> str:
    diag_count = int(diag_summary.get("diagnostics_count") or 0)
    if diag_count <= 0:
        return "Diagnostics: n/a"

    mean_kappa = diag_summary.get("mean_kappa")
    mean_k_star = diag_summary.get("mean_k_star")
    mean_log_det = diag_summary.get("mean_log_det")
    kappa_str = f"{mean_kappa:.4g}" if mean_kappa is not None else "n/a"
    k_star_str = f"{mean_k_star:.3f}" if mean_k_star is not None else "n/a"
    log_det_str = f"{mean_log_det:.4g}" if mean_log_det is not None else "n/a"
    return (
        f"Diagnostics ({diag_count}): "
        f"kappa={kappa_str} | k*={k_star_str} | log_det={log_det_str}"
    )


def build_optimizer(model, opt_name: str):
    coverage_summary = audit_saber_coverage_vqa(model)

    if opt_name == "adamw":
        hp = {
            "lr": ADAMW_LR,
            "weight_decay": ADAMW_WEIGHT_DECAY,
            "warmup_ratio": ADAMW_WARMUP_RATIO,
        }
        return None, hp, coverage_summary

    if opt_name == "saber":
        coverage_summary = validate_saber_coverage_vqa(model)
        opt = SaberKFAC(
            model,
            lr=SABER_LR,
            damping=SABER_DAMPING,
            update_freq=SABER_UPDATE_FREQ,
            momentum=SABER_MOMENTUM,
            weight_decay=SABER_WEIGHT_DECAY,
            warmup_steps=SABER_WARMUP_STEPS,
            enable_bose=SABER_ENABLE_BOSE,
            max_full_factor_dim=SABER_MAX_FULL_FACTOR_DIM,
            trainable_only=True,
            lora_only=True,
            enable_diagnostics=True,
            diagnostics_interval=SABER_UPDATE_FREQ,
        )
        hp = {
            "lr": SABER_LR,
            "damping": SABER_DAMPING,
            "update_freq": SABER_UPDATE_FREQ,
            "momentum": SABER_MOMENTUM,
            "weight_decay": SABER_WEIGHT_DECAY,
            "warmup_steps": SABER_WARMUP_STEPS,
            "enable_bose": SABER_ENABLE_BOSE,
            "max_full_factor_dim": SABER_MAX_FULL_FACTOR_DIM,
        }
        return opt, hp, coverage_summary

    if opt_name == "kfac":
        coverage_summary = validate_saber_coverage_vqa(model)
        opt = SaberKFAC(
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
        hp = {
            "lr": KFAC_LR,
            "damping": KFAC_DAMPING,
            "update_freq": KFAC_UPDATE_FREQ,
            "momentum": KFAC_MOMENTUM,
            "weight_decay": KFAC_WEIGHT_DECAY,
            "warmup_steps": KFAC_WARMUP_STEPS,
            "enable_bose": False,
            "max_full_factor_dim": KFAC_MAX_FULL_FACTOR_DIM,
        }
        return opt, hp, coverage_summary

    if opt_name == "ekfac":
        from saber.ekfac import EKFAC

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
        hp = {
            "lr": EKFAC_LR,
            "momentum": EKFAC_MOMENTUM,
            "weight_decay": EKFAC_WEIGHT_DECAY,
            "update_freq": EKFAC_UPDATE_FREQ,
            "epsilon": EKFAC_EPSILON,
            "max_full_factor_dim": EKFAC_MAX_FULL_FACTOR_DIM,
        }
        return opt, hp, coverage_summary

    if opt_name == "shampoo":
        from saber.shampoo import Shampoo

        opt = Shampoo(
            [p for p in model.parameters() if p.requires_grad],
            lr=SHAMPOO_LR,
            momentum=SHAMPOO_MOMENTUM,
            weight_decay=SHAMPOO_WEIGHT_DECAY,
            update_freq=SHAMPOO_UPDATE_FREQ,
            epsilon=SHAMPOO_EPSILON,
            max_full_factor_dim=SHAMPOO_MAX_FULL_FACTOR_DIM,
        )
        hp = {
            "lr": SHAMPOO_LR,
            "momentum": SHAMPOO_MOMENTUM,
            "weight_decay": SHAMPOO_WEIGHT_DECAY,
            "update_freq": SHAMPOO_UPDATE_FREQ,
            "epsilon": SHAMPOO_EPSILON,
            "max_full_factor_dim": SHAMPOO_MAX_FULL_FACTOR_DIM,
        }
        return opt, hp, coverage_summary

    raise ValueError(f"Unknown optimizer: {opt_name}")


def build_training_args(opt_name: str, output_dir: str) -> TrainingArguments:
    is_second_order = opt_name in {"saber", "kfac", "ekfac", "shampoo"}
    use_bf16 = BF16 and torch.cuda.is_available()
    learning_rate = ADAMW_LR if opt_name == "adamw" else (
        SABER_LR if opt_name == "saber" else (
            KFAC_LR if opt_name == "kfac" else (
                EKFAC_LR if opt_name == "ekfac" else SHAMPOO_LR
            )
        )
    )
    weight_decay = ADAMW_WEIGHT_DECAY if opt_name == "adamw" else (
        SABER_WEIGHT_DECAY if opt_name == "saber" else (
            KFAC_WEIGHT_DECAY if opt_name == "kfac" else (
                EKFAC_WEIGHT_DECAY if opt_name == "ekfac" else SHAMPOO_WEIGHT_DECAY
            )
        )
    )

    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=0.0 if is_second_order else ADAMW_WARMUP_RATIO,
        lr_scheduler_type="constant" if is_second_order else "cosine",
        bf16=use_bf16,
        max_grad_norm=MAX_GRAD_NORM if opt_name == "adamw" else 0.0,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=LOG_INTERVAL,
        seed=SEED,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=NUM_WORKERS,
        dataloader_prefetch_factor=PREFETCH_FACTOR if NUM_WORKERS > 0 else None,
        dataloader_pin_memory=PIN_MEMORY and torch.cuda.is_available(),
    )


# -----------------------------------------------------------------------------
# Trainer callbacks / runtime helpers
# -----------------------------------------------------------------------------


class ProfilerOptimizerStepCallback(TrainerCallback):
    def __init__(self, profiler):
        self.profiler = profiler

    def on_step_end(self, args, state, control, **kwargs):
        self.profiler.on_optimizer_step()
        return control


class VQAMetricsHistoryCallback(TrainerCallback):
    def __init__(self):
        self.train_losses: list[float] = []
        self.eval_losses: list[float] = []
        self.step_times: list[float] = []
        self._t0 = 0.0

    def on_train_begin(self, args, state, control, **kwargs):
        self._t0 = time.time()
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.train_losses.append(float(logs["loss"]))
            self.step_times.append(time.time() - self._t0)
        return control

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics and "eval_loss" in metrics:
            self.eval_losses.append(float(metrics["eval_loss"]))
        return control


def reset_vram_tracking() -> str:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        return "cuda"
    return "none"


def peak_vram_mb(backend: str) -> Optional[float]:
    if backend != "cuda":
        return None
    return float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2)


def run_training(
    *,
    model,
    optimizer,
    opt_name: str,
    train_dataset,
    eval_dataset,
    collator,
    profiler,
    run_dir,
) -> dict:
    training_args = build_training_args(opt_name, str(run_dir / f"trainer_{opt_name}"))
    is_second_order = opt_name in {"saber", "kfac", "ekfac", "shampoo"}
    optimizers = (optimizer, None) if is_second_order else (None, None)
    if not is_second_order:
        training_args.optim = "adamw_torch"

    history_cb = VQAMetricsHistoryCallback()
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        callbacks=[history_cb, ProfilerOptimizerStepCallback(profiler)],
        optimizers=optimizers,
    )

    if not is_second_order and trainer.optimizer is None:
        trainer.create_optimizer()

    active_opt = optimizer if is_second_order else trainer.optimizer
    if active_opt is not None:
        profiler.attach_optimizer(active_opt)

    vram_backend = reset_vram_tracking()
    t0 = time.time()
    train_out = trainer.train()
    eval_result = trainer.evaluate()
    total_time = time.time() - t0

    diag_summary = summarize_optimizer_diagnostics(active_opt)
    return {
        "train_losses": history_cb.train_losses,
        "eval_losses": history_cb.eval_losses,
        "step_times": history_cb.step_times,
        "train_loss": getattr(train_out, "training_loss", None),
        "eval_loss": eval_result.get("eval_loss"),
        "total_time": total_time,
        "peak_vram_mb": peak_vram_mb(vram_backend),
        "vram_backend": vram_backend,
        "diagnostics_count": diag_summary["diagnostics_count"],
        "mean_kappa": diag_summary["mean_kappa"],
        "mean_k_star": diag_summary["mean_k_star"],
        "mean_log_det": diag_summary["mean_log_det"],
    }


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------


def main():
    args = parse_runtime_args_with_profiler("VQAv2 fine-tuning with PaliGemma")
    run_dir = prepare_run_dir("vqa")
    print(f"Run directory: {run_dir}")

    metrics_path = run_dir / "metrics.json"
    plot_path = run_dir / "vqa_optimizer_comparison.png"

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = True

    print(f"Loading {TRAIN_REPO} ...")
    raw = load_dataset(TRAIN_REPO, split="train")
    split = raw.train_test_split(test_size=VAL_RATIO, seed=SEED)
    raw_train = split["train"]
    raw_val = split["test"]

    if MAX_TRAIN_SAMPLES is not None:
        raw_train = raw_train.select(range(min(MAX_TRAIN_SAMPLES, len(raw_train))))
    if MAX_VAL_SAMPLES is not None:
        raw_val = raw_val.select(range(min(MAX_VAL_SAMPLES, len(raw_val))))

    print(f"Train: {len(raw_train):,} | Val: {len(raw_val):,}")

    map_kwargs = dict(desc="Formatting VQAv2")
    if MAP_NUM_PROC > 1:
        map_kwargs["num_proc"] = MAP_NUM_PROC

    train_ds = raw_train.map(format_vqav2_fatima, **map_kwargs)
    eval_ds = raw_val.map(format_vqav2_fatima, **map_kwargs)

    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    collator = VQACollator(processor, max_length=MAX_LENGTH)

    results = {}
    for opt_name in OPTIMIZERS_TO_RUN:
        print(f"\n{'=' * 60}")
        print(f"  Optimizer: {opt_name.upper()}")
        print(f"{'=' * 60}")

        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

        model = build_lora_model()
        optimizer, hp, coverage_summary = build_optimizer(model, opt_name)

        print("  Hyperparams:")
        for key, value in sorted(hp.items()):
            print(f"    {key}: {value}")
        print(f"    {format_saber_coverage(coverage_summary)}")

        profile_this = args.enable_profiler and should_profile_optimizer(
            opt_name, args.profile_optimizer_names
        )
        profiler = create_profiler_session(
            enabled=profile_this,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            run_dir=run_dir,
            label=opt_name,
            config_path=args.profiler_config,
        )

        metrics = run_training(
            model=model,
            optimizer=optimizer,
            opt_name=opt_name,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            collator=collator,
            profiler=profiler,
            run_dir=run_dir,
        )
        profiler.finalize()

        metrics["coverage"] = coverage_summary
        results[opt_name] = metrics

        vram_suffix = (
            f" | Peak VRAM {metrics['peak_vram_mb']:.1f} MB"
            if metrics["peak_vram_mb"] is not None
            else ""
        )
        eval_loss = metrics["eval_loss"]
        eval_loss_str = f"{eval_loss:.4f}" if eval_loss is not None else "n/a"
        train_loss = metrics["train_loss"]
        train_loss_str = f"{train_loss:.4f}" if train_loss is not None else "n/a"
        print(
            f"\n[{opt_name}] TrainLoss {train_loss_str} | "
            f"EvalLoss {eval_loss_str} | Time {metrics['total_time']:.1f}s{vram_suffix}"
        )
        print(f"    {format_optimizer_diagnostics(metrics)}")
        print(f"    {format_saber_coverage(coverage_summary)}")

        del model
        if optimizer is not None:
            del optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n{'=' * 70}")
    print(f"  {'Opt':<10} {'TrainLoss':>10} {'EvalLoss':>10} {'Time':>10}")
    print(f"  {'-' * 10} {'-' * 10} {'-' * 10} {'-' * 10}")
    for name, metrics in results.items():
        train_loss = metrics["train_loss"]
        eval_loss = metrics["eval_loss"]
        train_loss_str = f"{train_loss:>9.4f}" if train_loss is not None else f"{'n/a':>10}"
        eval_loss_str = f"{eval_loss:>9.4f}" if eval_loss is not None else f"{'n/a':>10}"
        print(
            f"  {name:<10} {train_loss_str} {eval_loss_str} {metrics['total_time']:>9.1f}s"
        )
        if metrics["peak_vram_mb"] is not None:
            print(f"    Peak VRAM: {metrics['peak_vram_mb']:.1f} MB")
        print(f"    {format_optimizer_diagnostics(metrics)}")
        print(f"    {format_saber_coverage(metrics['coverage'])}")
    print(f"{'=' * 70}")

    plot_two_panel_metrics(
        results,
        save_plot=str(plot_path),
        suptitle="VQAv2: PaliGemma Optimizer Comparison",
        left_metric="train_losses",
        left_title="Training Loss",
        left_xlabel="Log step index",
        left_ylabel="Cross-Entropy Loss",
        right_metric="eval_losses",
        right_title="Validation Loss",
        right_xlabel="Epoch",
        right_ylabel="Cross-Entropy Loss",
        optimizer_colors=OPTIMIZER_COLORS,
    )

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Metrics saved -> {metrics_path}")


if __name__ == "__main__":
    main()
