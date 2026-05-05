"""
Image Captioning: BLIP on Flickr30k
===================================
Fine-tunes Salesforce BLIP captioning checkpoints on Flickr30k using
HuggingFace Trainer.

BLIP (Bootstrapping Language-Image Pre-training) is a vision-language
conditional generation model. For captioning, the processor prepares image
pixels together with caption tokens, and the model is trained with standard
teacher-forced language-model loss.

Task overview
-------------
Given an image, generate a natural language caption describing it.
This is a generation task. The model is trained with cross-entropy loss over
caption tokens conditioned on image features.

Dataset: AnyModal/flickr30k
  Fields used:
    "image"            -> PIL Image
    "original_alt_text"-> list[str] of 5 reference captions per image
  We use all 5 captions as separate training examples and all 5 as references
  during BLEU evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import (
    BlipForConditionalGeneration,
    BlipProcessor,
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
from utils import load_config, prepare_run_dir

# ============================================================================
# CONFIG — module-level defaults
# These constants are placeholders only. At runtime, main() loads the YAML
# specified via --config and overwrites every constant listed here using
# `global` declarations, so edits here have no effect when the script is
# invoked normally. Change values in configs/image_captioning_blip.yaml.
# ============================================================================

OPTIMIZERS_TO_RUN = ["adamw", "sahabose", "kfac", "shampoo"]

MODEL_CHECKPOINT = "Salesforce/blip-image-captioning-base"
DATASET_NAME = "AnyModal/flickr30k"
CAPTION_FIELD = "original_alt_text"
CAPTIONS_PER_IMAGE = 5

# Data
MAX_TRAIN_SAMPLES = 5000
MAX_VAL_SAMPLES = 500

# Sequence length
MAX_CAPTION_LENGTH = 64

# Training
EPOCHS = 1
BATCH_SIZE = 16
EVAL_BATCH_SIZE = 16
GRAD_ACCUM = 3  # effective batch = 48
MIXED_PRECISION = "bf16"
LOG_INTERVAL = 1

# Generation
EVAL_GEN_SAMPLES = 500
MAX_NEW_TOKENS = 30
NUM_BEAMS = 3

# DataLoader
NUM_WORKERS = min(4, os.cpu_count() or 1)
PREFETCH_FACTOR = 2
PIN_MEMORY = True

# AdamW
ADAMW_LR = 2e-5
ADAMW_WEIGHT_DECAY = 0.01

# SAHABOSE
# BLIP-base has hidden_size=768 (ViT-B encoder + BERT decoder).
# max_full_factor_dim=1024 so all attention/embedding layers use full Kronecker factors.
#
# Damping fix: old damping=2.1 with eigenvalues ~O(1) (log_det~=815, k*~=430) gave
# preconditioner weights 1/(eig+2.1) with only 3x dynamic range (0.15-0.48), scaling
# gradients DOWN below identity. Dropped to 0.01: max gain = 1/0.01 = 100x; LR lowered
# to 5e-6 to keep effective step size comparable to AdamW's 2e-5.
#
# BOSE re-enabled: with correct damping, tail suppression (lp_tail=10) now has a
# meaningful effect - tail directions get weight 0.1 vs head weight ~1/(eig+0.01)~=1.
# Previously, with damping=2.1, tail weight 1/2.1=0.48 ~= head weight -> BOSE was no-op.
SAHABOSE_LR = 5e-6
SAHABOSE_DAMPING = 0.01
SAHABOSE_UPDATE_FREQ = 20
SAHABOSE_MOMENTUM = 0.9
SAHABOSE_WEIGHT_DECAY = 0.01
SAHABOSE_WARMUP_STEPS = 500
SAHABOSE_MAX_FULL_FACTOR_DIM = 1024
# BOSE disabled: kappa~1490 run showed tail directions (k*=485 suppressed vs KFAC's 662)
# carry vocabulary signal for generation. KFAC outperformed SAHABOSE+BOSE by 2.6pp BLEU-4.
# SAHABOSE now = KFAC + Saha annealing only, to isolate whether annealing helps or hurts.
SAHABOSE_ENABLE_BOSE = False
SAHABOSE_LP_TAIL = 10.0  # unused with BOSE off, kept sane
SAHABOSE_MASS_TARGET = 0.7  # unused with BOSE off

# KFAC (vanilla - no BOSE, no Saha annealing)
# Same damping fix as SAHABOSE. Lower LR proportionally.
KFAC_LR = 5e-6
KFAC_DAMPING = 0.01
KFAC_UPDATE_FREQ = 20
KFAC_MOMENTUM = 0.9
KFAC_WEIGHT_DECAY = 0.01
KFAC_WARMUP_STEPS = 500
KFAC_MAX_FULL_FACTOR_DIM = 1024

# Shampoo
SHAMPOO_LR = 5e-6
SHAMPOO_MOMENTUM = 0.9
SHAMPOO_WEIGHT_DECAY = 0.01
SHAMPOO_UPDATE_FREQ = 20
SHAMPOO_EPSILON = 1e-4
SHAMPOO_MAX_FULL_FACTOR_DIM = 1024

# General
SEED = 1
DEVICE = "auto"
SAVE_PLOT = "flickr_captioning_blip.png"
SAVE_METRICS = "flickr_captioning_blip_metrics.json"

OPTIMIZER_COLORS = {
    "adamw": "#3498DB",
    "kfac": "#F39C12",
    "sahabose": "#2ECC71",
    "shampoo": "#8E44AD",
}

BLIP_FALLBACK_NAME_TOKENS = (
    "class_embedding",
    "position_embedding",
    "norm",  # input_layernorm / post_attention_layernorm (1-D, not K-FAC-able)
    "patch_embed",  # visual.patch_embed.proj.weight
    "embed_tokens",  # token embedding table
)


def audit_sahabose_coverage_blip(model) -> dict:
    return audit_sahabose_coverage(
        model,
        fallback_name_tokens=BLIP_FALLBACK_NAME_TOKENS,
    )


def validate_sahabose_coverage_blip(model) -> dict:
    return validate_sahabose_coverage(
        model,
        fallback_name_tokens=BLIP_FALLBACK_NAME_TOKENS,
        label="BLIP SAHABOSE-KFAC/KFAC comparison",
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


def plot_two_panel_metrics(
    series_by_name: dict,
    *,
    save_plot: str,
    suptitle: str,
    left_metric: str,
    left_title: str,
    left_xlabel: str,
    left_ylabel: str,
    right_metric: str,
    right_title: str,
    right_xlabel: str,
    right_ylabel: str,
    optimizer_colors: dict | None = None,
    default_color: str = "#888888",
) -> None:
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("white")

    for name, metrics in series_by_name.items():
        color = (
            optimizer_colors.get(name, default_color)
            if optimizer_colors
            else default_color
        )
        left_values = metrics.get(left_metric, [])
        right_values = metrics.get(right_metric, [])

        if left_values:
            ax_left.plot(
                range(1, len(left_values) + 1),
                left_values,
                label=name,
                color=color,
                linewidth=2.0,
                alpha=0.9,
            )
        if right_values:
            ax_right.plot(
                range(1, len(right_values) + 1),
                right_values,
                label=name,
                color=color,
                linewidth=2.0,
                marker="o",
                alpha=0.9,
            )

    for ax, title, xlabel, ylabel in [
        (ax_left, left_title, left_xlabel, left_ylabel),
        (ax_right, right_title, right_xlabel, right_ylabel),
    ]:
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.minorticks_on()
        ax.grid(which="minor", alpha=0.15)
        if ax.lines:
            ax.legend()

    fig.suptitle(suptitle, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(save_plot, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nPlot saved -> {save_plot}")


class Flickr30kCaptionDataset(Dataset):
    """Training dataset: one (image, caption) pair per item."""

    def __init__(self, hf_dataset, processor):
        self.processor = processor
        self.pairs: list[tuple] = []
        for item in hf_dataset:
            img = item["image"].convert("RGB")
            for cap in item[CAPTION_FIELD][:CAPTIONS_PER_IMAGE]:
                self.pairs.append((img, cap))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image, caption = self.pairs[idx]

        encoding = self.processor(
            images=image,
            text=caption,
            padding="max_length",
            truncation=True,
            max_length=MAX_CAPTION_LENGTH,
            return_tensors="pt",
        )

        input_ids = inputs["input_ids"][0]
        attention_mask = inputs["attention_mask"][0]
        # pixel_values: (total_patches, channels) — keep whole tensor, NOT [0]
        # image_grid_thw: (1, 3) — keep whole tensor so collate can cat along dim 0
        pixel_values = inputs.get("pixel_values")
        image_grid_thw = inputs.get("image_grid_thw")
        # mm_token_type_ids: required by M-RoPE to distinguish image vs text positions
        mm_token_type_ids = (
            inputs["mm_token_type_ids"][0] if "mm_token_type_ids" in inputs else None
        )

        labels = input_ids.clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "mm_token_type_ids": mm_token_type_ids,
            "labels": labels,
        }


class Flickr30kEvalDataset:
    """Holds images and their five reference captions for BLEU evaluation."""

    def __init__(self, hf_dataset):
        self.images: list = []
        self.references: list[list[str]] = []
        for item in hf_dataset:
            self.images.append(item["image"].convert("RGB"))
            self.references.append(item[CAPTION_FIELD][:CAPTIONS_PER_IMAGE])


def collate_fn(batch: list[dict]) -> dict:
    """Collate with dynamic padding for Qwen2-VL."""
    max_len = max(item["input_ids"].shape[0] for item in batch)
    pad_token_id = 151643  # Qwen2-VL pad token

    input_ids_list = []
    attention_mask_list = []
    labels_list = []
    mm_token_type_ids_list = []
    pixel_values_list = []
    image_grid_thw_list = []
    has_mm_tti = any(item.get("mm_token_type_ids") is not None for item in batch)

    for item in batch:
        seq_len = item["input_ids"].shape[0]
        pad_len = max_len - seq_len

        if pad_len > 0:
            input_ids = torch.cat(
                [
                    item["input_ids"],
                    torch.full((pad_len,), pad_token_id, dtype=torch.long),
                ]
            )
            attention_mask = torch.cat(
                [item["attention_mask"], torch.zeros(pad_len, dtype=torch.long)]
            )
            labels = torch.cat(
                [item["labels"], torch.full((pad_len,), -100, dtype=torch.long)]
            )
            if has_mm_tti and item.get("mm_token_type_ids") is not None:
                mm_tti = torch.cat(
                    [item["mm_token_type_ids"], torch.zeros(pad_len, dtype=torch.long)]
                )
            elif has_mm_tti:
                mm_tti = torch.zeros(max_len, dtype=torch.long)
        else:
            input_ids = item["input_ids"]
            attention_mask = item["attention_mask"]
            labels = item["labels"]
            if has_mm_tti:
                _v = item.get("mm_token_type_ids")
                mm_tti = (
                    _v if _v is not None else torch.zeros(max_len, dtype=torch.long)
                )

        input_ids_list.append(input_ids)
        attention_mask_list.append(attention_mask)
        labels_list.append(labels)
        if has_mm_tti:
            mm_token_type_ids_list.append(mm_tti)

        if item.get("pixel_values") is not None:
            pixel_values_list.append(item["pixel_values"])
        if item.get("image_grid_thw") is not None:
            image_grid_thw_list.append(item["image_grid_thw"])

    result = {
        "input_ids": torch.stack(input_ids_list),
        "attention_mask": torch.stack(attention_mask_list),
        "labels": torch.stack(labels_list),
    }

    if mm_token_type_ids_list:
        result["mm_token_type_ids"] = torch.stack(mm_token_type_ids_list)
    if pixel_values_list:
        # Qwen2-VL expects flat (total_patches_across_batch, channels)
        result["pixel_values"] = torch.cat(pixel_values_list, dim=0)
    if image_grid_thw_list:
        # Each item contributes (1, 3); cat gives (batch_size, 3)
        result["image_grid_thw"] = torch.cat(image_grid_thw_list, dim=0)

    return result


@torch.no_grad()
def compute_bleu(
    model, processor, eval_data: Flickr30kEvalDataset, device, use_amp: bool, amp_dtype
) -> dict:
    try:
        import sacrebleu
    except ImportError:
        print("  sacrebleu not installed -> skipping BLEU. pip install sacrebleu")
        return {"bleu1": 0.0, "bleu2": 0.0, "bleu3": 0.0, "bleu4": 0.0}

    model.eval()
    n = min(EVAL_GEN_SAMPLES, len(eval_data.images))
    hypotheses: list[str] = []

    for img_idx in range(n):
        img = eval_data.images[img_idx]
        enc = processor(images=img, return_tensors="pt").to(device)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out_ids = model.generate(
                pixel_values=enc["pixel_values"],
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=NUM_BEAMS,
                no_repeat_ngram_size=2,
                length_penalty=0.8,
                early_stopping=True,
            )

        caption = processor.decode(out_ids[0], skip_special_tokens=True)
        hypotheses.append(caption)

    refs_transposed = [
        [eval_data.references[img_idx][ref_idx] for img_idx in range(n)]
        for ref_idx in range(CAPTIONS_PER_IMAGE)
    ]

    bleu_scores = {
        f"bleu{ngram}": sacrebleu.metrics.BLEU(max_ngram_order=ngram)
        .corpus_score(hypotheses, refs_transposed)
        .score
        for ngram in range(1, 5)
    }
    model.train()
    return bleu_scores


class CaptionMetricsCallback(TrainerCallback):
    """Runs BLEU generation eval at the end of each epoch."""

    def __init__(
        self, model, processor, eval_data, device, use_amp, amp_dtype
    ):
        self.model = model
        self.processor = processor
        self.eval_data = eval_data
        self.device = device
        self.use_amp = use_amp
        self.amp_dtype = amp_dtype

        self.train_losses: list[float] = []
        self.step_times: list[float] = []
        self.bleu_scores: list[dict] = []
        self._t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.train_losses.append(float(logs["loss"]))
            self.step_times.append(time.time() - self._t0)
        return control

    def on_epoch_end(self, args, state, control, **kwargs):
        print(f"\n  Computing BLEU on {EVAL_GEN_SAMPLES} val images...")
        scores = compute_bleu(
            self.model,
            self.processor,
            self.eval_data,
            self.device,
            self.use_amp,
            self.amp_dtype,
        )
        self.bleu_scores.append(scores)
        print(
            f"  BLEU-1={scores['bleu1']:.1f}  BLEU-2={scores['bleu2']:.1f} "
            f"BLEU-3={scores['bleu3']:.1f}  BLEU-4={scores['bleu4']:.1f}"
        )
        return control

def build_optimizer(model, opt_name: str):
    # All *_LR, *_DAMPING, *_UPDATE_FREQ, etc. are module-level constants that
    # were overwritten from the YAML config by main() before this is called.
    # To change any value, edit configs/image_captioning_blip.yaml.
    coverage_summary = audit_sahabose_coverage_blip(model)

    if opt_name == "adamw":
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=ADAMW_LR,
            weight_decay=ADAMW_WEIGHT_DECAY,
        )
        return (
            opt,
            {"lr": ADAMW_LR, "weight_decay": ADAMW_WEIGHT_DECAY},
            coverage_summary,
        )

    if opt_name == "sahabose":
        coverage_summary = validate_sahabose_coverage_blip(model)
        opt = SahaboseKFAC(
            model,
            lr=SAHABOSE_LR,
            damping=SAHABOSE_DAMPING,
            lp_tail=SAHABOSE_LP_TAIL,
            mass_target=SAHABOSE_MASS_TARGET,
            update_freq=SAHABOSE_UPDATE_FREQ,
            momentum=SAHABOSE_MOMENTUM,
            weight_decay=SAHABOSE_WEIGHT_DECAY,
            warmup_steps=SAHABOSE_WARMUP_STEPS,
            enable_bose=SAHABOSE_ENABLE_BOSE,
            max_full_factor_dim=SAHABOSE_MAX_FULL_FACTOR_DIM,
            enable_diagnostics=True,
            diagnostics_interval=SAHABOSE_UPDATE_FREQ,
        )
        return (
            opt,
            {
                "lr": SAHABOSE_LR,
                "damping": SAHABOSE_DAMPING,
                "lp_tail": SAHABOSE_LP_TAIL,
                "mass_target": SAHABOSE_MASS_TARGET,
                "update_freq": SAHABOSE_UPDATE_FREQ,
                "momentum": SAHABOSE_MOMENTUM,
                "weight_decay": SAHABOSE_WEIGHT_DECAY,
                "warmup_steps": SAHABOSE_WARMUP_STEPS,
                "enable_bose": SAHABOSE_ENABLE_BOSE,
                "max_full_factor_dim": SAHABOSE_MAX_FULL_FACTOR_DIM,
            },
            coverage_summary,
        )

    if opt_name == "kfac":
        coverage_summary = validate_sahabose_coverage_blip(model)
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
            enable_diagnostics=True,
            diagnostics_interval=KFAC_UPDATE_FREQ,
        )
        return (
            opt,
            {
                "lr": KFAC_LR,
                "damping": KFAC_DAMPING,
                "update_freq": KFAC_UPDATE_FREQ,
                "momentum": KFAC_MOMENTUM,
                "weight_decay": KFAC_WEIGHT_DECAY,
                "warmup_steps": KFAC_WARMUP_STEPS,
                "enable_bose": False,
                "max_full_factor_dim": KFAC_MAX_FULL_FACTOR_DIM,
            },
            coverage_summary,
        )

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
        return (
            opt,
            {
                "lr": SHAMPOO_LR,
                "momentum": SHAMPOO_MOMENTUM,
                "weight_decay": SHAMPOO_WEIGHT_DECAY,
                "update_freq": SHAMPOO_UPDATE_FREQ,
                "epsilon": SHAMPOO_EPSILON,
                "max_full_factor_dim": SHAMPOO_MAX_FULL_FACTOR_DIM,
            },
            coverage_summary,
        )

    raise ValueError(f"Unknown optimizer: {opt_name}")


def run_training(
    model,
    processor,
    train_dataset,
    eval_data,
    optimizer,
    device,
    run_dir,
    opt_name,
    coverage_summary,
) -> dict:
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(MIXED_PRECISION)
    use_amp = amp_dtype is not None and device.type == "cuda"
    bf16 = MIXED_PRECISION == "bf16" and device.type == "cuda"
    fp16 = MIXED_PRECISION == "fp16" and device.type == "cuda"

    is_second_order = opt_name in {"sahabose", "kfac", "shampoo"}
    # Cosine decay hurts second-order methods on short runs: LR hits near-zero just as
    # K-FAC factors finish converging (~500 steps), wiping out the curvature benefit.
    # Keep constant LR for second-order; AdamW uses cosine as usual.
    scheduler_type = "constant" if is_second_order else "cosine"
    warmup_steps_count = (
        0
        if is_second_order
        else int(0.06 * (len(train_dataset) // (BATCH_SIZE * GRAD_ACCUM)) * EPOCHS)
    )

    out_dir = str(run_dir / f"trainer_{opt_name}")
    os.makedirs(out_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=(
            ADAMW_LR
            if opt_name == "adamw"
            else SAHABOSE_LR
            if opt_name == "sahabose"
            else KFAC_LR
            if opt_name == "kfac"
            else SHAMPOO_LR
        ),
        weight_decay=(
            ADAMW_WEIGHT_DECAY
            if opt_name == "adamw"
            else SAHABOSE_WEIGHT_DECAY
            if opt_name == "sahabose"
            else KFAC_WEIGHT_DECAY
            if opt_name == "kfac"
            else SHAMPOO_WEIGHT_DECAY
        ),
        lr_scheduler_type=scheduler_type,
        warmup_steps=warmup_steps_count,
        logging_steps=LOG_INTERVAL,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        seed=SEED,
        bf16=bf16,
        fp16=fp16,
        dataloader_num_workers=NUM_WORKERS,
        dataloader_prefetch_factor=PREFETCH_FACTOR if NUM_WORKERS > 0 else None,
        dataloader_pin_memory=PIN_MEMORY and device.type == "cuda",
        dataloader_drop_last=True,
        gradient_checkpointing=False,
        remove_unused_columns=False,
    )

    metrics_cb = CaptionMetricsCallback(
        model, processor, eval_data, device, use_amp, amp_dtype
    )

    optimizers = (optimizer, None) if is_second_order else (None, None)
    if not is_second_order:
        training_args.optim = "adamw_torch"

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collate_fn,
        callbacks=[metrics_cb],
        optimizers=optimizers,
    )

    if not is_second_order and trainer.optimizer is None:
        trainer.create_optimizer()

    active_opt = optimizer if is_second_order else trainer.optimizer

    t0 = time.time()
    train_out = trainer.train()
    total_time = time.time() - t0

    diag_summary = summarize_optimizer_diagnostics(active_opt)
    return {
        "train_losses": metrics_cb.train_losses,
        "step_times": metrics_cb.step_times,
        "bleu_scores": metrics_cb.bleu_scores,
        "total_time": total_time,
        "final_bleu4": metrics_cb.bleu_scores[-1]["bleu4"]
        if metrics_cb.bleu_scores
        else 0.0,
        "final_bleu1": metrics_cb.bleu_scores[-1]["bleu1"]
        if metrics_cb.bleu_scores
        else 0.0,
        "trainer_loss": getattr(train_out, "training_loss", None),
        "diagnostics_count": diag_summary["diagnostics_count"],
        "mean_kappa": diag_summary["mean_kappa"],
        "mean_k_star": diag_summary["mean_k_star"],
        "mean_log_det": diag_summary["mean_log_det"],
        "coverage": coverage_summary,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="BLIP captioning on Flickr30k")
    parser.add_argument("--config", required=True, metavar="PATH",
                        help="Path to YAML config file (e.g. configs/image_captioning_blip.yaml)")
    return load_config(parser.parse_args().config)


def main():
    _cfg = parse_args()

    # Inject config values into module-level constants so all
    # functions and class methods that reference them pick up
    # the loaded values without further argument threading.
    global OPTIMIZERS_TO_RUN, MODEL_CHECKPOINT, DATASET_NAME, CAPTION_FIELD
    global CAPTIONS_PER_IMAGE, MAX_TRAIN_SAMPLES, MAX_VAL_SAMPLES, MAX_CAPTION_LENGTH
    global EPOCHS, BATCH_SIZE, EVAL_BATCH_SIZE, GRAD_ACCUM, MIXED_PRECISION, LOG_INTERVAL
    global EVAL_GEN_SAMPLES, MAX_NEW_TOKENS, NUM_BEAMS, NUM_WORKERS, PREFETCH_FACTOR, PIN_MEMORY
    global ADAMW_LR, ADAMW_WEIGHT_DECAY
    global SAHABOSE_LR, SAHABOSE_DAMPING, SAHABOSE_UPDATE_FREQ, SAHABOSE_MOMENTUM
    global SAHABOSE_WEIGHT_DECAY, SAHABOSE_WARMUP_STEPS, SAHABOSE_MAX_FULL_FACTOR_DIM
    global SAHABOSE_ENABLE_BOSE, SAHABOSE_LP_TAIL, SAHABOSE_MASS_TARGET
    global KFAC_LR, KFAC_DAMPING, KFAC_UPDATE_FREQ, KFAC_MOMENTUM, KFAC_WEIGHT_DECAY
    global KFAC_WARMUP_STEPS, KFAC_MAX_FULL_FACTOR_DIM
    global SHAMPOO_LR, SHAMPOO_MOMENTUM, SHAMPOO_WEIGHT_DECAY, SHAMPOO_UPDATE_FREQ
    global SHAMPOO_EPSILON, SHAMPOO_MAX_FULL_FACTOR_DIM
    global SEED, DEVICE

    OPTIMIZERS_TO_RUN          = _cfg.optimizers_to_run
    MODEL_CHECKPOINT           = _cfg.model_checkpoint
    DATASET_NAME               = _cfg.dataset_name
    CAPTION_FIELD              = _cfg.caption_field
    CAPTIONS_PER_IMAGE         = _cfg.captions_per_image
    MAX_TRAIN_SAMPLES          = _cfg.max_train_samples
    MAX_VAL_SAMPLES            = _cfg.max_val_samples
    MAX_CAPTION_LENGTH         = _cfg.max_caption_length
    EPOCHS                     = _cfg.epochs
    BATCH_SIZE                 = _cfg.batch_size
    EVAL_BATCH_SIZE            = _cfg.eval_batch_size
    GRAD_ACCUM                 = _cfg.grad_accum
    MIXED_PRECISION            = _cfg.mixed_precision
    LOG_INTERVAL               = _cfg.log_interval
    EVAL_GEN_SAMPLES           = _cfg.eval_gen_samples
    MAX_NEW_TOKENS             = _cfg.max_new_tokens
    NUM_BEAMS                  = _cfg.num_beams
    NUM_WORKERS                = _cfg.num_workers
    PREFETCH_FACTOR            = _cfg.prefetch_factor
    PIN_MEMORY                 = _cfg.pin_memory
    ADAMW_LR                   = _cfg.adamw_lr
    ADAMW_WEIGHT_DECAY         = _cfg.adamw_weight_decay
    SAHABOSE_LR                = _cfg.sahabose_lr
    SAHABOSE_DAMPING           = _cfg.sahabose_damping
    SAHABOSE_UPDATE_FREQ       = _cfg.sahabose_update_freq
    SAHABOSE_MOMENTUM          = _cfg.sahabose_momentum
    SAHABOSE_WEIGHT_DECAY      = _cfg.sahabose_weight_decay
    SAHABOSE_WARMUP_STEPS      = _cfg.sahabose_warmup_steps
    SAHABOSE_MAX_FULL_FACTOR_DIM = _cfg.sahabose_max_full_factor_dim
    SAHABOSE_ENABLE_BOSE       = _cfg.sahabose_enable_bose
    SAHABOSE_LP_TAIL           = _cfg.sahabose_lp_tail
    SAHABOSE_MASS_TARGET       = _cfg.sahabose_mass_target
    KFAC_LR                    = _cfg.kfac_lr
    KFAC_DAMPING               = _cfg.kfac_damping
    KFAC_UPDATE_FREQ           = _cfg.kfac_update_freq
    KFAC_MOMENTUM              = _cfg.kfac_momentum
    KFAC_WEIGHT_DECAY          = _cfg.kfac_weight_decay
    KFAC_WARMUP_STEPS          = _cfg.kfac_warmup_steps
    KFAC_MAX_FULL_FACTOR_DIM   = _cfg.kfac_max_full_factor_dim
    SHAMPOO_LR                 = _cfg.shampoo_lr
    SHAMPOO_MOMENTUM           = _cfg.shampoo_momentum
    SHAMPOO_WEIGHT_DECAY       = _cfg.shampoo_weight_decay
    SHAMPOO_UPDATE_FREQ        = _cfg.shampoo_update_freq
    SHAMPOO_EPSILON            = _cfg.shampoo_epsilon
    SHAMPOO_MAX_FULL_FACTOR_DIM = _cfg.shampoo_max_full_factor_dim
    SEED                       = _cfg.seed
    DEVICE                     = _cfg.device

    run_dir = prepare_run_dir("flickr_captioning_blip")
    print(f"Run directory: {run_dir}")

    global SAVE_PLOT, SAVE_METRICS
    SAVE_PLOT = str(run_dir / "flickr_captioning_blip.png")
    SAVE_METRICS = str(run_dir / "flickr_captioning_blip_metrics.json")

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = True

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if DEVICE == "auto"
        else torch.device(DEVICE)
    )
    print(f"Device: {device}")

    print(f"Loading {DATASET_NAME}...")
    raw_train = load_dataset(DATASET_NAME, split="train")
    raw_val = load_dataset(DATASET_NAME, split="validation")

    if MAX_TRAIN_SAMPLES is not None:
        raw_train = raw_train.select(range(min(MAX_TRAIN_SAMPLES, len(raw_train))))
    if MAX_VAL_SAMPLES is not None:
        raw_val = raw_val.select(range(min(MAX_VAL_SAMPLES, len(raw_val))))

    print(f"Train images: {len(raw_train):,}  Val images: {len(raw_val):,}")

    print(f"Loading {MODEL_CHECKPOINT}...")
    processor = BlipProcessor.from_pretrained(MODEL_CHECKPOINT)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    print("Building datasets...")
    train_dataset = Flickr30kCaptionDataset(raw_train, processor)
    eval_data = Flickr30kEvalDataset(raw_val)
    print(f"Train pairs: {len(train_dataset):,}  Val images: {len(eval_data.images):,}")

    results = {}
    for opt_name in OPTIMIZERS_TO_RUN:
        print(f"\n{'=' * 60}\n  Optimizer: {opt_name.upper()}\n{'=' * 60}")
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

        model = BlipForConditionalGeneration.from_pretrained(
            MODEL_CHECKPOINT,
            torch_dtype=torch.bfloat16 if MIXED_PRECISION == "bf16" else torch.float32,
        ).to(device)

        total = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {total:,}")

        optimizer, hp, coverage_summary = build_optimizer(model, opt_name)
        print("  Hyperparams:")
        for key, value in sorted(hp.items()):
            print(f"    {key}: {value}")
        print(f"    {format_sahabose_coverage(coverage_summary)}")

        metrics = run_training(
            model,
            processor,
            train_dataset,
            eval_data,
            optimizer,
            device,
            run_dir,
            opt_name,
            coverage_summary,
        )
        results[opt_name] = metrics

        print(
            f"\n[{opt_name}] BLEU-4={metrics['final_bleu4']:.1f}  "
            f"BLEU-1={metrics['final_bleu1']:.1f}  "
            f"Time={metrics['total_time']:.1f}s"
        )
        print(f"    {format_optimizer_diagnostics(metrics)}")
        print(f"    {format_sahabose_coverage(metrics['coverage'])}")

        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n{'=' * 60}")
    print(f"  {'Opt':<10} {'BLEU-4':>8} {'BLEU-1':>8} {'Time':>10}")
    print(f"  {'-' * 10} {'-' * 8} {'-' * 8} {'-' * 10}")
    for name, metrics in results.items():
        print(
            f"  {name:<10} {metrics['final_bleu4']:>7.1f}% {metrics['final_bleu1']:>7.1f}% "
            f"{metrics['total_time']:>9.1f}s"
        )
        print(f"    {format_optimizer_diagnostics(metrics)}")
        print(f"    {format_sahabose_coverage(metrics['coverage'])}")
    print(f"{'=' * 60}")

    for name in results:
        results[name]["val_bleu4"] = [
            score["bleu4"] for score in results[name]["bleu_scores"]
        ]

    plot_two_panel_metrics(
        results,
        save_plot=SAVE_PLOT,
        suptitle="Flickr30k Image Captioning (BLIP)",
        left_metric="train_losses",
        left_title="Training Loss",
        left_xlabel="Log Step",
        left_ylabel="Cross-Entropy Loss",
        right_metric="val_bleu4",
        right_title="Validation BLEU-4",
        right_xlabel="Epoch",
        right_ylabel="BLEU-4 (%)",
        optimizer_colors=OPTIMIZER_COLORS,
    )

    with open(SAVE_METRICS, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Metrics saved -> {SAVE_METRICS}")


if __name__ == "__main__":
    main()
