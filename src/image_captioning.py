"""
Image Captioning: GIT on Flickr30k
====================================
Fine-tunes microsoft/git-base on Flickr30k using HuggingFace Trainer.
GIT (Generative Image-to-text Transformer) is a decoder-only model that
conditions on image patch embeddings and autoregressively generates captions.

Task overview
-------------
Given an image, generate a natural language caption describing it.
This is a generation task (unlike VQA/retrieval which are classification
or ranking tasks). The model is trained with standard causal LM loss over
the caption tokens, conditioned on image features.

Dataset: AnyModal/flickr30k
  Fields used:
    "image"            → PIL Image
    "original_alt_text"→ list[str] of 5 reference captions per image
  We pick ONE caption per image for training (randomly sampled each epoch
  via shuffle). All 5 are used as references during BLEU evaluation.

Model: microsoft/git-base
  - Encoder: ViT-style image encoder (patch embeddings)
  - Decoder: GPT-2-style causal transformer
  - The processor handles both image preprocessing and tokenisation.
  - Input to the model: pixel_values + input_ids (caption tokens)
  - Loss: cross-entropy over caption tokens (image tokens are not in the loss)
  - Generation: model.generate(pixel_values=...) → caption token ids

Metrics
-------
  Training  : cross-entropy loss (Trainer-reported)
  Validation: BLEU-1/2/3/4 (corpus-level, multi-reference)
              CIDEr is the standard captioning metric in papers but requires
              the pycocoevalcap library. We use sacrebleu here for zero
              extra dependencies. Set COMPUTE_CIDER=True if you have
              pycocoevalcap installed.

  BLEU is computed over EVAL_GEN_SAMPLES generated captions at end of each
  epoch. Generation is slow for large val sets — keep EVAL_GEN_SAMPLES ≤ 500
  for reasonable epoch times.

Requires: torch, transformers, datasets, Pillow, sacrebleu, matplotlib
    pip install transformers datasets Pillow sacrebleu matplotlib
"""

from __future__ import annotations

import argparse
import json
import os
import time

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from profiler_toolbox import add_profiler_cli_args, create_profiler_session, should_profile_optimizer
from run_utils import prepare_run_dir

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════

OPTIMIZERS_TO_RUN = ["adamw", "saber", "kfac"]

MODEL_CHECKPOINT = "microsoft/git-base"
DATASET_NAME = "AnyModal/flickr30k"
CAPTION_FIELD = "original_alt_text"  # list[str] of 5 captions per image
CAPTIONS_PER_IMAGE = 5

# Data
MAX_TRAIN_SAMPLES = 2000  # Small-data comparison regime
MAX_VAL_SAMPLES = 500  # images used for BLEU eval; None = all 1K

# Sequence length
# GIT tokenises captions; Flickr30k captions average ~11 tokens.
# 64 tokens covers >99% of captions with headroom.
MAX_CAPTION_LENGTH = 64

# Training
EPOCHS = 2
BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
GRAD_ACCUM = 2  # effective batch = 32
MIXED_PRECISION = "bf16"
LOG_INTERVAL = 1  # Trainer logging_steps

# Generation (for BLEU eval)
EVAL_GEN_SAMPLES = 500  # evaluate on the full validation subset
MAX_NEW_TOKENS = 30  # shorter captions fit Flickr30k better
NUM_BEAMS = 3  # slightly less brittle than wider beam search on small data

# DataLoader
NUM_WORKERS = min(4, os.cpu_count() or 1)
PREFETCH_FACTOR = 2
PIN_MEMORY = True

# AdamW
ADAMW_LR = 2e-5
ADAMW_WEIGHT_DECAY = 0.01

# ───────────────────────────────────────────────────────────────────────────
# SABER — Tuned for causal LM
# ───────────────────────────────────────────────────────────────────────────
SABER_LR = 5e-5
SABER_DAMPING = 0.1
SABER_UPDATE_FREQ = 50
SABER_MOMENTUM = 0.9
SABER_WEIGHT_DECAY = 0.01
SABER_WARMUP_STEPS = 100
SABER_MAX_FULL_FACTOR_DIM = 512
SABER_ENABLE_BOSE = True

# ───────────────────────────────────────────────────────────────────────────
# KFAC — Baseline
# ───────────────────────────────────────────────────────────────────────────
KFAC_LR = 5e-5
KFAC_DAMPING = 0.1
KFAC_UPDATE_FREQ = 50
KFAC_MOMENTUM = 0.9
KFAC_WEIGHT_DECAY = 0.01
KFAC_WARMUP_STEPS = 100
KFAC_MAX_FULL_FACTOR_DIM = 512

# General
SEED = 1
DEVICE = "auto"
SAVE_PLOT = "flickr_captioning.png"
SAVE_METRICS = "flickr_captioning_metrics.json"

OPTIMIZER_COLORS = {
    "adamw": "#3498DB",
    "kfac": "#F39C12",
    "saber": "#2ECC71",
}


def parse_runtime_args_with_profiler(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    add_profiler_cli_args(parser)
    return parser.parse_args()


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
        color = optimizer_colors.get(name, default_color) if optimizer_colors else default_color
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


# ═══════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════


class Flickr30kCaptionDataset(Dataset):
    """
    Training dataset: one (image, caption) pair per item.

    We expand each image into CAPTIONS_PER_IMAGE training examples so
    every caption is seen during training. With shuffle=True in the
    DataLoader, different captions for the same image appear in different
    batches across epochs.

    The GIT processor handles:
      - Image: resize + normalize to patch embeddings
      - Caption: tokenise to input_ids

    The model expects:
      pixel_values : (3, H, W)   float  — from processor
      input_ids    : (seq_len,)  long   — caption token ids
      labels       : (seq_len,)  long   — same as input_ids
                                          (model shifts internally for CLM)

    Padding positions in labels are set to -100 so they are excluded from
    the cross-entropy loss. The processor pads to MAX_CAPTION_LENGTH.

    Assumption: CAPTION_FIELD is always a list of exactly CAPTIONS_PER_IMAGE
    strings. We verified this with AnyModal/flickr30k (field: original_alt_text).
    """

    def __init__(self, hf_dataset, processor):
        self.processor = processor
        # Expand: (image, caption_0), (image, caption_1), ... per row
        self.pairs: list[tuple] = []
        for item in hf_dataset:
            img = item["image"].convert("RGB")
            for cap in item[CAPTION_FIELD][:CAPTIONS_PER_IMAGE]:
                self.pairs.append((img, cap))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image, caption = self.pairs[idx]

        # Processor encodes image + text together.
        # padding="max_length" ensures uniform sequence length for stacking.
        encoding = self.processor(
            images=image,
            text=caption,
            padding="max_length",
            truncation=True,
            max_length=MAX_CAPTION_LENGTH,
            return_tensors="pt",
        )

        pixel_values = encoding["pixel_values"].squeeze(0)  # (3, H, W)
        input_ids = encoding["input_ids"].squeeze(0)  # (seq_len,)
        attention_mask = encoding["attention_mask"].squeeze(0)  # (seq_len,)

        # Labels = input_ids with padding masked to -100
        # The model's forward() shifts labels by one internally (CLM convention).
        labels = input_ids.clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class Flickr30kEvalDataset:
    """
    Holds images and their 5 reference captions for BLEU evaluation.
    Not a torch Dataset — we iterate over it manually during generation.

      self.images     : list[PIL.Image]   length = N
      self.references : list[list[str]]   length = N, each sublist has 5 captions
    """

    def __init__(self, hf_dataset):
        self.images: list = []
        self.references: list[list[str]] = []
        for item in hf_dataset:
            self.images.append(item["image"].convert("RGB"))
            self.references.append(item[CAPTION_FIELD][:CAPTIONS_PER_IMAGE])


def collate_fn(batch: list[dict]) -> dict:
    """Stacks uniform-shape tensors; pixel_values may vary in H×W so we pad."""
    out = {}
    for k in batch[0]:
        tensors = [item[k] for item in batch]
        if k == "pixel_values":
            # Pad to max H and W in the batch (portrait vs landscape variation)
            max_h = max(t.shape[1] for t in tensors)
            max_w = max(t.shape[2] for t in tensors)
            import torch.nn.functional as F

            padded = [
                F.pad(t, (0, max_w - t.shape[2], 0, max_h - t.shape[1]))
                for t in tensors
            ]
            out[k] = torch.stack(padded)
        else:
            out[k] = torch.stack(tensors)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# BLEU EVALUATION
# ═══════════════════════════════════════════════════════════════════════════


@torch.no_grad()
def compute_bleu(
    model, processor, eval_data: Flickr30kEvalDataset, device, use_amp: bool, amp_dtype
) -> dict:
    """
    Generates captions for EVAL_GEN_SAMPLES images and computes corpus BLEU.

    BLEU scoring (sacrebleu):
      - Hypothesis  : one generated caption per image
      - References  : all 5 human captions per image
      - Corpus-level: computed over the full set (not averaged per-image)

    sacrebleu.corpus_bleu expects:
      hypotheses : list[str]         — one per image
      references : list[list[str]]   — outer list = reference index (0..4),
                                       inner list  = one ref per image
      This is the TRANSPOSED layout vs. our storage (which is per-image).

    BLEU-4 is the headline metric. BLEU-1 through BLEU-3 are also reported.

    Args:
        model      : GIT model in eval mode
        processor  : GITProcessor
        eval_data  : Flickr30kEvalDataset
        device     : torch.device
        use_amp    : whether to use autocast
        amp_dtype  : torch.bfloat16 / torch.float16

    Returns:
        dict with keys bleu1, bleu2, bleu3, bleu4 (all 0–100).
    """
    try:
        import sacrebleu
    except ImportError:
        print("  sacrebleu not installed — skipping BLEU. pip install sacrebleu")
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

    # sacrebleu expects references as list-of-lists transposed:
    # references[ref_idx][img_idx]
    refs_transposed = [
        [eval_data.references[img_idx][ref_idx] for img_idx in range(n)]
        for ref_idx in range(CAPTIONS_PER_IMAGE)
    ]

    bleu_scores = {
        f"bleu{n}": sacrebleu.metrics.BLEU(max_ngram_order=n).corpus_score(
            hypotheses, refs_transposed
        ).score
        for n in range(1, 5)
    }
    model.train()
    return bleu_scores


# ═══════════════════════════════════════════════════════════════════════════
# CALLBACKS
# ═══════════════════════════════════════════════════════════════════════════


class CaptionMetricsCallback(TrainerCallback):
    """
    Runs BLEU generation eval at the end of each epoch and collects
    training loss / step times from Trainer logs.
    """

    def __init__(
        self, model, processor, eval_data, device, use_amp, amp_dtype, profiler
    ):
        self.model = model
        self.processor = processor
        self.eval_data = eval_data
        self.device = device
        self.use_amp = use_amp
        self.amp_dtype = amp_dtype
        self.profiler = profiler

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
        print(f"\n  Computing BLEU on {EVAL_GEN_SAMPLES} val images…")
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
            f"  BLEU-1={scores['bleu1']:.1f}  BLEU-2={scores['bleu2']:.1f}"
            f"  BLEU-3={scores['bleu3']:.1f}  BLEU-4={scores['bleu4']:.1f}"
        )
        return control

    def on_step_end(self, args, state, control, **kwargs):
        self.profiler.on_optimizer_step()
        return control


# ═══════════════════════════════════════════════════════════════════════════
# OPTIMIZER FACTORY
# ═══════════════════════════════════════════════════════════════════════════


def build_optimizer(model, opt_name: str):
    if opt_name == "adamw":
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=ADAMW_LR,
            weight_decay=ADAMW_WEIGHT_DECAY,
        )
        return opt, {"lr": ADAMW_LR, "weight_decay": ADAMW_WEIGHT_DECAY}

    import torch.nn as nn

    from saber_optim_loader import load_saber_kfac

    SaberKFAC = load_saber_kfac()

    if opt_name == "saber":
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
            enable_diagnostics=True,
            diagnostics_interval=SABER_UPDATE_FREQ,
        )
        return opt, {
            "lr": SABER_LR,
            "damping": SABER_DAMPING,
            "update_freq": SABER_UPDATE_FREQ,
            "momentum": SABER_MOMENTUM,
            "weight_decay": SABER_WEIGHT_DECAY,
            "warmup_steps": SABER_WARMUP_STEPS,
            "enable_bose": SABER_ENABLE_BOSE,
            "max_full_factor_dim": SABER_MAX_FULL_FACTOR_DIM,
        }

    if opt_name == "kfac":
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
            enable_diagnostics=True,
            diagnostics_interval=KFAC_UPDATE_FREQ,
        )
        return opt, {
            "lr": KFAC_LR,
            "damping": KFAC_DAMPING,
            "update_freq": KFAC_UPDATE_FREQ,
            "momentum": KFAC_MOMENTUM,
            "weight_decay": KFAC_WEIGHT_DECAY,
            "warmup_steps": KFAC_WARMUP_STEPS,
            "enable_bose": False,
            "max_full_factor_dim": KFAC_MAX_FULL_FACTOR_DIM,
        }

    raise ValueError(f"Unknown optimizer: {opt_name}")


# ═══════════════════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════════════════


def run_training(
    model,
    processor,
    train_dataset,
    eval_data,
    optimizer,
    device,
    profiler,
    run_dir,
    opt_name,
) -> dict:
    """
    Trains the GIT captioning model via HF Trainer.

    Trainer handles: AMP, gradient accumulation, logging, LR scheduling.
    BLEU evaluation is done in CaptionMetricsCallback (not via
    Trainer's compute_metrics) because generation requires custom logic
    (batch image encoding + beam search) that doesn't fit the
    compute_metrics(EvalPrediction) signature cleanly.

    The LR scheduler is cosine with linear warmup (Trainer default when
    lr_scheduler_type="cosine"). For SABER, we pass lr_scheduler_type="constant"
    to let SABER's Saha warmup handle the ramp independently.
    """
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(MIXED_PRECISION)
    use_amp = amp_dtype is not None and device.type == "cuda"
    bf16 = MIXED_PRECISION == "bf16" and device.type == "cuda"
    fp16 = MIXED_PRECISION == "fp16" and device.type == "cuda"

    is_second_order = opt_name in {"saber", "kfac"}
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
            ADAMW_LR if opt_name == "adamw" else SABER_LR if opt_name == "saber" else KFAC_LR
        ),
        weight_decay=(
            ADAMW_WEIGHT_DECAY if opt_name == "adamw" else SABER_WEIGHT_DECAY if opt_name == "saber" else KFAC_WEIGHT_DECAY
        ),
        lr_scheduler_type=scheduler_type,
        warmup_steps=warmup_steps_count,
        logging_steps=LOG_INTERVAL,
        eval_strategy="no",  # BLEU eval handled in callback
        save_strategy="no",
        report_to="none",
        seed=SEED,
        bf16=bf16,
        fp16=fp16,
        dataloader_num_workers=NUM_WORKERS,
        dataloader_prefetch_factor=PREFETCH_FACTOR if NUM_WORKERS > 0 else None,
        dataloader_pin_memory=PIN_MEMORY and device.type == "cuda",
        dataloader_drop_last=True,
        gradient_checkpointing=False,  # GIT is small; not needed
        remove_unused_columns=False,  # we manage columns ourselves
    )

    metrics_cb = CaptionMetricsCallback(
        model, processor, eval_data, device, use_amp, amp_dtype, profiler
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

    # Attach profiler to whichever optimizer Trainer ends up using.
    # For AdamW, Trainer creates the optimizer lazily, so create it now before attaching.
    if not is_second_order and trainer.optimizer is None:
        trainer.create_optimizer()

    active_opt = optimizer if is_second_order else trainer.optimizer
    if active_opt is not None:
        profiler.attach_optimizer(active_opt)

    t0 = time.time()
    train_out = trainer.train()
    total_time = time.time() - t0

    cb = metrics_cb
    diag_summary = summarize_optimizer_diagnostics(active_opt)
    return {
        "train_losses": cb.train_losses,
        "step_times": cb.step_times,
        "bleu_scores": cb.bleu_scores,
        "total_time": total_time,
        "final_bleu4": cb.bleu_scores[-1]["bleu4"] if cb.bleu_scores else 0.0,
        "final_bleu1": cb.bleu_scores[-1]["bleu1"] if cb.bleu_scores else 0.0,
        "trainer_loss": getattr(train_out, "training_loss", None),
        "diagnostics_count": diag_summary["diagnostics_count"],
        "mean_kappa": diag_summary["mean_kappa"],
        "mean_k_star": diag_summary["mean_k_star"],
        "mean_log_det": diag_summary["mean_log_det"],
    }


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════


def main():
    args = parse_runtime_args_with_profiler("Flickr30k captioning")
    run_dir = prepare_run_dir("flickr_captioning")
    print(f"Run directory: {run_dir}")

    global SAVE_PLOT, SAVE_METRICS
    SAVE_PLOT = str(run_dir / "flickr_captioning.png")
    SAVE_METRICS = str(run_dir / "flickr_captioning_metrics.json")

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

    # ── Dataset ──────────────────────────────────────────────────────────────
    print(f"Loading {DATASET_NAME}…")
    raw_train = load_dataset(DATASET_NAME, split="train")
    raw_val = load_dataset(DATASET_NAME, split="validation")

    if MAX_TRAIN_SAMPLES is not None:
        raw_train = raw_train.select(range(min(MAX_TRAIN_SAMPLES, len(raw_train))))
    if MAX_VAL_SAMPLES is not None:
        raw_val = raw_val.select(range(min(MAX_VAL_SAMPLES, len(raw_val))))

    print(f"Train images: {len(raw_train):,}  Val images: {len(raw_val):,}")

    # ── Processor & model ────────────────────────────────────────────────────
    print(f"Loading {MODEL_CHECKPOINT}…")
    processor = AutoProcessor.from_pretrained(MODEL_CHECKPOINT)
    # Ensure pad token is set — GIT uses BOS as pad by default
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    # ── Build datasets ────────────────────────────────────────────────────────
    print("Building datasets…")
    train_dataset = Flickr30kCaptionDataset(raw_train, processor)
    eval_data = Flickr30kEvalDataset(raw_val)
    print(f"Train pairs: {len(train_dataset):,}  Val images: {len(eval_data.images):,}")

    # ── Run optimizers ────────────────────────────────────────────────────────
    results = {}
    for opt_name in OPTIMIZERS_TO_RUN:
        print(f"\n{'=' * 60}\n  Optimizer: {opt_name.upper()}\n{'=' * 60}")
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_CHECKPOINT,
            torch_dtype=torch.bfloat16 if MIXED_PRECISION == "bf16" else torch.float32,
        ).to(device)

        total = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {total:,}")

        optimizer, hp = build_optimizer(model, opt_name)
        print("  Hyperparams:")
        for k, v in sorted(hp.items()):
            print(f"    {k}: {v}")

        profile_this = args.enable_profiler and should_profile_optimizer(
            opt_name, args.profile_optimizer_names
        )
        profiler = create_profiler_session(
            enabled=profile_this,
            device=device,
            run_dir=run_dir,
            label=opt_name,
            config_path=args.profiler_config,
        )

        metrics = run_training(
            model,
            processor,
            train_dataset,
            eval_data,
            optimizer,
            device,
            profiler,
            run_dir,
            opt_name,
        )
        profiler.finalize()
        results[opt_name] = metrics

        print(
            f"\n[{opt_name}] BLEU-4={metrics['final_bleu4']:.1f}  "
            f"BLEU-1={metrics['final_bleu1']:.1f}  "
            f"Time={metrics['total_time']:.1f}s"
        )
        print(f"    {format_optimizer_diagnostics(metrics)}")

        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"  {'Opt':<10} {'BLEU-4':>8} {'BLEU-1':>8} {'Time':>10}")
    print(f"  {'-' * 10} {'-' * 8} {'-' * 8} {'-' * 10}")
    for name, m in results.items():
        print(
            f"  {name:<10} {m['final_bleu4']:>7.1f}% {m['final_bleu1']:>7.1f}% {m['total_time']:>9.1f}s"
        )
        print(f"    {format_optimizer_diagnostics(m)}")
    print(f"{'=' * 60}")

    # Plot: training loss (left) + BLEU-4 per epoch (right)
    # Reformat bleu_scores into a flat list for plot_two_panel_metrics
    for name in results:
        results[name]["val_bleu4"] = [s["bleu4"] for s in results[name]["bleu_scores"]]

    plot_two_panel_metrics(
        results,
        save_plot=SAVE_PLOT,
        suptitle="Flickr30k Image Captioning (GIT-base)",
        left_metric="train_losses",
        left_title="Training Loss (CLM)",
        left_xlabel="Log Step",
        left_ylabel="Cross-Entropy Loss",
        right_metric="val_bleu4",
        right_title="Validation BLEU-4",
        right_xlabel="Epoch",
        right_ylabel="BLEU-4 (%)",
        optimizer_colors=OPTIMIZER_COLORS,
    )

    with open(SAVE_METRICS, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Metrics saved → {SAVE_METRICS}")


if __name__ == "__main__":
    main()
