"""
Text-Image Retrieval: SigLIP on Flickr30k
=========================================
Fine-tunes SigLIP (google/siglip-base-patch16-224) on Flickr30k for
bidirectional image-text retrieval.

Unlike CLIP, SigLIP is trained with a sigmoid pairwise classification loss
rather than symmetric InfoNCE over the batch diagonal. This script is fully
standalone and keeps the training objective, feature extraction, and reporting
aligned with SigLIP's native setup.
"""

import argparse
import copy
import inspect
import json
import os
import time
from typing import Any, Optional, Union

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import SiglipModel, SiglipProcessor, Trainer, TrainingArguments

from profiler_toolbox import add_profiler_cli_args
from run_utils import prepare_run_dir
from saber_coverage import (
    audit_saber_coverage,
    format_saber_coverage,
    validate_saber_coverage,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SIGLIP_CHECKPOINT = "google/siglip-base-patch16-224"

DATASET_NAME = "AnyModal/flickr30k"
MAX_TRAIN_SAMPLES = 10000
MAX_VAL_SAMPLES = 200
CAPTIONS_PER_IMAGE = 5
CAPTION_FIELD = "original_alt_text"

EPOCHS = 3
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
MIXED_PRECISION = "bf16"
LOG_INTERVAL = 2

OPTIMIZERS_TO_RUN = ["adamw", "saber", "kfac", "ekfac", "shampoo"]

# AdamW baseline
ADAMW_LR = 3e-5
ADAMW_WEIGHT_DECAY = 0.01

# SigLIP-specific second-order defaults.
# These stay conservative because SigLIP is much larger than CLIP ViT-B/32
# and its native sigmoid objective tends to produce sharper logits.
SABER_LR = 3e-6
SABER_DAMPING = 2.3
SABER_UPDATE_FREQ = 50
SABER_MOMENTUM = 0.9
SABER_WEIGHT_DECAY = 0.01
# Full K-FAC (max_full_factor_dim=1024) is a much stronger preconditioner than diagonal.
# LR dropped from 1e-5 to 3e-6 to compensate; 1e-5 caused a 1pp regression vs diagonal mode.
SABER_WARMUP_STEPS = 500
# SigLIP hidden_size=768, so A-factors have dim 769 (with bias) and G-factors 768.
# max_full_factor_dim=512 fell below both, forcing ALL linear layers to diagonal K-FAC.
# Diagonal K-FAC ~= per-element scaling (RMSProp), not true Kronecker curvature.
# Raise to 1024 to enable full K-FAC for all 768-dim attention and embedding layers.
# (3072-dim MLP G-factors and 3073-dim A-factors remain diagonal - good trade-off.)
SABER_MAX_FULL_FACTOR_DIM = 1024
SABER_ENABLE_BOSE = True
# lp_tail must be > damping so BOSE assigns tail components SMALLER weights than head.
# With damping=2.3, max head weight ~= 1/2.3~=0.43; lp_tail=10.0 gives tail weight=0.10.
SABER_LP_TAIL = 10.0
# mass_target controls the head/tail split.  0.9 leaves ~10% as tail (k*~=N*0.9),
# making BOSE nearly equivalent to plain KFAC.  0.7 gives a more meaningful split.
SABER_MASS_TARGET = 0.7

KFAC_LR = 3e-6
KFAC_DAMPING = 2.3
KFAC_UPDATE_FREQ = 50
KFAC_MOMENTUM = 0.9
KFAC_WEIGHT_DECAY = 0.01
KFAC_WARMUP_STEPS = 500
KFAC_MAX_FULL_FACTOR_DIM = 1024

SHAMPOO_LR = 3e-6
SHAMPOO_MOMENTUM = 0.9
SHAMPOO_WEIGHT_DECAY = 0.01
SHAMPOO_UPDATE_FREQ = 50
SHAMPOO_EPSILON = 1e-4
SHAMPOO_MAX_FULL_FACTOR_DIM = 1024

EKFAC_LR = 3e-6
EKFAC_MOMENTUM = 0.9
EKFAC_WEIGHT_DECAY = 0.01
EKFAC_UPDATE_FREQ = 50
EKFAC_EPSILON = 1e-4
EKFAC_MAX_FULL_FACTOR_DIM = 1024

NUM_WORKERS = min(4, os.cpu_count() or 1)
PREFETCH_FACTOR = 2
PIN_MEMORY = True

SEED = 1
DEVICE = "auto"
SAVE_PLOT = "flickr_siglip_comparison.png"
SAVE_METRICS = "flickr_siglip_metrics.json"

OPTIMIZER_COLORS = {
    "adamw": "#3498DB",
    "kfac": "#F39C12",
    "saber": "#2ECC71",
    "ekfac": "#16A085",
    "shampoo": "#8E44AD",
}

SIGLIP_FALLBACK_NAME_TOKENS = (
    "logit_scale",
    "logit_bias",
    "class_embedding",
    "position_embedding",
    "probe",
)

# ---------------------------------------------------------------------------
# Grad norm + diagnostics helpers
# ---------------------------------------------------------------------------

def compute_grad_norm(model: nn.Module) -> float:
    total_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_sq += p.grad.detach().float().norm(2).item() ** 2
    return total_sq**0.5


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


# ---------------------------------------------------------------------------
# VRAM tracking helpers
# ---------------------------------------------------------------------------


def _bytes_to_mb(n_bytes: Optional[int]) -> Optional[float]:
    if n_bytes is None:
        return None
    return float(n_bytes) / (1024.0 ** 2)


def reset_vram_tracking(device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
        return "cuda"

    if device.type == "mps" and torch.backends.mps.is_available():
        return "mps"

    return "none"


def snapshot_vram_mb(device: torch.device, backend: str) -> dict:
    if backend == "cuda":
        return {
            "current_allocated_mb": _bytes_to_mb(torch.cuda.memory_allocated(device)),
            "current_reserved_mb": _bytes_to_mb(torch.cuda.memory_reserved(device)),
            "peak_allocated_mb": _bytes_to_mb(torch.cuda.max_memory_allocated(device)),
            "peak_reserved_mb": _bytes_to_mb(torch.cuda.max_memory_reserved(device)),
        }

    if backend == "mps":
        current_allocated = None
        driver_allocated = None
        if hasattr(torch.mps, "current_allocated_memory"):
            current_allocated = torch.mps.current_allocated_memory()
        if hasattr(torch.mps, "driver_allocated_memory"):
            driver_allocated = torch.mps.driver_allocated_memory()
        return {
            "current_allocated_mb": _bytes_to_mb(current_allocated),
            "current_reserved_mb": _bytes_to_mb(driver_allocated),
            "peak_allocated_mb": None,
            "peak_reserved_mb": None,
        }

    return {
        "current_allocated_mb": None,
        "current_reserved_mb": None,
        "peak_allocated_mb": None,
        "peak_reserved_mb": None,
    }


# ---------------------------------------------------------------------------
# Retrieval wrapper
# ---------------------------------------------------------------------------


class SiglipRetrievalWrapper:
    """
    Shared feature extraction and score helpers for SigLIP.

    In the local Transformers version used by this repo,
    `get_image_features()` / `get_text_features()` may return a
    BaseModelOutputWithPooling rather than the final embedding tensor.
    We unwrap `pooler_output` manually and normalize features to mirror
    the SigLIP forward pass.
    """

    def __init__(
        self, model: SiglipModel, processor: SiglipProcessor, device: torch.device
    ):
        self.model = model
        self.processor = processor
        self.device = device
        self.max_length = getattr(processor.tokenizer, "model_max_length", 64)

    @staticmethod
    def _unwrap_features(output) -> torch.Tensor:
        if isinstance(output, torch.Tensor):
            return output
        pooler_output = getattr(output, "pooler_output", None)
        if pooler_output is not None:
            return pooler_output
        if isinstance(output, tuple) and output:
            first = output[0]
            if isinstance(first, torch.Tensor):
                return first
        raise TypeError(f"Unsupported SigLIP feature output type: {type(output)!r}")

    def get_image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        output = self.model.get_image_features(pixel_values=pixel_values)
        feats = self._unwrap_features(output)
        return F.normalize(feats, dim=-1)

    def get_text_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        output = self.model.get_text_features(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        feats = self._unwrap_features(output)
        return F.normalize(feats, dim=-1)

    def score_matrix(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        image_embeds = self.get_image_features(pixel_values)
        text_embeds = self.get_text_features(input_ids, attention_mask)
        return self.score_from_features(image_embeds, text_embeds)

    def score_from_features(
        self,
        image_embeds: torch.Tensor,
        text_embeds: torch.Tensor,
    ) -> torch.Tensor:
        logits = torch.matmul(image_embeds, text_embeds.T)
        logits = logits * self.model.logit_scale.exp()
        logit_bias = getattr(self.model, "logit_bias", None)
        if logit_bias is not None:
            logits = logits + logit_bias
        return logits

    def encode_images(self, images) -> torch.Tensor:
        enc = self.processor(images=images, return_tensors="pt")
        return self.get_image_features(enc["pixel_values"].to(self.device))

    def encode_texts(self, texts) -> torch.Tensor:
        # SigLIP was trained with max-length padded text inputs.
        enc = self.processor(
            text=texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        return self.get_text_features(
            enc["input_ids"].to(self.device),
            attention_mask,
        )


# ---------------------------------------------------------------------------
# Dataset + collation
# ---------------------------------------------------------------------------


class Flickr30kSiglipDataset(Dataset):
    def __init__(self, hf_dataset, processor: SiglipProcessor):
        self.processor = processor
        self.max_length = getattr(processor.tokenizer, "model_max_length", 64)
        self.pairs: list[tuple] = []
        for item in hf_dataset:
            img = item["image"].convert("RGB")
            captions = item[CAPTION_FIELD]
            if isinstance(captions, str):
                captions = [captions]
            for cap in captions[:CAPTIONS_PER_IMAGE]:
                self.pairs.append((img, cap))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image, caption = self.pairs[idx]
        enc = self.processor(
            images=image,
            text=caption,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in enc.items()}


class Flickr30kEvalDataset:
    def __init__(self, hf_dataset):
        self.images: list = []
        self.captions: list[str] = []
        self.img2caps: dict[int, list[int]] = {}

        for item in hf_dataset:
            img_idx = len(self.images)
            self.images.append(item["image"].convert("RGB"))
            cap_indices = []
            captions = item[CAPTION_FIELD]
            if isinstance(captions, str):
                captions = [captions]
            for cap in captions[:CAPTIONS_PER_IMAGE]:
                cap_indices.append(len(self.captions))
                self.captions.append(cap)
            self.img2caps[img_idx] = cap_indices

    def n_images(self):
        return len(self.images)

    def n_captions(self):
        return len(self.captions)


def collate_fn_siglip(batch: list[dict]) -> dict:
    return {k: torch.stack([item[k] for item in batch]) for k in batch[0]}


# ---------------------------------------------------------------------------
# SigLIP loss + evaluation
# ---------------------------------------------------------------------------


def siglip_pairwise_loss(logits_per_text: torch.Tensor) -> torch.Tensor:
    """
    Native SigLIP image-text loss.

    Each text-image pair in the batch is treated as a binary classification
    target: diagonal entries are positives, off-diagonals are negatives.
    This matches the loss implemented in `transformers.SiglipModel.forward`.
    """
    eye = torch.eye(logits_per_text.size(0), device=logits_per_text.device)
    signs = -torch.ones_like(logits_per_text) + 2 * eye
    loglik = F.logsigmoid(signs * logits_per_text)
    return (-torch.sum(loglik, dim=-1)).mean()


@torch.no_grad()
def run_recall_eval(
    wrapper: SiglipRetrievalWrapper,
    eval_data: Flickr30kEvalDataset,
    device: torch.device,
    use_amp: bool,
    amp_dtype,
) -> dict:
    _ = device, use_amp, amp_dtype
    wrapper.model.eval()
    n_img = eval_data.n_images()
    n_cap = eval_data.n_captions()

    print(f"  Encoding {n_img} images...", flush=True)
    img_feats = torch.cat(
        [
            wrapper.encode_images(eval_data.images[s : s + EVAL_BATCH_SIZE])
            for s in range(0, n_img, EVAL_BATCH_SIZE)
        ]
    )

    print(f"  Encoding {n_cap} captions...", flush=True)
    txt_feats = torch.cat(
        [
            wrapper.encode_texts(eval_data.captions[s : s + EVAL_BATCH_SIZE])
            for s in range(0, n_cap, EVAL_BATCH_SIZE)
        ]
    )

    scores = wrapper.score_from_features(img_feats, txt_feats)

    ks = [1, 5, 10]
    i2t_hits = {k: 0 for k in ks}
    for img_idx in range(n_img):
        ranked = scores[img_idx].argsort(descending=True).tolist()
        correct = set(eval_data.img2caps[img_idx])
        for k in ks:
            if any(c in correct for c in ranked[:k]):
                i2t_hits[k] += 1

    t2i_hits = {k: 0 for k in ks}
    for cap_idx in range(n_cap):
        src_img = cap_idx // CAPTIONS_PER_IMAGE
        ranked = scores[:, cap_idx].argsort(descending=True).tolist()
        for k in ks:
            if src_img in ranked[:k]:
                t2i_hits[k] += 1

    wrapper.model.train()
    return {
        "eval_i2t_r1": 100.0 * i2t_hits[1] / n_img,
        "eval_i2t_r5": 100.0 * i2t_hits[5] / n_img,
        "eval_i2t_r10": 100.0 * i2t_hits[10] / n_img,
        "eval_t2i_r1": 100.0 * t2i_hits[1] / n_cap,
        "eval_t2i_r5": 100.0 * t2i_hits[5] / n_cap,
        "eval_t2i_r10": 100.0 * t2i_hits[10] / n_cap,
    }


# ---------------------------------------------------------------------------
# SABER coverage validation
# ---------------------------------------------------------------------------


def audit_saber_coverage_siglip(model: SiglipModel) -> dict:
    return audit_saber_coverage(
        model,
        fallback_name_tokens=SIGLIP_FALLBACK_NAME_TOKENS,
        include_mha=True,
    )


def validate_saber_coverage_siglip(model: SiglipModel) -> dict:
    return validate_saber_coverage(
        model,
        fallback_name_tokens=SIGLIP_FALLBACK_NAME_TOKENS,
        include_mha=True,
        label="SigLIP SABER-KFAC/KFAC comparison",
    )


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class SiglipTrainer(Trainer):
    def __init__(
        self,
        *args,
        wrapper: SiglipRetrievalWrapper,
        opt_name: str,
        use_amp: bool,
        amp_dtype,
        grad_norms: list,
        eval_data: Optional[Flickr30kEvalDataset] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.wrapper = wrapper
        if eval_data is None and isinstance(self.eval_dataset, Flickr30kEvalDataset):
            eval_data = self.eval_dataset
        self.eval_data = eval_data
        self.opt_name = opt_name
        self.use_amp = use_amp
        self.amp_dtype = amp_dtype
        self.grad_norms = grad_norms

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict,
        return_outputs: bool = False,
        num_items_in_batch: Optional[Union[torch.Tensor, int]] = None,
    ):
        _ = model, num_items_in_batch
        text_embeds = self.wrapper.get_text_features(
            inputs["input_ids"],
            inputs.get("attention_mask"),
        )
        image_embeds = self.wrapper.get_image_features(inputs["pixel_values"])
        logits_per_text = torch.matmul(text_embeds, image_embeds.T)
        logits_per_text = logits_per_text * self.wrapper.model.logit_scale.exp()
        logit_bias = getattr(self.wrapper.model, "logit_bias", None)
        if logit_bias is not None:
            logits_per_text = logits_per_text + logit_bias
        loss = siglip_pairwise_loss(logits_per_text)
        outputs = {"logits_per_text": logits_per_text, "logits_per_image": logits_per_text.T}
        return (loss, outputs) if return_outputs else loss

    def training_step(
        self,
        model: nn.Module,
        inputs: dict,
        num_items_in_batch: Optional[Any] = None,
    ) -> torch.Tensor:
        loss = super().training_step(model, inputs, num_items_in_batch)
        self.grad_norms.append(compute_grad_norm(self.wrapper.model))
        return loss

    def create_optimizer(self):
        if self.opt_name == "adamw":
            return super().create_optimizer()

        from saber_optim_loader import load_saber_kfac

        SaberKFAC = load_saber_kfac()

        if self.opt_name == "saber":
            validate_saber_coverage_siglip(self.model)
            self.optimizer = SaberKFAC(
                self.model,
                lr=SABER_LR,
                damping=SABER_DAMPING,
                lp_tail=SABER_LP_TAIL,
                mass_target=SABER_MASS_TARGET,
                update_freq=SABER_UPDATE_FREQ,
                momentum=SABER_MOMENTUM,
                weight_decay=SABER_WEIGHT_DECAY,
                warmup_steps=SABER_WARMUP_STEPS,
                enable_bose=SABER_ENABLE_BOSE,
                max_full_factor_dim=SABER_MAX_FULL_FACTOR_DIM,
                trainable_only=True,
                lora_only=False,
                enable_diagnostics=True,
                diagnostics_interval=SABER_UPDATE_FREQ,
            )
            return self.optimizer

        if self.opt_name == "kfac":
            validate_saber_coverage_siglip(self.model)
            self.optimizer = SaberKFAC(
                self.model,
                lr=KFAC_LR,
                damping=KFAC_DAMPING,
                update_freq=KFAC_UPDATE_FREQ,
                momentum=KFAC_MOMENTUM,
                weight_decay=KFAC_WEIGHT_DECAY,
                warmup_steps=KFAC_WARMUP_STEPS,
                enable_bose=False,
                max_full_factor_dim=KFAC_MAX_FULL_FACTOR_DIM,
                trainable_only=True,
                lora_only=False,
                enable_diagnostics=True,
                diagnostics_interval=KFAC_UPDATE_FREQ,
            )
            return self.optimizer

        if self.opt_name == "shampoo":
            from saber.shampoo import Shampoo

            self.optimizer = Shampoo(
                [p for p in self.model.parameters() if p.requires_grad],
                lr=SHAMPOO_LR,
                momentum=SHAMPOO_MOMENTUM,
                weight_decay=SHAMPOO_WEIGHT_DECAY,
                update_freq=SHAMPOO_UPDATE_FREQ,
                epsilon=SHAMPOO_EPSILON,
                max_full_factor_dim=SHAMPOO_MAX_FULL_FACTOR_DIM,
            )
            return self.optimizer

        if self.opt_name == "ekfac":
            from saber.ekfac import EKFAC

            self.optimizer = EKFAC(
                self.model,
                lr=EKFAC_LR,
                momentum=EKFAC_MOMENTUM,
                weight_decay=EKFAC_WEIGHT_DECAY,
                update_freq=EKFAC_UPDATE_FREQ,
                epsilon=EKFAC_EPSILON,
                max_full_factor_dim=EKFAC_MAX_FULL_FACTOR_DIM,
                trainable_only=True,
            )
            return self.optimizer

        raise ValueError(f"Unknown optimizer: {self.opt_name}")

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix: str = "eval",
    ) -> dict:
        _ = eval_dataset, ignore_keys, metric_key_prefix
        if self.eval_data is None:
            raise ValueError(
                "SiglipTrainer.evaluate requires eval_data (Flickr30kEvalDataset). "
                "Pass eval_data=... when constructing SiglipTrainer."
            )

        metrics = run_recall_eval(
            self.wrapper,
            self.eval_data,
            self.args.device,
            self.use_amp,
            self.amp_dtype,
        )
        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(
            self.args, self.state, self.control, metrics
        )
        return metrics


# ---------------------------------------------------------------------------
# Training args + plotting
# ---------------------------------------------------------------------------


def build_training_args(opt_name: str, run_dir: str) -> tuple[TrainingArguments, dict]:
    training_args_init_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_strategy_key = (
        "evaluation_strategy"
        if "evaluation_strategy" in training_args_init_params
        else "eval_strategy"
    )

    common = dict(
        output_dir=str(run_dir),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        dataloader_num_workers=NUM_WORKERS,
        dataloader_pin_memory=PIN_MEMORY,
        bf16=(MIXED_PRECISION == "bf16"),
        fp16=(MIXED_PRECISION == "fp16"),
        logging_strategy="steps",
        logging_steps=LOG_INTERVAL,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        label_names=[],
        max_grad_norm=0.0,
        seed=SEED,
    )
    common[eval_strategy_key] = "epoch"

    if opt_name == "adamw":
        args = TrainingArguments(
            learning_rate=ADAMW_LR,
            weight_decay=ADAMW_WEIGHT_DECAY,
            lr_scheduler_type="cosine",
            **common,
        )
        hp = {"lr": ADAMW_LR, "weight_decay": ADAMW_WEIGHT_DECAY}
    elif opt_name == "saber":
        args = TrainingArguments(
            learning_rate=SABER_LR,
            lr_scheduler_type="cosine",
            **common,
        )
        hp = {
            "lr": SABER_LR,
            "damping": SABER_DAMPING,
            "lp_tail": SABER_LP_TAIL,
            "mass_target": SABER_MASS_TARGET,
            "update_freq": SABER_UPDATE_FREQ,
            "momentum": SABER_MOMENTUM,
            "weight_decay": SABER_WEIGHT_DECAY,
            "warmup_steps": SABER_WARMUP_STEPS,
            "enable_bose": SABER_ENABLE_BOSE,
            "max_full_factor_dim": SABER_MAX_FULL_FACTOR_DIM,
        }
    elif opt_name == "kfac":
        args = TrainingArguments(
            learning_rate=KFAC_LR,
            lr_scheduler_type="cosine",
            **common,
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
    elif opt_name == "shampoo":
        args = TrainingArguments(
            learning_rate=SHAMPOO_LR,
            lr_scheduler_type="cosine",
            **common,
        )
        hp = {
            "lr": SHAMPOO_LR,
            "momentum": SHAMPOO_MOMENTUM,
            "weight_decay": SHAMPOO_WEIGHT_DECAY,
            "update_freq": SHAMPOO_UPDATE_FREQ,
            "epsilon": SHAMPOO_EPSILON,
            "max_full_factor_dim": SHAMPOO_MAX_FULL_FACTOR_DIM,
        }
    elif opt_name == "ekfac":
        args = TrainingArguments(
            learning_rate=EKFAC_LR,
            lr_scheduler_type="cosine",
            **common,
        )
        hp = {
            "lr": EKFAC_LR,
            "momentum": EKFAC_MOMENTUM,
            "weight_decay": EKFAC_WEIGHT_DECAY,
            "update_freq": EKFAC_UPDATE_FREQ,
            "epsilon": EKFAC_EPSILON,
            "max_full_factor_dim": EKFAC_MAX_FULL_FACTOR_DIM,
        }
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")

    return args, hp


def plot_results(all_results: dict, save_plot: str):
    fig, (ax_loss, ax_recall) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("white")

    for run_key, metrics in all_results.items():
        opt = run_key.split("_", 1)[1] if "_" in run_key else run_key
        color = OPTIMIZER_COLORS.get(opt, "#888888")
        label = run_key.upper().replace("_", " ")

        tl = metrics.get("train_losses", [])
        if tl:
            ax_loss.plot(
                range(1, len(tl) + 1), tl, color=color, linewidth=2.0, label=label
            )

        vm = metrics.get("val_metrics_per_epoch", [])
        if vm:
            epochs = range(1, len(vm) + 1)
            ax_recall.plot(
                epochs,
                [m["eval_i2t_r1"] for m in vm],
                color=color,
                linewidth=2.0,
                marker="o",
                label=f"{label} I->T",
            )
            ax_recall.plot(
                epochs,
                [m["eval_t2i_r1"] for m in vm],
                color=color,
                linewidth=2.0,
                marker="s",
                alpha=0.6,
                label=f"{label} T->I",
            )

    ax_loss.set_title("Training Loss (SigLIP Pairwise)")
    ax_loss.set_xlabel("Log Step")
    ax_loss.set_ylabel("Sigmoid Pairwise Loss")
    ax_recall.set_title("Validation Recall@1")
    ax_recall.set_xlabel("Epoch")
    ax_recall.set_ylabel("Recall (%)")

    for ax in (ax_loss, ax_recall):
        ax.grid(alpha=0.3)
        ax.minorticks_on()
        ax.grid(which="minor", alpha=0.15)
        if ax.lines:
            ax.legend(fontsize=8)

    fig.suptitle(
        "Flickr30k Retrieval: SigLIP x Optimizer Comparison",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(save_plot, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nPlot saved -> {save_plot}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_runtime_args():
    parser = argparse.ArgumentParser(
        description="Flickr30k SigLIP retrieval fine-tuning (HF Trainer)"
    )
    add_profiler_cli_args(parser)
    return parser.parse_args()


def main():
    args = parse_runtime_args()
    _ = args
    run_dir = prepare_run_dir("flickr_siglip_trainer")
    print(f"Run directory: {run_dir}")

    save_plot = str(run_dir / "flickr_siglip_comparison.png")
    save_metrics = str(run_dir / "flickr_siglip_metrics.json")

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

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

    print(f"Train: {len(raw_train):,} images  |  Val: {len(raw_val):,} images")

    print(f"Loading {SIGLIP_CHECKPOINT}...")
    processor = SiglipProcessor.from_pretrained(SIGLIP_CHECKPOINT)
    base_model = SiglipModel.from_pretrained(SIGLIP_CHECKPOINT).to(device)
    total = sum(p.numel() for p in base_model.parameters())
    trainable = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
    print(f"Parameters: {total:,} total, {trainable:,} trainable")

    train_dataset = Flickr30kSiglipDataset(raw_train, processor)
    eval_data = Flickr30kEvalDataset(raw_val)
    print(f"Train pairs: {len(train_dataset):,}")

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(MIXED_PRECISION)
    use_amp = amp_dtype is not None and device.type == "cuda"

    all_results = {}

    for opt_name in OPTIMIZERS_TO_RUN:
        run_key = f"siglip_{opt_name}"
        print(f"\n{'=' * 60}")
        print(f"  Run: {run_key.upper()}")
        print(f"{'=' * 60}")

        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

        model = copy.deepcopy(base_model)
        wrapper = SiglipRetrievalWrapper(model, processor, device)
        coverage_summary = audit_saber_coverage_siglip(model)

        training_args, hp = build_training_args(opt_name, run_dir / run_key)
        print("  Hyperparams:")
        for k, v in sorted(hp.items()):
            print(f"    {k}: {v}")
        print(f"    {format_saber_coverage(coverage_summary)}")

        grad_norms: list[float] = []

        trainer = SiglipTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_data,
            data_collator=collate_fn_siglip,
            wrapper=wrapper,
            eval_data=eval_data,
            opt_name=opt_name,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            grad_norms=grad_norms,
        )

        vram_backend = reset_vram_tracking(device)
        vram_start = snapshot_vram_mb(device, vram_backend)

        start = time.time()
        trainer.train()
        total_time = time.time() - start

        final_metrics = trainer.evaluate()
        vram_end = snapshot_vram_mb(device, vram_backend)
        peak_vram_mb = vram_end.get("peak_allocated_mb")
        if peak_vram_mb is None:
            peak_vram_mb = vram_end.get("current_allocated_mb")

        diag_summary = summarize_optimizer_diagnostics(trainer.optimizer)
        vram_suffix = (
            f"  Peak VRAM {peak_vram_mb:.1f} MB" if peak_vram_mb is not None else ""
        )

        print(
            f"\n[{run_key}] "
            f"I2T R@1 {final_metrics['eval_i2t_r1']:.1f}%  "
            f"T2I R@1 {final_metrics['eval_t2i_r1']:.1f}%  "
            f"Time {total_time:.1f}s{vram_suffix}"
        )
        print(f"    {format_optimizer_diagnostics(diag_summary)}")
        print(f"    {format_saber_coverage(coverage_summary)}")

        train_losses = [
            entry["loss"] for entry in trainer.state.log_history if "loss" in entry
        ]

        all_results[run_key] = {
            "train_losses": train_losses,
            "grad_norms": grad_norms,
            "val_metrics_per_epoch": [final_metrics],
            "total_time": total_time,
            "vram_backend": vram_backend,
            "vram_start_mb": vram_start,
            "vram_end_mb": vram_end,
            "peak_vram_mb": peak_vram_mb,
            "diagnostics_count": diag_summary["diagnostics_count"],
            "mean_kappa": diag_summary["mean_kappa"],
            "mean_k_star": diag_summary["mean_k_star"],
            "mean_log_det": diag_summary["mean_log_det"],
            "coverage": coverage_summary,
            **{f"final_{k[len('eval_'): ]}": v for k, v in final_metrics.items()},
        }

        del model, wrapper, trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n{'=' * 70}")
    print(
        f"  {'Run':<20} {'I2T R@1':>10} {'T2I R@1':>10} {'I2T R@10':>10} {'Time':>10}"
    )
    print(f"  {'-' * 20} {'-' * 10} {'-' * 10} {'-' * 10} {'-' * 10}")
    for key, m in all_results.items():
        print(
            f"  {key:<20} "
            f"{m.get('final_i2t_r1', 0):>9.1f}%  "
            f"{m.get('final_t2i_r1', 0):>9.1f}%  "
            f"{m.get('final_i2t_r10', 0):>9.1f}%  "
            f"{m['total_time']:>9.1f}s"
        )
        if m.get("peak_vram_mb") is not None:
            print(
                f"    Peak VRAM: {m['peak_vram_mb']:.1f} MB ({m.get('vram_backend', 'gpu')})"
            )
        print(f"    {format_optimizer_diagnostics(m)}")
        print(f"    {format_saber_coverage(m['coverage'])}")
    print(f"{'=' * 70}")

    plot_results(all_results, save_plot)

    with open(save_metrics, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"Metrics saved -> {save_metrics}")


if __name__ == "__main__":
    main()
