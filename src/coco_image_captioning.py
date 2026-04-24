"""
COCO 2014 Image Captioning: PaliGemma + LoRA
============================================
Fine-tunes PaliGemma-3B on COCO 2014 (Karpathy splits) for image captioning,
using the same optimizer comparison framework as train_vqa_model.py.

Dataset: HuggingFaceM4/COCO  (config: 2014_captions, trust_remote_code=True)
  Fields used:
    "image"         -> PIL Image
    "sentences_raw" -> list[str] of up to 5 reference captions per image
  Training: each image expands to up to CAPTIONS_PER_IMAGE (image, caption) pairs.
  Eval: BLEU-1/4 against all 5 references per image (requires sacrebleu).

Model: google/paligemma-3b-mix-224 with LoRA adapters.
Caption format: "<image> caption en\\n{caption}"
Labels: prefix tokens up to and including \\n are masked (-100).
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    PaliGemmaForConditionalGeneration,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from profiler_toolbox import create_profiler_session, should_profile_optimizer
from run_utils import prepare_run_dir
from saber_coverage import (
    audit_saber_coverage,
    format_saber_coverage,
    validate_saber_coverage,
)
from saber_optim_loader import load_saber_kfac
from train_script_utils import parse_runtime_args_with_profiler, plot_two_panel_metrics

SaberKFAC = load_saber_kfac()


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

OPTIMIZERS_TO_RUN = ["adamw", "saber", "kfac", "ekfac", "shampoo"]

MODEL_NAME = "google/paligemma-3b-mix-224"
DATASET_NAME = "HuggingFaceM4/COCO"
DATASET_CONFIG = "2014_captions"

MAX_TRAIN_SAMPLES = 100  # number of images (each yields up to CAPTIONS_PER_IMAGE pairs)
MAX_VAL_SAMPLES = 1000  # number of images for BLEU eval
MAX_LENGTH = 512  # 256 image tokens + prefix + caption headroom
CAPTIONS_PER_IMAGE = 5  # reference captions used per image during training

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

EVAL_GEN_SAMPLES = 200
MAX_NEW_TOKENS = 40
NUM_BEAMS = 3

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

_KARPATHY_URL = (
    "https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip"
)
_COCO_TRAIN_IMG_URL = "http://images.cocodataset.org/train2014/{filename}"
_COCO_VAL_IMG_URL = "http://images.cocodataset.org/val2014/{filename}"
_CACHE_DIR = Path.home() / ".cache" / "coco_karpathy"

_SPLIT_KEYS = {
    "train": {"train", "restval"},
    "validation": {"val"},
    "test": {"test"},
}


def _ensure_karpathy_annotations() -> dict:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    json_path = _CACHE_DIR / "dataset_coco.json"
    if not json_path.exists():
        zip_path = _CACHE_DIR / "caption_datasets.zip"
        print("  Downloading Karpathy caption annotations (~30 MB)...")
        urllib.request.urlretrieve(_KARPATHY_URL, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extract("dataset_coco.json", _CACHE_DIR)
        zip_path.unlink()
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


def load_coco_split(split: str, max_samples: Optional[int]) -> list[dict]:
    """
    Returns a list of dicts with keys:
      image          : PIL.Image (RGB)
      sentences_raw  : list[str]  (up to 5 reference captions)
      cocoid         : int
    Images are lazily downloaded from COCO servers and cached locally.
    """
    valid_splits = _SPLIT_KEYS[split]
    annotations = _ensure_karpathy_annotations()

    img_dir = _CACHE_DIR / "images"
    img_dir.mkdir(exist_ok=True)

    records = []
    for meta in annotations["images"]:
        if meta["split"] not in valid_splits:
            continue
        records.append(meta)
        if max_samples is not None and len(records) >= max_samples:
            break

    results = []
    for i, meta in enumerate(records):
        filename = meta["filename"]
        img_path = img_dir / filename
        if not img_path.exists():
            url_template = (
                _COCO_VAL_IMG_URL if "val2014" in filename else _COCO_TRAIN_IMG_URL
            )
            url = url_template.format(filename=filename)
            try:
                urllib.request.urlretrieve(url, img_path)
            except Exception as exc:
                print(f"  Warning: failed to download {filename}: {exc}")
                continue
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as exc:
            print(f"  Warning: failed to open {img_path}: {exc}")
            continue
        results.append(
            {
                "image": img,
                "sentences_raw": [s["raw"] for s in meta["sentences"]],
                "cocoid": meta["cocoid"],
            }
        )
        if (i + 1) % 20 == 0 or i + 1 == len(records):
            print(f"  Loaded {len(results)}/{len(records)} images", end="\r")

    print()
    return results


class COCOCaptionDataset(Dataset):
    """Expands each COCO image into up to CAPTIONS_PER_IMAGE (image, caption) pairs."""

    def __init__(self, hf_data, processor):
        self.processor = processor
        self.pairs: list[tuple[Image.Image, str]] = []
        for item in hf_data:
            img = item["image"]
            if not isinstance(img, Image.Image):
                img = Image.fromarray(img).convert("RGB")
            for cap in item["sentences_raw"][:CAPTIONS_PER_IMAGE]:
                self.pairs.append((img, cap.strip()))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image, caption = self.pairs[idx]
        # Pass text as prefix and caption as suffix so the processor correctly:
        # - masks prefix tokens in labels (-100)
        # - sets token_type_ids (required by PaliGemma during training)
        # - generates positive labels only for the caption tokens
        batch = self.processor(
            text="<image> caption en",
            suffix=caption,
            images=image,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
        )
        return {
            "pixel_values": batch["pixel_values"].squeeze(0),
            "input_ids": batch["input_ids"].squeeze(0),
            "attention_mask": batch["attention_mask"].squeeze(0),
            "token_type_ids": batch["token_type_ids"].squeeze(0),
            "labels": batch["labels"].squeeze(0),
        }


class COCOEvalData:
    """Holds images + all reference captions for BLEU evaluation."""

    def __init__(self, hf_data):
        self.images: list[Image.Image] = []
        self.references: list[list[str]] = []
        for item in hf_data:
            img = item["image"]
            if not isinstance(img, Image.Image):
                img = Image.fromarray(img).convert("RGB")
            self.images.append(img)
            self.references.append([c.strip() for c in item["sentences_raw"]])


def collate_fn(batch: list[dict]) -> dict:
    return {key: torch.stack([item[key] for item in batch]) for key in batch[0]}


# -----------------------------------------------------------------------------
# Model helpers
# -----------------------------------------------------------------------------


def build_lora_model():
    use_bf16 = BF16 and torch.cuda.is_available()
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float32,
        device_map="auto",
    )
    for param in model.model.vision_tower.parameters():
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


def audit_saber_coverage_coco(model) -> dict:
    return audit_saber_coverage(model)


def validate_saber_coverage_coco(model) -> dict:
    return validate_saber_coverage(
        model,
        label="PaliGemma COCO Captioning SABER-KFAC/KFAC comparison",
    )


# -----------------------------------------------------------------------------
# Optimizer / diagnostics helpers (shared pattern)
# -----------------------------------------------------------------------------


def _mean_or_none(values):
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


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
    n = int(diag_summary.get("diagnostics_count") or 0)
    if n <= 0:
        return "Diagnostics: n/a"
    kappa = diag_summary.get("mean_kappa")
    k_star = diag_summary.get("mean_k_star")
    log_det = diag_summary.get("mean_log_det")
    kappa_str = f"{kappa:.4g}" if kappa is not None else "n/a"
    k_star_str = f"{k_star:.3f}" if k_star is not None else "n/a"
    log_det_str = f"{log_det:.4g}" if log_det is not None else "n/a"
    return (
        f"Diagnostics ({n}): "
        f"kappa={kappa_str} | k*={k_star_str} | log_det={log_det_str}"
    )


def build_optimizer(model, opt_name: str):
    coverage_summary = audit_saber_coverage_coco(model)

    if opt_name == "adamw":
        hp = {
            "lr": ADAMW_LR,
            "weight_decay": ADAMW_WEIGHT_DECAY,
            "warmup_ratio": ADAMW_WARMUP_RATIO,
        }
        return None, hp, coverage_summary

    if opt_name == "saber":
        coverage_summary = validate_saber_coverage_coco(model)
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
        return (
            opt,
            {
                "lr": SABER_LR,
                "damping": SABER_DAMPING,
                "update_freq": SABER_UPDATE_FREQ,
                "momentum": SABER_MOMENTUM,
                "weight_decay": SABER_WEIGHT_DECAY,
                "warmup_steps": SABER_WARMUP_STEPS,
                "enable_bose": SABER_ENABLE_BOSE,
                "max_full_factor_dim": SABER_MAX_FULL_FACTOR_DIM,
            },
            coverage_summary,
        )

    if opt_name == "kfac":
        coverage_summary = validate_saber_coverage_coco(model)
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
        return (
            opt,
            {
                "lr": EKFAC_LR,
                "momentum": EKFAC_MOMENTUM,
                "weight_decay": EKFAC_WEIGHT_DECAY,
                "update_freq": EKFAC_UPDATE_FREQ,
                "epsilon": EKFAC_EPSILON,
                "max_full_factor_dim": EKFAC_MAX_FULL_FACTOR_DIM,
            },
            coverage_summary,
        )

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


def build_training_args(opt_name: str, output_dir: str) -> TrainingArguments:
    is_second_order = opt_name in {"saber", "kfac", "ekfac", "shampoo"}
    use_bf16 = BF16 and torch.cuda.is_available()
    lr_map = {
        "adamw": ADAMW_LR,
        "saber": SABER_LR,
        "kfac": KFAC_LR,
        "ekfac": EKFAC_LR,
        "shampoo": SHAMPOO_LR,
    }
    wd_map = {
        "adamw": ADAMW_WEIGHT_DECAY,
        "saber": SABER_WEIGHT_DECAY,
        "kfac": KFAC_WEIGHT_DECAY,
        "ekfac": EKFAC_WEIGHT_DECAY,
        "shampoo": SHAMPOO_WEIGHT_DECAY,
    }
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=lr_map[opt_name],
        weight_decay=wd_map[opt_name],
        warmup_ratio=0.0 if is_second_order else ADAMW_WARMUP_RATIO,
        lr_scheduler_type="constant" if is_second_order else "cosine",
        bf16=use_bf16,
        max_grad_norm=MAX_GRAD_NORM if opt_name == "adamw" else 0.0,
        eval_strategy="no",
        save_strategy="no",
        logging_steps=LOG_INTERVAL,
        seed=SEED,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=NUM_WORKERS,
        dataloader_prefetch_factor=PREFETCH_FACTOR if NUM_WORKERS > 0 else None,
        dataloader_pin_memory=PIN_MEMORY and torch.cuda.is_available(),
        dataloader_drop_last=True,
    )


# -----------------------------------------------------------------------------
# BLEU evaluation
# -----------------------------------------------------------------------------


@torch.no_grad()
def compute_bleu(model, processor, eval_data: COCOEvalData, device) -> dict:
    try:
        import sacrebleu
    except ImportError:
        print("  sacrebleu not installed -> skipping BLEU. pip install sacrebleu")
        return {"bleu1": 0.0, "bleu2": 0.0, "bleu3": 0.0, "bleu4": 0.0}

    use_bf16 = BF16 and device.type == "cuda"
    model.eval()
    n = min(EVAL_GEN_SAMPLES, len(eval_data.images))
    hypotheses: list[str] = []

    for i in range(n):
        enc = processor(images=eval_data.images[i], return_tensors="pt").to(device)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
        ):
            out_ids = model.generate(
                **enc,
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=NUM_BEAMS,
                no_repeat_ngram_size=2,
                length_penalty=0.8,
                early_stopping=True,
            )
        hypotheses.append(processor.decode(out_ids[0], skip_special_tokens=True))

    n_refs = max(len(r) for r in eval_data.references[:n])
    refs_transposed = [
        [
            eval_data.references[i][r] if r < len(eval_data.references[i]) else ""
            for i in range(n)
        ]
        for r in range(n_refs)
    ]

    bleu_scores = {
        f"bleu{k}": sacrebleu.metrics.BLEU(max_ngram_order=k)
        .corpus_score(hypotheses, refs_transposed)
        .score
        for k in range(1, 5)
    }
    model.train()
    return bleu_scores


# -----------------------------------------------------------------------------
# Trainer callbacks
# -----------------------------------------------------------------------------


class ProfilerStepCallback(TrainerCallback):
    def __init__(self, profiler):
        self.profiler = profiler

    def on_step_end(self, args, state, control, **kwargs):
        self.profiler.on_optimizer_step()
        return control


class CaptionMetricsCallback(TrainerCallback):
    def __init__(self, model, processor, eval_data: COCOEvalData, device, profiler):
        self.model = model
        self.processor = processor
        self.eval_data = eval_data
        self.device = device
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
        print(
            f"\n  Computing BLEU on {min(EVAL_GEN_SAMPLES, len(self.eval_data.images))} val images..."
        )
        scores = compute_bleu(self.model, self.processor, self.eval_data, self.device)
        self.bleu_scores.append(scores)
        print(
            f"  BLEU-1={scores['bleu1']:.1f}  BLEU-2={scores['bleu2']:.1f} "
            f"BLEU-3={scores['bleu3']:.1f}  BLEU-4={scores['bleu4']:.1f}"
        )
        return control

    def on_step_end(self, args, state, control, **kwargs):
        self.profiler.on_optimizer_step()
        return control


# -----------------------------------------------------------------------------
# VRAM helpers
# -----------------------------------------------------------------------------


def reset_vram_tracking() -> str:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        return "cuda"
    return "none"


def peak_vram_mb(backend: str) -> Optional[float]:
    if backend != "cuda":
        return None
    return float(torch.cuda.max_memory_allocated()) / (1024.0**2)


# -----------------------------------------------------------------------------
# Training loop
# -----------------------------------------------------------------------------


def run_training(
    *,
    model,
    processor,
    optimizer,
    opt_name: str,
    train_dataset: COCOCaptionDataset,
    eval_data: COCOEvalData,
    device,
    profiler,
    run_dir,
) -> dict:
    training_args = build_training_args(opt_name, str(run_dir / f"trainer_{opt_name}"))
    is_second_order = opt_name in {"saber", "kfac", "ekfac", "shampoo"}
    optimizers = (optimizer, None) if is_second_order else (None, None)
    if not is_second_order:
        training_args.optim = "adamw_torch"

    metrics_cb = CaptionMetricsCallback(model, processor, eval_data, device, profiler)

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
    if active_opt is not None:
        profiler.attach_optimizer(active_opt)

    vram_backend = reset_vram_tracking()
    t0 = time.time()
    train_out = trainer.train()
    total_time = time.time() - t0

    diag_summary = summarize_optimizer_diagnostics(active_opt)
    final_bleu = metrics_cb.bleu_scores[-1] if metrics_cb.bleu_scores else {}
    return {
        "train_losses": metrics_cb.train_losses,
        "step_times": metrics_cb.step_times,
        "bleu_scores": metrics_cb.bleu_scores,
        "val_bleu4": [s["bleu4"] for s in metrics_cb.bleu_scores],
        "train_loss": getattr(train_out, "training_loss", None),
        "final_bleu1": final_bleu.get("bleu1", 0.0),
        "final_bleu4": final_bleu.get("bleu4", 0.0),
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
    args = parse_runtime_args_with_profiler("COCO 2014 image captioning with PaliGemma")
    run_dir = prepare_run_dir("coco_captioning")
    print(f"Run directory: {run_dir}")

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading {DATASET_NAME} ({DATASET_CONFIG})...")
    raw_train = load_coco_split("train", MAX_TRAIN_SAMPLES)
    raw_val = load_coco_split("validation", MAX_VAL_SAMPLES)
    print(f"Train images: {len(raw_train):,}  Val images: {len(raw_val):,}")

    print(f"Loading processor from {MODEL_NAME}...")
    processor = AutoProcessor.from_pretrained(MODEL_NAME)

    print("Building datasets...")
    train_dataset = COCOCaptionDataset(raw_train, processor)
    eval_data = COCOEvalData(raw_val)
    print(f"Train pairs: {len(train_dataset):,}  Val images: {len(eval_data.images):,}")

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
            device=device,
            run_dir=run_dir,
            label=opt_name,
            config_path=args.profiler_config,
        )

        metrics = run_training(
            model=model,
            processor=processor,
            optimizer=optimizer,
            opt_name=opt_name,
            train_dataset=train_dataset,
            eval_data=eval_data,
            device=device,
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
        train_loss_str = (
            f"{metrics['train_loss']:.4f}"
            if metrics["train_loss"] is not None
            else "n/a"
        )
        print(
            f"\n[{opt_name}] TrainLoss {train_loss_str} | "
            f"BLEU-4={metrics['final_bleu4']:.1f} | "
            f"BLEU-1={metrics['final_bleu1']:.1f} | "
            f"Time {metrics['total_time']:.1f}s{vram_suffix}"
        )
        print(f"    {format_optimizer_diagnostics(metrics)}")
        print(f"    {format_saber_coverage(coverage_summary)}")

        del model
        if optimizer is not None:
            del optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n{'=' * 70}")
    print(f"  {'Opt':<10} {'TrainLoss':>10} {'BLEU-4':>8} {'BLEU-1':>8} {'Time':>10}")
    print(f"  {'-' * 10} {'-' * 10} {'-' * 8} {'-' * 8} {'-' * 10}")
    for name, metrics in results.items():
        train_loss = metrics["train_loss"]
        tl_str = f"{train_loss:>9.4f}" if train_loss is not None else f"{'n/a':>10}"
        print(
            f"  {name:<10} {tl_str} {metrics['final_bleu4']:>7.1f}% {metrics['final_bleu1']:>7.1f}% "
            f"{metrics['total_time']:>9.1f}s"
        )
        if metrics["peak_vram_mb"] is not None:
            print(f"    Peak VRAM: {metrics['peak_vram_mb']:.1f} MB")
        print(f"    {format_optimizer_diagnostics(metrics)}")
        print(f"    {format_saber_coverage(metrics['coverage'])}")
    print(f"{'=' * 70}")

    plot_path = run_dir / "coco_captioning_optimizer_comparison.png"
    plot_two_panel_metrics(
        results,
        save_plot=str(plot_path),
        suptitle="COCO 2014 Captioning: PaliGemma Optimizer Comparison",
        left_metric="train_losses",
        left_title="Training Loss",
        left_xlabel="Log step index",
        left_ylabel="Cross-Entropy Loss",
        right_metric="val_bleu4",
        right_title="Validation BLEU-4",
        right_xlabel="Epoch",
        right_ylabel="BLEU-4 (%)",
        optimizer_colors=OPTIMIZER_COLORS,
    )

    metrics_path = run_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Metrics saved -> {metrics_path}")


if __name__ == "__main__":
    main()
