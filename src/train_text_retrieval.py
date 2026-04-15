﻿"""
Text-Image Retrieval: CLIP on Flickr30k  â€”  HuggingFace Trainer API
=====================================================================
Fine-tunes CLIP (openai/clip-vit-base-patch32) on Flickr30k for bidirectional
image-text retrieval using in-batch contrastive (InfoNCE) learning.

How the Trainer API is used here
---------------------------------
The HF Trainer handles: gradient accumulation, mixed precision (bf16/fp16),
logging, checkpointing, and the train/eval loop. We customise three hooks:

  1. CLIPTrainer.compute_loss(model, inputs, return_outputs, num_items_in_batch)
       Called by Trainer on every forward pass. We ignore `model(**inputs)`
       (Trainer's default) and instead call our score_matrix() + InfoNCE loss.
       The `model` argument is the raw CLIPModel; we hold a CLIPRetrievalWrapper
       reference on self to reuse the feature extraction logic.

  2. CLIPTrainer.create_optimizer()
       Called once before training starts. For "adamw" we call super() which
       builds Trainer's default AdamW from TrainingArguments. For "saber" we
       build SaberKFAC ourselves and assign it to self.optimizer. Trainer then
       uses whatever is in self.optimizer from this point on.
       Note: we pass lr_scheduler_type="constant" in TrainingArguments so
       Trainer creates a no-op scheduler â€” SABER handles its own warmup
       internally via SahaScheduler.

  3. CLIPTrainer.evaluate(eval_dataset, ignore_keys, metric_key_prefix)
       Trainer's default evaluate() calls predict() which expects logit outputs
       compatible with compute_metrics(EvalPrediction). Our Recall@K eval needs
       the full image+caption corpus and a score matrix, which doesn't fit that
       model. We override evaluate() entirely and run our own dual-encoder eval,
       returning {"eval_i2t_r1": ..., "eval_t2i_r1": ..., ...} â€” Trainer
       requires the "eval_" prefix on all returned metric keys.

Architecture overview
---------------------
CLIP is a dual-encoder:
  image_feats = L2_norm(vision_encoder(pixel_values) -> project)  # (N, D)
  text_feats  = L2_norm(text_encoder(input_ids)      -> project)  # (N, D)
  scores[i,j] = dot(img_i, txt_j) * exp(logit_scale)              # (N, N)
Loss: symmetric InfoNCE on the diagonal of the score matrix.

CLIP text pooling:
  CLIP pools at the [EOS] token (argmax of input_ids), not the last position.
  When padded to max_length=77, [:, -1, :] gives a padding embedding â€” wrong.
  pooler_output handles this correctly; our fallback mirrors the argmax logic.

logit_scale clamping:
  exp(logit_scale) is clamped to [1, 100] (i.e. logit_scale in [0, 4.6052])
  matching the original CLIP training setup to prevent temperature blow-up.

SABER-KFAC compatibility:
  CLIP uses nn.Linear, nn.LayerNorm, nn.Embedding, nn.Conv2d â€” all natively
  handled by SaberKFAC. Params outside the registry (class_embedding,
  logit_scale) fall through to the vanilla SGD momentum fallback in step().

Dataset: AnyModal/flickr30k
Requires: torch, transformers, datasets, Pillow, matplotlib
    pip install transformers datasets Pillow matplotlib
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
from torch.utils.data import DataLoader, Dataset
from transformers import (
    CLIPModel,
    CLIPProcessor,
    Trainer,
    TrainingArguments,
)

from profiler_toolbox import (
    add_profiler_cli_args,
    create_profiler_session,
    should_profile_optimizer,
)
from run_utils import prepare_run_dir

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CLIP_CHECKPOINT = "openai/clip-vit-base-patch32"

DATASET_NAME = "AnyModal/flickr30k"
MAX_TRAIN_SAMPLES = 1000      # Keep small for fast iteration
MAX_VAL_SAMPLES = 200
CAPTIONS_PER_IMAGE = 5
CAPTION_FIELD = "original_alt_text"

EPOCHS = 1
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
MIXED_PRECISION = "bf16"
LOG_INTERVAL = 2

OPTIMIZERS_TO_RUN = ["adamw", "saber", "kfac"]

# AdamW baseline
ADAMW_LR = 3e-5
ADAMW_WEIGHT_DECAY = 0.01

# SABER — optimized for contrastive learning
SABER_LR = 2e-5              # Match AdamW (lower damping compensates)
SABER_DAMPING = 0.2         # ↓ 10x from 0.1 (CRITICAL FIX)
SABER_UPDATE_FREQ = 50      # ↑ from 50 (more stable with low damping)
SABER_MOMENTUM = 0.9
SABER_WEIGHT_DECAY = 0.01
SABER_WARMUP_STEPS = 100      # ~30% of 31 steps/epoch
SABER_MAX_FULL_FACTOR_DIM = 512  # ↑ from 512 (let large layers use full rank)
SABER_ENABLE_BOSE = True

# KFAC baseline
KFAC_LR = 2e-5
KFAC_DAMPING = 0.2         # ↓ 20x from 0.1 (even lower without Bose)
KFAC_UPDATE_FREQ = 50
KFAC_MOMENTUM = 0.9
KFAC_WEIGHT_DECAY = 0.01
KFAC_WARMUP_STEPS = 100
KFAC_MAX_FULL_FACTOR_DIM = 512

NUM_WORKERS = min(4, os.cpu_count() or 1)
PREFETCH_FACTOR = 2
PIN_MEMORY = True

SEED = 1
DEVICE = "auto"
SAVE_PLOT = "flickr_clip_comparison.png"
SAVE_METRICS = "flickr_clip_metrics.json"

OPTIMIZER_COLORS = {
    "adamw": "#3498DB",
    "kfac": "#F39C12",
    "saber": "#2ECC71",
}


# ---------------------------------------------------------------------------
# Grad norm utility
# ---------------------------------------------------------------------------


def compute_grad_norm(model: nn.Module) -> float:
    """
    Computes the global L2 gradient norm across all trainable parameters.

    Formula:
        grad_norm = sqrt( sum_{p in params} ||grad_p||_F^2 )

    Called after loss.backward() and before optimizer.step() so .grad is
    populated. Params with .grad = None are skipped.

    Args:
        model: nn.Module
    Returns:
        float: global L2 norm (0.0 if no grads populated yet)
    """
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
    """
    Walk through common Trainer / Accelerate optimizer wrappers and return the
    underlying optimizer instance that actually owns diagnostic state.
    """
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
    """
    Resets peak VRAM counters for the active device backend.

    Returns:
        "cuda", "mps", or "none"
    """
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
        return "cuda"

    if device.type == "mps" and torch.backends.mps.is_available():
        # MPS exposes current memory counters, but not peak-reset semantics.
        return "mps"

    return "none"


def snapshot_vram_mb(device: torch.device, backend: str) -> dict:
    """
    Returns current/peak VRAM stats in MB for the selected backend.
    Values unavailable on a backend are returned as None.
    """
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
# CLIP retrieval wrapper
# ---------------------------------------------------------------------------

class CLIPRetrievalWrapper:
    """
    Feature extraction + score matrix helper for CLIPModel.

    Kept separate from CLIPTrainer so eval and training share the same
    encoding logic without duplicating projection/normalisation code.

    Score formula:
        image_feats = L2_norm(vision_encoder -> visual_projection)  # (N, D)
        text_feats  = L2_norm(text_encoder   -> text_projection)    # (N, D)
        S[i,j]      = dot(img_i, txt_j) * exp(logit_scale)          # (N, N)
    """

    def __init__(
        self, model: CLIPModel, processor: CLIPProcessor, device: torch.device
    ):
        self.model = model
        self.processor = processor
        self.device = device

    def _project_if_needed(self, pooled: torch.Tensor, modality: str) -> torch.Tensor:
        """
        Applies the CLIP projection head only when the tensor is still in the
        encoder's hidden space (not already projected).

        Checks feat_dim against in_features / out_features of the projection
        layer to avoid double-projection when pooler_output is already in
        projection space.

        Args:
            pooled:   (B, hidden_dim or proj_dim) tensor
            modality: "image" or "text"
        Returns:
            (B, proj_dim) tensor
        """
        proj_name = "visual_projection" if modality == "image" else "text_projection"
        proj = getattr(self.model, proj_name, None)
        if proj is None:
            return pooled

        in_dim = getattr(proj, "in_features", None)
        out_dim = getattr(proj, "out_features", None)
        feat_dim = pooled.shape[-1]

        if in_dim is not None and feat_dim == in_dim:
            return proj(pooled)
        if out_dim is not None and feat_dim == out_dim:
            return pooled
        return pooled  # unknown shape â€” pass through

    def get_image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Encodes images via CLIP's vision encoder.

        CLIP pools the [CLS] token (position 0 of the patch sequence).
        pooler_output returns this directly; fallback takes hidden_state[:, 0].

        Args:
            pixel_values: (B, 3, 224, 224) on device
        Returns:
            (B, D) L2-normalised image embeddings
        """
        out = self.model.vision_model(pixel_values=pixel_values, return_dict=True)
        pooled = out.pooler_output
        if pooled is None:
            pooled = out.last_hidden_state[:, 0, :]  # CLS always at index 0
        feats = self._project_if_needed(pooled, "image")
        return F.normalize(feats, dim=-1)

    def get_text_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encodes text via CLIP's text encoder.

        CLIP pools at the [EOS] token position, identified as argmax(input_ids)
        â€” NOT at [:, -1, :], which is a padding token when max_length padding
        is used. pooler_output handles this correctly; the fallback mirrors it.

        Args:
            input_ids:      (B, L) on device
            attention_mask: (B, L) on device
        Returns:
            (B, D) L2-normalised text embeddings
        """
        out = self.model.text_model(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=True
        )
        pooled = out.pooler_output
        if pooled is None:
            # EOS token sits at the position of the highest token id value
            eos_pos = input_ids.argmax(dim=-1)  # (B,)
            b_idx = torch.arange(input_ids.shape[0], device=input_ids.device)
            pooled = out.last_hidden_state[b_idx, eos_pos, :]  # (B, H)
        feats = self._project_if_needed(pooled, "text")
        return F.normalize(feats, dim=-1)

    def score_matrix(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Builds the NxN cosine similarity matrix for a batch.

        O(N) forward passes (1 image + 1 text encoder pass + 1 matmul)
        vs O(N^2) for cross-encoder models (BLIP/ViLT).

        logit_scale clamped so exp(logit_scale) stays in [1, 100].

        Args:
            pixel_values:   (N, 3, 224, 224)
            input_ids:      (N, L)
            attention_mask: (N, L)
        Returns:
            (N, N) float32 score matrix
        """
        img_f = self.get_image_features(pixel_values)
        txt_f = self.get_text_features(input_ids, attention_mask)
        scale = self.model.logit_scale.exp().clamp(max=100.0)
        return scale * (img_f @ txt_f.T)

    def encode_images(self, images) -> torch.Tensor:
        """Processes PIL image list through processor + encoder."""
        enc = self.processor(images=images, return_tensors="pt")
        return self.get_image_features(enc["pixel_values"].to(self.device))

    def encode_texts(self, texts) -> torch.Tensor:
        """Processes string list through processor + encoder."""
        enc = self.processor(
            text=texts,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        return self.get_text_features(
            enc["input_ids"].to(self.device),
            enc["attention_mask"].to(self.device),
        )


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


class Flickr30kDataset(Dataset):
    """
    Wraps AnyModal/flickr30k for CLIP training.

    Each row (1 image, 5 captions) is expanded to 5 (image, caption) pairs.
    __getitem__ returns a flat dict of fixed-shape tensors:
      pixel_values:   (3, 224, 224)
      input_ids:      (77,)
      attention_mask: (77,)

    Note: all keys must be passable directly to CLIPModel via **inputs.
    Trainer calls data_collator(batch) -> passes result to compute_loss(model, inputs).
    """

    def __init__(self, hf_dataset, processor: CLIPProcessor):
        self.processor = processor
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
            max_length=77,
            return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in enc.items()}


class Flickr30kEvalDataset:
    """
    Holds images and captions separately for Recall@K evaluation.
    Not a torch.Dataset â€” it's used by our custom evaluate() directly.

    Stores:
        images    : list[PIL.Image]  (N_images)
        captions  : list[str]        (N_images * 5)
        img2caps  : dict[int, list[int]]   image_idx -> caption indices
    """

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


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------


def collate_fn_clip(batch: list[dict]) -> dict:
    """
    CLIP processor outputs fixed-shape tensors for every sample, so a plain
    torch.stack per key is sufficient. No spatial padding needed (unlike ViLT).

    Trainer calls this as its data_collator; the result is passed directly
    to compute_loss(model, inputs) as the `inputs` dict.
    """
    return {k: torch.stack([item[k] for item in batch]) for k in batch[0]}


# ---------------------------------------------------------------------------
# InfoNCE loss
# ---------------------------------------------------------------------------


def contrastive_loss(scores: torch.Tensor) -> torch.Tensor:
    """
    Symmetric in-batch InfoNCE loss (CLIP pre-training objective).

    Given NxN score matrix S:
      - Diagonal S[i,i] are positive (matched) pairs.
      - Off-diagonal are negatives (assumed true negatives for large datasets).

    Formula:
        targets = [0, 1, ..., N-1]
        L = 0.5 * (CE(S, targets) + CE(S.T, targets))

    Args:
        scores: (N, N) float tensor of scaled cosine similarities.
    Returns:
        Scalar loss.
    """
    N = scores.size(0)
    targets = torch.arange(N, device=scores.device)
    return 0.5 * (F.cross_entropy(scores, targets) + F.cross_entropy(scores.T, targets))


# ---------------------------------------------------------------------------
# Recall@K evaluation  (shared by CLIPTrainer.evaluate)
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_recall_eval(
    wrapper: CLIPRetrievalWrapper,
    eval_data: Flickr30kEvalDataset,
    device: torch.device,
    use_amp: bool,
    amp_dtype,
) -> dict:
    """
    Computes Recall@1/5/10 in both retrieval directions.

    Strategy:
      1. Encode all images  -> (N_img, D)
      2. Encode all captions -> (N_cap, D)
      3. Score matrix S = image_feats @ text_feats.T * scale  (N_img, N_cap)
      4. Image->Text R@K: for each image, rank captions by S[i,:]; hit if any
         ground-truth caption appears in top K.
      5. Text->Image R@K: for each caption, rank images by S[:,j]; hit if the
         source image (j // CAPTIONS_PER_IMAGE) appears in top K.

    Returns flat dict â€” Trainer requires the "eval_" prefix on all keys.
    """
    wrapper.model.eval()
    N_img = eval_data.n_images()
    N_cap = eval_data.n_captions()

    print(f"  Encoding {N_img} images...", flush=True)
    img_feats = torch.cat(
        [
            wrapper.encode_images(eval_data.images[s : s + EVAL_BATCH_SIZE])
            for s in range(0, N_img, EVAL_BATCH_SIZE)
        ]
    )  # (N_img, D)

    print(f"  Encoding {N_cap} captions...", flush=True)
    txt_feats = torch.cat(
        [
            wrapper.encode_texts(eval_data.captions[s : s + EVAL_BATCH_SIZE])
            for s in range(0, N_cap, EVAL_BATCH_SIZE)
        ]
    )  # (N_cap, D)

    scale = wrapper.model.logit_scale.exp().clamp(max=100.0)
    S = scale * (img_feats @ txt_feats.T)  # (N_img, N_cap)

    ks = [1, 5, 10]
    i2t_hits = {k: 0 for k in ks}
    for img_idx in range(N_img):
        ranked = S[img_idx].argsort(descending=True).tolist()
        correct = set(eval_data.img2caps[img_idx])
        for k in ks:
            if any(c in correct for c in ranked[:k]):
                i2t_hits[k] += 1

    t2i_hits = {k: 0 for k in ks}
    for cap_idx in range(N_cap):
        src_img = cap_idx // CAPTIONS_PER_IMAGE
        ranked = S[:, cap_idx].argsort(descending=True).tolist()
        for k in ks:
            if src_img in ranked[:k]:
                t2i_hits[k] += 1

    wrapper.model.train()
    # Trainer requires the "eval_" prefix on all returned metric keys
    return {
        "eval_i2t_r1": 100.0 * i2t_hits[1] / N_img,
        "eval_i2t_r5": 100.0 * i2t_hits[5] / N_img,
        "eval_i2t_r10": 100.0 * i2t_hits[10] / N_img,
        "eval_t2i_r1": 100.0 * t2i_hits[1] / N_cap,
        "eval_t2i_r5": 100.0 * t2i_hits[5] / N_cap,
        "eval_t2i_r10": 100.0 * t2i_hits[10] / N_cap,
    }


# ---------------------------------------------------------------------------
# SABER coverage validation
# ---------------------------------------------------------------------------


def validate_saber_coverage(model: CLIPModel):
    """
    Checks all trainable params are covered by SABER's module registry.

    Supported: nn.Linear, nn.Conv2d, nn.LayerNorm, nn.Embedding.

    Intentional fallback params (not raising errors â€” they get vanilla SGD
    momentum update via the fallback loop at the bottom of SaberKFAC.step()):
      - logit_scale:       scalar temperature on CLIPModel
      - class_embedding:   CLS/IMG token on CLIPVisionEmbeddings
      - position_embedding: positional table if stored as nn.Parameter
    """
    supported = set()
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv2d, nn.LayerNorm, nn.Embedding)):
            w = getattr(module, "weight", None)
            b = getattr(module, "bias", None)
            if w is not None and w.requires_grad:
                supported.add(id(w))
            if b is not None and b.requires_grad:
                supported.add(id(b))

    FALLBACK = {"logit_scale", "class_embedding", "position_embedding"}
    uncovered = [
        n
        for n, p in model.named_parameters()
        if p.requires_grad
        and id(p) not in supported
        and not any(tok in n for tok in FALLBACK)
    ]
    if uncovered:
        preview = ", ".join(uncovered[:8])
        if len(uncovered) > 8:
            preview += f", ... (+{len(uncovered) - 8} more)"
        raise ValueError(f"Unsupported trainable params ({len(uncovered)}): {preview}")


# ---------------------------------------------------------------------------
# CLIPTrainer  â€”  Trainer subclass with three overrides
# ---------------------------------------------------------------------------


class CLIPTrainer(Trainer):
    """
    Subclass of HuggingFace Trainer customised for CLIP contrastive retrieval.

    Three methods are overridden:

    1. compute_loss  â€” replaces the default `model(**inputs).loss` with our
       dual-encoder score matrix + symmetric InfoNCE loss.

    2. create_optimizer  â€” for SABER/KFAC, builds SaberKFAC and assigns it
       to self.optimizer so Trainer uses it. For AdamW, delegates to super()
       which reads lr/weight_decay from TrainingArguments.

    3. evaluate  â€” replaces Trainer's predict()-based eval with our own
       Recall@K pipeline that needs the full image+caption corpus.

    Constructor args beyond standard Trainer:
        wrapper    (CLIPRetrievalWrapper): holds model + processor + device
        eval_data  (Flickr30kEvalDataset): image+caption pool for Recall@K
        opt_name   (str): "adamw" | "saber" | "kfac"
        use_amp    (bool): whether mixed precision is active
        amp_dtype  (torch.dtype | None): bf16 / fp16 / None
        grad_norms (list): mutable list to collect per-step grad norms
    """

    def __init__(
        self,
        *args,
        wrapper: CLIPRetrievalWrapper,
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

    # ------------------------------------------------------------------
    # Override 1: custom loss
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict,
        return_outputs: bool = False,
        num_items_in_batch: Optional[Union[torch.Tensor, int]] = None,
    ):
        """
        Computes symmetric InfoNCE loss from the CLIP score matrix.

        Trainer calls this on every (micro-)batch. The `model` argument is
        the raw CLIPModel (possibly wrapped by Accelerate for AMP). We route
        it through self.wrapper which holds the projection/normalisation logic.

        Importantly, self.wrapper.model and the `model` arg are the same
        object â€” Trainer may wrap the model in Accelerate's hooks, but the
        underlying parameters are identical. We call vision_model /
        text_model directly on self.wrapper.model so hooks are preserved.

        Args:
            model:              CLIPModel (passed by Trainer, may be AMP-wrapped)
            inputs:             dict with pixel_values, input_ids, attention_mask
            return_outputs:     if True, return (loss, score_matrix)
            num_items_in_batch: used by Trainer for loss scaling with grad accum;
                                ignored here because InfoNCE already normalises
                                by N internally via cross_entropy's "mean" reduction
        Returns:
            loss scalar, or (loss, scores) if return_outputs=True
        """
        scores = self.wrapper.score_matrix(
            inputs["pixel_values"],
            inputs["input_ids"],
            inputs["attention_mask"],
        )
        loss = contrastive_loss(scores)

        # Capture grad norm: Trainer calls compute_loss before backward, so
        # grads reflect the previous step here. We track after backward via
        # the training_step hook instead â€” see below.
        return (loss, scores) if return_outputs else loss

    def training_step(
        self,
        model: nn.Module,
        inputs: dict,
        num_items_in_batch: Optional[Any] = None,
    ) -> torch.Tensor:
        """
        Wraps Trainer's default training_step to capture grad norm after
        backward but before the optimizer step.

        Trainer's default training_step does: forward -> loss -> backward.
        After super() returns, .grad is populated and we can measure the norm.

        Assumption: Trainer has already called loss.backward() inside
        training_step before returning the detached loss tensor.
        """
        loss = super().training_step(model, inputs, num_items_in_batch)
        # Grads are populated after super()'s backward call
        self.grad_norms.append(compute_grad_norm(self.wrapper.model))
        return loss

    # ------------------------------------------------------------------
    # Override 2: custom optimizer
    # ------------------------------------------------------------------

    def create_optimizer(self):
        """
        Builds the optimizer for the current opt_name.

        AdamW: delegates to super() which reads lr/weight_decay from
        TrainingArguments. No manual construction needed.

        SABER / KFAC: builds SaberKFAC and assigns it to self.optimizer.
        Trainer uses self.optimizer from this point on without further
        modification (it won't call super() in this branch).

        For SABER we also set lr_scheduler_type="constant" in Training-
        Arguments so Trainer creates a no-op LR schedule â€” SABER manages
        its own learning rate warmup internally via SahaScheduler.
        """
        if self.opt_name == "adamw":
            # Let Trainer build AdamW from TrainingArguments.learning_rate
            return super().create_optimizer()

        from saber_optim_loader import load_saber_kfac

        SaberKFAC = load_saber_kfac()

        if self.opt_name == "saber":
            validate_saber_coverage(self.model)
            self.optimizer = SaberKFAC(
                self.model,
                lr=SABER_LR,
                damping=SABER_DAMPING,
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
            validate_saber_coverage(self.model)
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

        raise ValueError(f"Unknown optimizer: {self.opt_name}")

    # ------------------------------------------------------------------
    # Override 3: custom evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix: str = "eval",
    ) -> dict:
        """
        Replaces Trainer's default evaluate() with our Recall@K pipeline.

        Trainer's default evaluate() calls self.prediction_loop() which
        expects model outputs compatible with compute_metrics(EvalPrediction).
        Our Recall@K eval needs the full image+caption corpus and a score
        matrix â€” it doesn't produce per-sample logit tensors â€” so we bypass
        prediction_loop entirely.

        After computing metrics we call self.log() and self.control so
        Trainer's callback system (checkpointing, early stopping etc.) still
        fires correctly.

        Returns:
            dict of metrics with "eval_" prefix, e.g.:
            {"eval_i2t_r1": 62.5, "eval_t2i_r1": 48.0, ...}
        """
        if self.eval_data is None:
            raise ValueError(
                "CLIPTrainer.evaluate requires eval_data (Flickr30kEvalDataset). "
                "Pass eval_data=... when constructing CLIPTrainer."
            )

        metrics = run_recall_eval(
            self.wrapper,
            self.eval_data,
            self.args.device,
            self.use_amp,
            self.amp_dtype,
        )

        # Log via Trainer's logger so metrics appear in training logs
        self.log(metrics)

        # Let callbacks inspect eval results (e.g. early stopping, best-model)
        self.control = self.callback_handler.on_evaluate(
            self.args, self.state, self.control, metrics
        )
        return metrics


# ---------------------------------------------------------------------------
# Build TrainingArguments per optimizer
# ---------------------------------------------------------------------------


def build_training_args(opt_name: str, run_dir: str) -> tuple[TrainingArguments, dict]:
    """
    Builds TrainingArguments and a hyperparams dict for the given optimizer.

    Key TrainingArguments choices:
      - bf16 / fp16: mirrors MIXED_PRECISION config
      - lr_scheduler_type="constant": disables Trainer's LR schedule for SABER
        (SABER handles warmup internally; a Trainer scheduler would fight it)
      - evaluation_strategy="epoch": run our evaluate() override after each epoch
      - logging_steps=LOG_INTERVAL: log loss/grad_norm every N optimizer steps
      - remove_unused_columns=False: CRITICAL â€” Trainer strips columns not in
        model.forward() signature by default. CLIPModel.forward() doesn't list
        pixel_values / input_ids as named args in all versions, so we disable
        this to keep all batch keys intact for compute_loss.
      - label_names=[]: no labels column in our dataset; avoids Trainer warning
      - max_grad_norm=0: disable Trainer's gradient clipping (we don't clip)

    Args:
        opt_name: "adamw" | "saber" | "kfac"
        run_dir:  path to the run output directory
    Returns:
        (TrainingArguments, hyperparams_dict)
    """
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
        save_strategy="no",  # no checkpoints -- just comparing optimizers
        report_to="none",  # disable wandb/tensorboard
        remove_unused_columns=False,  # keep pixel_values etc. in batch
        label_names=[],  # no labels column
        max_grad_norm=0.0,  # disable Trainer's gradient clipping
        seed=SEED,
    )

    common[eval_strategy_key] = "epoch"  # calls our evaluate() after each epoch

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
            learning_rate=SABER_LR,  # stored in args but not used by SABER
            lr_scheduler_type="constant",  # SABER manages its own warmup
            **common,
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

    elif opt_name == "kfac":
        args = TrainingArguments(
            learning_rate=KFAC_LR,
            lr_scheduler_type="constant",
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

    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")

    return args, hp


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_results(all_results: dict):
    """Plots training loss and validation Recall@1 for all runs."""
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

    ax_loss.set_title("Training Loss (InfoNCE)")
    ax_loss.set_xlabel("Log Step")
    ax_loss.set_ylabel("Contrastive Loss")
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
        "Flickr30k Retrieval: CLIP x Optimizer Comparison",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(SAVE_PLOT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nPlot saved -> {SAVE_PLOT}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_runtime_args():
    parser = argparse.ArgumentParser(
        description="Flickr30k CLIP retrieval fine-tuning (HF Trainer)"
    )
    add_profiler_cli_args(parser)
    return parser.parse_args()


def main():
    args = parse_runtime_args()
    run_dir = prepare_run_dir("flickr_clip_trainer")
    print(f"Run directory: {run_dir}")

    global SAVE_PLOT, SAVE_METRICS
    SAVE_PLOT = str(run_dir / "flickr_clip_comparison.png")
    SAVE_METRICS = str(run_dir / "flickr_clip_metrics.json")

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if DEVICE == "auto"
        else torch.device(DEVICE)
    )
    print(f"Device: {device}")

    # â”€â”€ Data â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print(f"Loading {DATASET_NAME}...")
    raw_train = load_dataset(DATASET_NAME, split="train")
    raw_val = load_dataset(DATASET_NAME, split="validation")

    if MAX_TRAIN_SAMPLES is not None:
        raw_train = raw_train.select(range(min(MAX_TRAIN_SAMPLES, len(raw_train))))
    if MAX_VAL_SAMPLES is not None:
        raw_val = raw_val.select(range(min(MAX_VAL_SAMPLES, len(raw_val))))

    print(f"Train: {len(raw_train):,} images  |  Val: {len(raw_val):,} images")

    # â”€â”€ Base model (deepcopy'd per optimizer run) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print(f"Loading {CLIP_CHECKPOINT}...")
    processor = CLIPProcessor.from_pretrained(CLIP_CHECKPOINT)
    base_model = CLIPModel.from_pretrained(CLIP_CHECKPOINT).to(device)
    total = sum(p.numel() for p in base_model.parameters())
    trainable = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
    print(f"Parameters: {total:,} total, {trainable:,} trainable")

    # â”€â”€ Training dataset (shared across optimizer runs) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    train_dataset = Flickr30kDataset(raw_train, processor)
    eval_data = Flickr30kEvalDataset(raw_val)
    print(f"Train pairs: {len(train_dataset):,}")

    # â”€â”€ AMP settings â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(MIXED_PRECISION)
    use_amp = amp_dtype is not None and device.type == "cuda"

    all_results = {}

    for opt_name in OPTIMIZERS_TO_RUN:
        run_key = f"clip_{opt_name}"
        print(f"\n{'=' * 60}")
        print(f"  Run: {run_key.upper()}")
        print(f"{'=' * 60}")

        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

        model = copy.deepcopy(base_model)
        wrapper = CLIPRetrievalWrapper(model, processor, device)

        training_args, hp = build_training_args(opt_name, run_dir / run_key)
        print("  Hyperparams:")
        for k, v in sorted(hp.items()):
            print(f"    {k}: {v}")

        grad_norms: list[float] = []

        trainer = CLIPTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_data,
            data_collator=collate_fn_clip,
            # Custom constructor args:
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

        # Final eval
        final_metrics = trainer.evaluate()
        vram_end = snapshot_vram_mb(device, vram_backend)
        peak_vram_mb = vram_end.get("peak_allocated_mb")
        if peak_vram_mb is None:
            peak_vram_mb = vram_end.get("current_allocated_mb")

        vram_suffix = (
            f"  Peak VRAM {peak_vram_mb:.1f} MB" if peak_vram_mb is not None else ""
        )
        diag_summary = summarize_optimizer_diagnostics(trainer.optimizer)
        diag_count = diag_summary["diagnostics_count"]
        if diag_count > 0:
            mean_kappa_str = f"{diag_summary['mean_kappa']:.4g}" if diag_summary["mean_kappa"] is not None else "n/a"
            mean_k_star_str = f"{diag_summary['mean_k_star']:.3f}" if diag_summary["mean_k_star"] is not None else "n/a"
            mean_log_det_str = f"{diag_summary['mean_log_det']:.4g}" if diag_summary["mean_log_det"] is not None else "n/a"
        else:
            mean_kappa_str = "n/a"
            mean_k_star_str = "n/a"
            mean_log_det_str = "n/a"
        print(
            f"\n[{run_key}] "
            f"I2T R@1 {final_metrics['eval_i2t_r1']:.1f}%  "
            f"T2I R@1 {final_metrics['eval_t2i_r1']:.1f}%  "
            f"Time {total_time:.1f}s{vram_suffix}"
        )
        if diag_count > 0:
            print(
                f"    Diag means ({diag_count}): kappa={mean_kappa_str} | k*={mean_k_star_str} | log_det={mean_log_det_str}"
            )

        # Collect train losses from Trainer's log history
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
            "diagnostics_count": diag_count,
            "mean_kappa": diag_summary["mean_kappa"],
            "mean_k_star": diag_summary["mean_k_star"],
            "mean_log_det": diag_summary["mean_log_det"],
            **{f"final_{k[len('eval_') :]}": v for k, v in final_metrics.items()},
        }

        del model, wrapper, trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # â”€â”€ Summary â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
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
    print(f"{'=' * 70}")

    plot_results(all_results)

    with open(SAVE_METRICS, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Metrics saved -> {SAVE_METRICS}")


if __name__ == "__main__":
    main()