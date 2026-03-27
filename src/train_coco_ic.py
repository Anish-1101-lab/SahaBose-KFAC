"""
Text–Image Retrieval: ViLT on Flickr30k
=========================================
Fine-tunes ViLT (dandelin/vilt-b32-finetuned-coco) on Flickr30k for
bidirectional image↔text retrieval using in-batch contrastive learning.

Task overview
-------------
Given a batch of N (image, caption) pairs, the model scores every
(image_i, caption_j) combination. The contrastive loss pushes matched
pairs (i == j) to score higher than all mismatched pairs in the batch.
This is evaluated with Recall@K (R@1, R@5, R@10) in both directions:
  • Image→Text  : for each image, rank all captions; did the correct one
                  appear in the top K?
  • Text→Image  : for each caption, rank all images; did the correct one
                  appear in the top K?

Dataset: AnyModal/flickr30k
  Splits  : train (29K) / validation (1K) / test (1K)
  Fields  : "image"    → PIL Image
             "caption" → list[str]  (5 captions per image)
  We expand each image into 5 (image, caption) pairs for training.

Model: dandelin/vilt-b32-finetuned-coco
  ViltForImageAndTextRetrieval outputs a single itm_score (scalar logit)
  per (image, text) pair.  We use it to build an N×N similarity matrix
  inside each batch and apply symmetric cross-entropy (InfoNCE).

Loss: In-Batch Contrastive (InfoNCE / NT-Xent symmetric)
--------------------------------------------------------------
  Given batch size N, we have an N×N score matrix S where S[i,j] is the
  ITM score for (image_i, caption_j).

  Row-wise loss  (image→text):  CE(S[i, :],  target=i)  for each i
  Col-wise loss  (text→image):  CE(S[:, j],  target=j)  for each j

  Total loss = 0.5 * (mean_row_loss + mean_col_loss)

  Assumption: within a batch, all off-diagonal pairs are true negatives
  (i.e. image_i is not described by caption_j for i≠j).  With Flickr30k's
  31K unique images this is almost always true for batch sizes ≤ 64, but
  there is a small probability of false negatives (two images sharing a
  semantically equivalent caption).  This is standard practice and its
  effect on loss is negligible.

  ViLT's ITM head was designed for binary (matched/not-matched) scoring,
  so it outputs a 2-class logit.  We take logit[:, 1] (the "matched" class)
  as our similarity score, which is a scalar in ℝ.  No temperature scaling
  is applied here; you can add a learnable temperature if desired.

Recall@K evaluation
--------------------
  We build a full NxM score matrix over the val set (N images, M=5N captions)
  by scoring all pairs.  For each image we rank its 5 ground-truth captions
  among all M captions; a hit at rank K means ≥1 correct caption is in top K.
  Text→Image is symmetric.

  NOTE: Full pairwise scoring is O(N*M) forward passes, which is slow for
  large N.  For the default MAX_VAL_SAMPLES=200 (→200 images, 1000 captions)
  this is 200*1000 = 200K pairs — feasible in a few minutes on GPU.
  Set EVAL_SUBSET_IMAGES to limit further during development.

Requires: torch, transformers, datasets, Pillow, matplotlib
    pip install transformers datasets Pillow matplotlib
"""

import argparse
import copy
import json
import os
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F  # used in collate_fn for pixel padding
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import ViltProcessor, ViltForImageAndTextRetrieval

from profiler_toolbox import add_profiler_cli_args, create_profiler_session, should_profile_optimizer
from run_utils import prepare_run_dir

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

# Model
# dandelin/vilt-b32-finetuned-coco  →  warm-started ITM head, trained on COCO.
# Swap to dandelin/vilt-b32-mlm for a cold-start comparison.
MODEL_CHECKPOINT = "dandelin/vilt-b32-mlm"

# Data
DATASET_NAME       = "AnyModal/flickr30k"
MAX_TRAIN_SAMPLES  = 5_000   # images (each expands to 5 pairs); None = all 29K
MAX_VAL_SAMPLES    = 200     # images used for Recall@K eval;    None = all 1K
CAPTIONS_PER_IMAGE = 5       # Flickr30k always has 5 captions per image

# Training
EPOCHS          = 1
BATCH_SIZE      = 4        # in-batch negatives: larger = harder negatives
EVAL_BATCH_SIZE = 4         # batch size for scoring pairs during eval
MIXED_PRECISION = "bf16"     # "none" | "bf16" | "fp16"
LOG_INTERVAL    = 2

# Which optimizers to run (in order). Options: "adamw", "kfac", "saber"
OPTIMIZERS_TO_RUN = ["adamw", "saber"]

# AdamW
ADAMW_LR           = 5e-5
ADAMW_WEIGHT_DECAY = 0.01

# SABER-KFAC
SABER_LR = 5e-5
SABER_DAMPING = 0.1
SABER_UPDATE_FREQ = 50
SABER_MOMENTUM = 0.9
SABER_WEIGHT_DECAY = 0.01
SABER_WARMUP_STEPS = 200
SABER_MAX_FULL_FACTOR_DIM = 2048
SABER_ENABLE_BOSE = True

# Vanilla KFAC
KFAC_LR = 5e-5
KFAC_DAMPING = 0.1
KFAC_UPDATE_FREQ = 50
KFAC_MOMENTUM = 0.9
KFAC_WEIGHT_DECAY = 0.01
KFAC_WARMUP_STEPS = 200
KFAC_MAX_FULL_FACTOR_DIM = 2048

# DataLoader
NUM_WORKERS    = min(4, os.cpu_count() or 1)
PREFETCH_FACTOR= 2
PIN_MEMORY     = True

# General
SEED         = 1
DEVICE       = "auto"
SAVE_PLOT    = "flickr_retrieval_baseline.png"
SAVE_METRICS = "flickr_retrieval_metrics.json"

OPTIMIZER_COLORS = {
    "adamw": "#3498DB",
    "kfac": "#F39C12",
    "saber": "#2ECC71",
}


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class Flickr30kDataset(Dataset):
    """
    Wraps AnyModal/flickr30k for ViLT retrieval training.

    Field schema (AnyModal/flickr30k):
        item["image"]   → PIL.Image
        item["caption"] → list[str]  with exactly CAPTIONS_PER_IMAGE entries

    Each HF row (1 image, 5 captions) is expanded into 5 individual
    (image, caption) pairs.  The image PIL object is reused across all
    5 pairs for the same source image — the processor converts it each time.

    Assumption: "caption" is always a list of exactly 5 strings.
    If a row has fewer captions, only the available ones are used.
    If the field name differs in a future dataset version, update
    CAPTION_FIELD below.
    """

    CAPTION_FIELD = "original_alt_text"   # AnyModal/flickr30k: 5 captions per image

    def __init__(self, hf_dataset, processor):
        self.processor = processor
        # Expand: build a flat list of (PIL_image, caption_str) tuples
        self.pairs: list[tuple] = []
        for item in hf_dataset:
            img = item["image"].convert("RGB")
            for cap in item[self.CAPTION_FIELD][:CAPTIONS_PER_IMAGE]:
                self.pairs.append((img, cap))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image, caption = self.pairs[idx]
        encoding = self.processor(
            image, caption,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        # Remove leading batch dim added by processor
        return {k: v.squeeze(0) for k, v in encoding.items()}


class Flickr30kEvalDataset(Dataset):
    """
    Holds images and captions separately for Recall@K evaluation.

    We store:
        self.images    : list of PIL images   (length = N_images)
        self.captions  : list of str          (length = N_images * 5)
        self.img2caps  : dict  image_idx → list of caption indices (5 each)

    During eval we score every (image_i, caption_j) pair to build the
    full N × (5N) score matrix.
    """

    CAPTION_FIELD = "original_alt_text"   # AnyModal/flickr30k: 5 captions per image

    def __init__(self, hf_dataset, processor):
        self.processor  = processor
        self.images:    list = []
        self.captions:  list[str] = []
        self.img2caps:  dict[int, list[int]] = {}

        for item in hf_dataset:
            img_idx = len(self.images)
            self.images.append(item["image"].convert("RGB"))
            cap_indices = []
            for cap in item[self.CAPTION_FIELD][:CAPTIONS_PER_IMAGE]:
                cap_indices.append(len(self.captions))
                self.captions.append(cap)
            self.img2caps[img_idx] = cap_indices

    def n_images(self):
        return len(self.images)

    def n_captions(self):
        return len(self.captions)


def collate_fn(batch: list[dict]) -> dict:
    """
    Collates per-sample dicts into a batched dict.

    Problem: ViltProcessor resizes images while preserving aspect ratio, so
    portrait images (e.g. 3×576×384) and landscape images (e.g. 3×384×576)
    end up with different spatial dimensions and cannot be naively stacked.

    Fix: for pixel_values and pixel_mask we pad each tensor to the maximum
    H and W seen in the batch, then stack.
      - pixel_values : padded with 0.0  (black pixels outside the image area)
      - pixel_mask   : padded with 0    (0 = ignore this position in attention)

    All other fields (input_ids, attention_mask, token_type_ids) are 1-D
    sequences of uniform length (max_length) so torch.stack works directly.
    """
    out = {}
    keys = batch[0].keys()

    for k in keys:
        tensors = [item[k] for item in batch]

        if k == "pixel_values":
            # Shape per sample: (C, H, W) — H and W may vary across the batch
            max_h = max(t.shape[1] for t in tensors)
            max_w = max(t.shape[2] for t in tensors)
            padded = []
            for t in tensors:
                # F.pad takes sizes in reverse order: (left, right, top, bottom)
                pad_w = max_w - t.shape[2]
                pad_h = max_h - t.shape[1]
                padded.append(F.pad(t, (0, pad_w, 0, pad_h), value=0.0))
            out[k] = torch.stack(padded)

        elif k == "pixel_mask":
            # Shape per sample: (H, W) — pad with 0 (= masked / ignore)
            max_h = max(t.shape[0] for t in tensors)
            max_w = max(t.shape[1] for t in tensors)
            padded = []
            for t in tensors:
                pad_w = max_w - t.shape[1]
                pad_h = max_h - t.shape[0]
                padded.append(F.pad(t, (0, pad_w, 0, pad_h), value=0))
            out[k] = torch.stack(padded)

        else:
            # input_ids, attention_mask, token_type_ids — all (seq_len,), uniform
            out[k] = torch.stack(tensors)

    return out


# ═══════════════════════════════════════════════════════════════════════════════
# LOSS
# ═══════════════════════════════════════════════════════════════════════════════

def contrastive_loss(scores: torch.Tensor) -> torch.Tensor:
    """
    Symmetric in-batch contrastive loss (InfoNCE).

    Args:
        scores : (N, N) float tensor — S[i, j] = ITM similarity score for
                 (image_i, caption_j).  Diagonal entries are matched pairs.

    Returns:
        Scalar loss averaged over both directions.

    Math:
        targets = [0, 1, 2, …, N-1]   (diagonal = correct pair for each row/col)

        image→text loss = mean_i  CrossEntropy(scores[i, :], target=i)
        text→image loss = mean_j  CrossEntropy(scores[:, j], target=j)
                        = mean_j  CrossEntropy(scores.T[j, :], target=j)

        loss = 0.5 * (image→text + text→image)

    Note: CrossEntropy applies log-softmax then NLL, which is equivalent to
    InfoNCE with temperature τ=1.  The ITM logit magnitudes implicitly act as
    an inverse temperature; they are not explicitly normalised here.
    """
    N = scores.size(0)
    targets = torch.arange(N, device=scores.device)
    loss_i2t = F.cross_entropy(scores,   targets)   # image→text
    loss_t2i = F.cross_entropy(scores.T, targets)   # text→image
    return 0.5 * (loss_i2t + loss_t2i)


# ═══════════════════════════════════════════════════════════════════════════════
# FORWARD HELPER
# ═══════════════════════════════════════════════════════════════════════════════

def batch_itm_scores(
    model,
    pixel_values:   torch.Tensor,
    input_ids:      torch.Tensor,
    attention_mask: torch.Tensor,
    token_type_ids, pixel_mask,
    use_amp: bool,
    amp_dtype,
) -> torch.Tensor:
    """
    Scores every (image_i, caption_j) pair in a batch, returning an N×N matrix.

    ViLT's ITM head expects a single (image, text) pair and outputs a 2-class
    logit tensor of shape (1, 2).  We take logit[:, 1] ("matched" score).

    To build the N×N matrix we call the model N² times — once per pair.
    This is straightforward but quadratic in batch size.  For typical
    batch sizes (≤ 64) it is acceptable; for larger batches consider
    a representation-based approach (encode image/text separately, then
    dot-product), but ViLT's cross-modal architecture does not support that.

    Args:
        model          : ViltForImageAndTextRetrieval
        pixel_values   : (N, C, H, W)
        input_ids      : (N, seq_len)
        attention_mask : (N, seq_len)
        token_type_ids : (N, seq_len) or None
        pixel_mask     : (N, H, W)   or None
        use_amp        : whether to use autocast
        amp_dtype      : torch.bfloat16 / torch.float16 / None

    Returns:
        scores : (N, N) float32 tensor on the same device as pixel_values.
    """
    N = pixel_values.size(0)
    device = pixel_values.device
    scores = torch.zeros(N, N, device=device)

    for i in range(N):
        for j in range(N):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(
                    input_ids      = input_ids[j:j+1],
                    attention_mask = attention_mask[j:j+1],
                    token_type_ids = token_type_ids[j:j+1] if token_type_ids is not None else None,
                    pixel_values   = pixel_values[i:i+1],
                    pixel_mask     = pixel_mask[i:i+1]     if pixel_mask     is not None else None,
                )
            # out.logits shape: (1, 1) for vilt-b32-finetuned-coco — single ITM scalar.
            # (dandelin/vilt-b32-finetuned-vqa uses (1,2); COCO retrieval head uses (1,1))
            scores[i, j] = out.logits[0, 0]

    return scores


# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATION  (Recall@K)
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(model, eval_data: Flickr30kEvalDataset, processor,
             device, use_amp, amp_dtype) -> dict:
    """
    Computes Recall@1/5/10 for image→text and text→image retrieval.

    Strategy:
      1. Build full score matrix S of shape (N_images, N_captions) by scoring
         every pair via the ITM head.
      2. For image→text R@K: for image i, rank all captions by S[i, :].
         A hit = any of img2caps[i] appears in the top-K.
      3. For text→image R@K: for caption j, rank all images by S[:, j].
         A hit = the source image (j // CAPTIONS_PER_IMAGE) is in the top-K.

    Returns:
        dict with keys: i2t_r1, i2t_r5, i2t_r10, t2i_r1, t2i_r5, t2i_r10
        all as percentages (0–100).
    """
    model.eval()
    N_img = eval_data.n_images()
    N_cap = eval_data.n_captions()

    # ── Build full score matrix ─────────────────────────────────────────────
    # S[i, j] = ITM "matched" score for (image i, caption j)
    S = torch.zeros(N_img, N_cap, device=device)

    print(f"  Building {N_img}×{N_cap} score matrix…", flush=True)
    for img_idx, img in enumerate(eval_data.images):
        for cap_start in range(0, N_cap, EVAL_BATCH_SIZE):
            cap_end  = min(cap_start + EVAL_BATCH_SIZE, N_cap)
            captions = eval_data.captions[cap_start:cap_end]
            B        = len(captions)

            enc = processor(
                [img] * B, captions,
                padding="max_length", truncation=True, return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(**enc)   # logits: (B, 2)

            # out.logits shape: (B, 1) — single ITM scalar per pair
            S[img_idx, cap_start:cap_end] = out.logits[:, 0]

        if (img_idx + 1) % 50 == 0:
            print(f"    Scored {img_idx + 1}/{N_img} images", flush=True)

    # ── Image → Text Recall@K ───────────────────────────────────────────────
    ks = [1, 5, 10]
    i2t_hits = {k: 0 for k in ks}
    for img_idx in range(N_img):
        ranked_caps = S[img_idx].argsort(descending=True).tolist()
        correct_caps = set(eval_data.img2caps[img_idx])
        for k in ks:
            if any(c in correct_caps for c in ranked_caps[:k]):
                i2t_hits[k] += 1

    # ── Text → Image Recall@K ───────────────────────────────────────────────
    t2i_hits = {k: 0 for k in ks}
    for cap_idx in range(N_cap):
        src_img = cap_idx // CAPTIONS_PER_IMAGE
        ranked_imgs = S[:, cap_idx].argsort(descending=True).tolist()
        for k in ks:
            if src_img in ranked_imgs[:k]:
                t2i_hits[k] += 1

    model.train()
    return {
        "i2t_r1" : 100.0 * i2t_hits[1]  / N_img,
        "i2t_r5" : 100.0 * i2t_hits[5]  / N_img,
        "i2t_r10": 100.0 * i2t_hits[10] / N_img,
        "t2i_r1" : 100.0 * t2i_hits[1]  / N_cap,
        "t2i_r5" : 100.0 * t2i_hits[5]  / N_cap,
        "t2i_r10": 100.0 * t2i_hits[10] / N_cap,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════


def validate_saber_coverage(model):
    supported = set()
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv2d, nn.LayerNorm, nn.Embedding)):
            if getattr(module, "weight", None) is not None and module.weight.requires_grad:
                supported.add(id(module.weight))
            if getattr(module, "bias", None) is not None and module.bias.requires_grad:
                supported.add(id(module.bias))

    uncovered = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in supported]
    if uncovered:
        preview = ", ".join(uncovered[:8])
        if len(uncovered) > 8:
            preview += f", ... (+{len(uncovered) - 8} more)"
        raise ValueError(f"Unsupported trainable params ({len(uncovered)}): {preview}")


def build_optimizer(model, opt_name):
    # Late import so the script does not fail if saber is not installed
    # when only running adamw.
    if opt_name == "adamw":
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=ADAMW_LR,
            weight_decay=ADAMW_WEIGHT_DECAY,
        )
        hp = {"lr": ADAMW_LR, "weight_decay": ADAMW_WEIGHT_DECAY}
        return opt, hp

    from saber_optim_loader import load_saber_kfac
    SaberKFAC = load_saber_kfac()

    if opt_name == "saber":
        validate_saber_coverage(model)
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
            lora_only=False,
        )
        hp = {
            "lr": SABER_LR,
            "damping": SABER_DAMPING,
            "update_freq": SABER_UPDATE_FREQ,
            "momentum": SABER_MOMENTUM,
            "weight_decay": SABER_WEIGHT_DECAY,
            "warmup_steps": SABER_WARMUP_STEPS,
            "enable_bose": SABER_ENABLE_BOSE,
        }
        return opt, hp

    if opt_name == "kfac":
        validate_saber_coverage(model)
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
            lora_only=False,
        )
        hp = {
            "lr": KFAC_LR,
            "damping": KFAC_DAMPING,
            "update_freq": KFAC_UPDATE_FREQ,
            "momentum": KFAC_MOMENTUM,
            "weight_decay": KFAC_WEIGHT_DECAY,
            "warmup_steps": KFAC_WARMUP_STEPS,
            "enable_bose": False,
        }
        return opt, hp

    raise ValueError(f"Unknown optimizer: {opt_name}")

def run_training(model, train_loader, eval_data, processor,
                 optimizer, device, profiler):
    """
    Trains the ITM head with symmetric contrastive loss.

    Each forward pass builds an N×N score matrix for the batch (N² model calls),
    then applies contrastive_loss().  The quadratic cost per batch is the main
    bottleneck — reduce BATCH_SIZE if GPU memory is tight.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    start = time.time()

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(MIXED_PRECISION)
    use_amp   = amp_dtype is not None and device.type == "cuda"
    use_scaler= use_amp and amp_dtype == torch.float16
    scaler    = torch.amp.GradScaler("cuda", enabled=use_scaler)

    train_losses = []
    val_metrics_per_epoch: list[dict] = []
    step_times = []
    global_step = 0
    running_loss = 0.0

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        for batch in train_loader:
            pixel_values   = batch["pixel_values"].to(device, non_blocking=True)
            input_ids      = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device, non_blocking=True)
            pixel_mask = batch.get("pixel_mask")
            if pixel_mask is not None:
                pixel_mask = pixel_mask.to(device, non_blocking=True)

            with profiler.phase("forward"):
                scores = batch_itm_scores(
                    model, pixel_values, input_ids, attention_mask,
                    token_type_ids, pixel_mask, use_amp, amp_dtype,
                )
                loss = contrastive_loss(scores)

            with profiler.phase("backward"):
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

            with profiler.phase("optimizer_step"):
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
            profiler.on_optimizer_step()

            with profiler.phase("zero_grad"):
                optimizer.zero_grad(set_to_none=True)

            running_loss += loss.item()
            global_step  += 1

            if global_step % LOG_INTERVAL == 0:
                elapsed  = time.time() - start
                avg_loss = running_loss / LOG_INTERVAL
                print(
                    f"Epoch {epoch} | Step {global_step:5d} | "
                    f"Loss {avg_loss:.4f} | Time {elapsed:.1f}s"
                )
                train_losses.append(avg_loss)
                step_times.append(elapsed)
                running_loss = 0.0

        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch} done ({epoch_time:.1f}s) — running eval…")
        vm = evaluate(model, eval_data, processor, device, use_amp, amp_dtype)
        val_metrics_per_epoch.append(vm)
        print(
            f"  i2t  R@1={vm['i2t_r1']:.1f}  R@5={vm['i2t_r5']:.1f}  R@10={vm['i2t_r10']:.1f}"
            f"  |  t2i  R@1={vm['t2i_r1']:.1f}  R@5={vm['t2i_r5']:.1f}  R@10={vm['t2i_r10']:.1f}"
        )

    total_time = time.time() - start
    last = val_metrics_per_epoch[-1] if val_metrics_per_epoch else {}
    return {
        "train_losses"         : train_losses,
        "val_metrics_per_epoch": val_metrics_per_epoch,
        "step_times"           : step_times,
        "total_time"           : total_time,
        **{f"final_{k}": v for k, v in last.items()},
    }


# ═══════════════════════════════════════════════════════════════════════════════
# PLOTTING
# ═══════════════════════════════════════════════════════════════════════════════

def plot_results(results: dict):
    fig, (ax_loss, ax_recall) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("white")

    for name, metrics in results.items():
        color = OPTIMIZER_COLORS.get(name, "#888888")

        train_losses = metrics.get("train_losses", [])
        if train_losses:
            steps = range(1, len(train_losses) + 1)
            ax_loss.plot(steps, train_losses, color=color, linewidth=2.0, label=name.upper())

        val_metrics = metrics.get("val_metrics_per_epoch", [])
        if val_metrics:
            epochs = range(1, len(val_metrics) + 1)
            i2t_r1 = [m["i2t_r1"] for m in val_metrics]
            t2i_r1 = [m["t2i_r1"] for m in val_metrics]
            ax_recall.plot(epochs, i2t_r1, color=color, linewidth=2.0, marker="o", label=f"{name.upper()} I->T R@1")
            ax_recall.plot(epochs, t2i_r1, color=color, linewidth=2.0, marker="s", linestyle="--", label=f"{name.upper()} T->I R@1")

    ax_loss.set_title("Training Loss (Contrastive)")
    ax_loss.set_xlabel("Log Step")
    ax_loss.set_ylabel("InfoNCE Loss")

    ax_recall.set_title("Validation Recall@1")
    ax_recall.set_xlabel("Epoch")
    ax_recall.set_ylabel("Recall (%)")

    for ax in (ax_loss, ax_recall):
        ax.grid(alpha=0.3)
        ax.minorticks_on()
        ax.grid(which="minor", alpha=0.15)
        if ax.lines:
            ax.legend()

    fig.suptitle("Flickr30k Retrieval: ViLT Optimizer Comparison", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(SAVE_PLOT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nPlot saved -> {SAVE_PLOT}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def parse_runtime_args():
    parser = argparse.ArgumentParser(description="Flickr30k retrieval — ViLT fine-tuning")
    add_profiler_cli_args(parser)
    return parser.parse_args()


def main():
    args = parse_runtime_args()
    run_dir = prepare_run_dir("flickr_retrieval")
    print(f"Run directory: {run_dir}")

    global SAVE_PLOT, SAVE_METRICS
    SAVE_PLOT = str(run_dir / "flickr_retrieval_comparison.png")
    SAVE_METRICS = str(run_dir / "flickr_retrieval_metrics.json")

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    if DEVICE == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(DEVICE)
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
    processor = ViltProcessor.from_pretrained(MODEL_CHECKPOINT)
    base_model = ViltForImageAndTextRetrieval.from_pretrained(MODEL_CHECKPOINT).to(device)

    total = sum(p.numel() for p in base_model.parameters())
    trainable = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
    print(f"Parameters: {total:,} total, {trainable:,} trainable")

    print("Building datasets (expanding captions)...")
    train_dataset = Flickr30kDataset(raw_train, processor)
    eval_data = Flickr30kEvalDataset(raw_val, processor)
    print(f"Train pairs: {len(train_dataset):,}  Val images: {eval_data.n_images():,}  Val captions: {eval_data.n_captions():,}")

    loader_kw = dict(
        collate_fn=collate_fn,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY and device.type == "cuda",
    )
    if NUM_WORKERS > 0:
        loader_kw["prefetch_factor"] = PREFETCH_FACTOR

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        drop_last=True, **loader_kw
    )

    results = {}
    for opt_name in OPTIMIZERS_TO_RUN:
        print("\n" + "=" * 60)
        print(f"  Optimizer: {opt_name.upper()}")
        print("=" * 60)

        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

        model = copy.deepcopy(base_model)
        optimizer, hp = build_optimizer(model, opt_name)

        print("\n  Hyperparams:")
        for k, v in sorted(hp.items()):
            print(f"    {k}: {v}")
        print()

        profile_this_run = args.enable_profiler and should_profile_optimizer(opt_name, args.profile_optimizer_names)
        profiler = create_profiler_session(
            enabled=profile_this_run,
            device=device,
            run_dir=run_dir,
            label=opt_name,
            config_path=args.profiler_config,
        )
        profiler.attach_optimizer(optimizer)

        print(f"  Dataset: {DATASET_NAME}")
        print(f"  Model: {MODEL_CHECKPOINT}")
        print("  Loss : Symmetric InfoNCE (in-batch negatives)")

        metrics = run_training(
            model, train_loader, eval_data, processor, optimizer, device, profiler
        )
        profiler.finalize()
        results[opt_name] = metrics

        print(
            f"\n[{opt_name}] I2T R@1 {metrics.get('final_i2t_r1', 0):.1f}% | "
            f"T2I R@1 {metrics.get('final_t2i_r1', 0):.1f}% | Time {metrics['total_time']:.1f}s"
        )

        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del base_model

    print("\n" + "=" * 60)
    print(f"  {'Optimizer':<10} {'I2T R@1':>10} {'T2I R@1':>10} {'Time':>10}")
    print(f"  {'-' * 10} {'-' * 10} {'-' * 10} {'-' * 10}")
    for name, m in results.items():
        print(f"  {name:<10} {m.get('final_i2t_r1', 0):>9.1f}% {m.get('final_t2i_r1', 0):>9.1f}% {m['total_time']:>9.1f}s")
    print("=" * 60)

    plot_results(results)

    with open(SAVE_METRICS, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Metrics saved -> {SAVE_METRICS}")


if __name__ == "__main__":
    main()