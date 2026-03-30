"""
Text-Image Retrieval: CLIP on Flickr30k
=========================================
Fine-tunes CLIP (openai/clip-vit-base-patch32) on Flickr30k for bidirectional
image-text retrieval using in-batch contrastive (InfoNCE) learning.

Architecture overview
---------------------
CLIP is a dual-encoder model:
  - Vision encoder:  ViT-B/32 patch transformer  -> (B, D) image embeddings
  - Text encoder:    Transformer (12L, 512-wide)  -> (B, D) text embeddings
  - D = 512 (projection dimension after linear head)

Unlike cross-encoders (BLIP, ViLT), image and text are encoded independently.
Similarity is a cosine dot-product on the projected embeddings, scaled by a
learned temperature logit_scale = log(1/tau).

Score matrix:
  image_feats = L2-norm(model.get_image_features(pixel_values))  # (N, D)
  text_feats  = L2-norm(model.get_text_features(input_ids, ...)) # (N, D)
  scores      = image_feats @ text_feats.T * exp(logit_scale)    # (N, N)

This is exactly the loss CLIP was pre-trained with, so fine-tuning is natural.

SABER-KFAC compatibility
------------------------
CLIP's module inventory (both encoders) consists entirely of:
  - nn.Linear        (all attention projections, MLP layers, final projection)
  - nn.LayerNorm     (pre/post attention norms)
  - nn.Embedding     (text token embeddings)
  - nn.Conv2d        (patch embedding: Conv2d(3, 768, 32, stride=32))

All of these are natively handled by SaberKFAC's hook registry. There are no
in-place ops in the embedding path and no custom autograd Functions that
conflict with register_full_backward_hook.

One subtlety: CLIP's text encoder uses a causal mask and positional embeddings
stored as a plain buffer (not nn.Embedding), so they won't be picked up by
SABER -- that's fine, they have no .grad anyway.

Contrastive loss
----------------
Symmetric InfoNCE (same as original CLIP paper):
  L = 0.5 * (CE(scores, targets) + CE(scores.T, targets))

Evaluation
----------
Recall@K (K=1,5,10) in both directions on Flickr30k validation split.
Score matrix is built with the same dual-encoder dot-product logic.

Dataset: AnyModal/flickr30k
  train: 29K images x 5 captions = 145K pairs
  val:   1K  images x 5 captions =   5K captions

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
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPProcessor, CLIPModel

from profiler_toolbox import add_profiler_cli_args, create_profiler_session, should_profile_optimizer
from run_utils import prepare_run_dir

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODELS_TO_RUN = ["clip"]
CLIP_CHECKPOINT = "openai/clip-vit-base-patch32"

DATASET_NAME       = "AnyModal/flickr30k"
MAX_TRAIN_SAMPLES  = 500    # images; each expands to 5 pairs. None = all 29K
MAX_VAL_SAMPLES    = 200    # images for Recall@K. None = all 1K
CAPTIONS_PER_IMAGE = 5
CAPTION_FIELD      = "original_alt_text"

EPOCHS          = 1
BATCH_SIZE      = 16        # Much larger than BLIP -- no N^2 cost per batch
EVAL_BATCH_SIZE = 64
MIXED_PRECISION = "bf16"    # "none" | "bf16" | "fp16"
LOG_INTERVAL    = 2

OPTIMIZERS_TO_RUN = ["saber"]

# AdamW
ADAMW_LR           = 5e-5
ADAMW_WEIGHT_DECAY = 0.01

# SABER-KFAC
SABER_LR                  = 5e-5
SABER_DAMPING             = 0.1
SABER_UPDATE_FREQ         = 50
SABER_MOMENTUM            = 0.9
SABER_WEIGHT_DECAY        = 0.01
SABER_WARMUP_STEPS        = 200
SABER_MAX_FULL_FACTOR_DIM = 2048
SABER_ENABLE_BOSE         = True

# Vanilla KFAC (SABER with bose disabled)
KFAC_LR                   = 5e-5
KFAC_DAMPING              = 0.1
KFAC_UPDATE_FREQ          = 50
KFAC_MOMENTUM             = 0.9
KFAC_WEIGHT_DECAY         = 0.01
KFAC_WARMUP_STEPS         = 200
KFAC_MAX_FULL_FACTOR_DIM  = 2048

NUM_WORKERS     = min(4, os.cpu_count() or 1)
PREFETCH_FACTOR = 2
PIN_MEMORY      = True

SEED         = 1
DEVICE       = "auto"
SAVE_PLOT    = "flickr_clip_comparison.png"
SAVE_METRICS = "flickr_clip_metrics.json"

OPTIMIZER_COLORS = {
    "adamw": "#3498DB",
    "kfac":  "#F39C12",
    "saber": "#2ECC71",
}

# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------

class CLIPRetrievalWrapper:
    """
    Thin wrapper around HuggingFace CLIPModel for retrieval.

    Handles:
      - Encoding images and texts through their respective CLIP encoders
      - L2-normalising the projected embeddings
      - Building the NxN score matrix via a single matmul (not N^2 forward
        passes as in cross-encoder models like BLIP/ViLT)

    Score formula (matches original CLIP paper):
        image_feats = L2_norm(model.get_image_features(pixel_values))
        text_feats  = L2_norm(model.get_text_features(input_ids, ...))
        scores[i,j] = dot(image_feats[i], text_feats[j]) * exp(logit_scale)

    Assumption: logit_scale is a learned scalar parameter inside CLIPModel.
    We clamp it to [0, 4.6052] (i.e. exp(logit_scale) in [1, 100]) matching
    the original training setup to prevent scale explosion during fine-tuning.
    """

    def __init__(self, model: CLIPModel, processor: CLIPProcessor, device: torch.device):
        self.model     = model
        self.processor = processor
        self.device    = device

    # ------------------------------------------------------------------
    # Feature extraction helpers
    # ------------------------------------------------------------------

    def _coerce_feature_tensor(self, feats, modality: str) -> torch.Tensor:
        """Converts various HF return types into a (B, D) feature tensor."""

        def maybe_project(pooled: torch.Tensor) -> torch.Tensor:
            proj_name = "visual_projection" if modality == "image" else "text_projection"
            proj = getattr(self.model, proj_name, None)
            if proj is None:
                return pooled

            in_dim = getattr(proj, "in_features", None)
            out_dim = getattr(proj, "out_features", None)
            feat_dim = pooled.shape[-1]

            # Project only when tensor is in the encoder hidden space.
            if in_dim is not None and feat_dim == in_dim:
                return proj(pooled)

            # Already projected (or unknown) -> keep as-is.
            if out_dim is not None and feat_dim == out_dim:
                return pooled
            return pooled

        if isinstance(feats, torch.Tensor):
            return feats

        # Some wrappers may return model output containers instead of tensors.
        image_embeds = getattr(feats, "image_embeds", None)
        if isinstance(image_embeds, torch.Tensor):
            return image_embeds

        text_embeds = getattr(feats, "text_embeds", None)
        if isinstance(text_embeds, torch.Tensor):
            return text_embeds

        pooled = getattr(feats, "pooler_output", None)
        if isinstance(pooled, torch.Tensor):
            return maybe_project(pooled)

        hidden = getattr(feats, "last_hidden_state", None)
        if isinstance(hidden, torch.Tensor):
            if hidden.dim() == 3:
                hidden = hidden[:, 0, :]
            return maybe_project(hidden)

        if isinstance(feats, (tuple, list)) and len(feats) > 0 and isinstance(feats[0], torch.Tensor):
            base = feats[0]
            if base.dim() == 3:
                base = base[:, 0, :]
            return maybe_project(base)

        raise TypeError(f"Unsupported feature output type: {type(feats)!r}")

    def _project_if_needed(self, pooled: torch.Tensor, modality: str) -> torch.Tensor:
        """
        Applies CLIP projection only when features are in encoder hidden size.

        Prevents double projection when tensors are already in projection space.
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
        return pooled

    def get_image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Runs the vision encoder and returns L2-normalised embeddings.

        Args:
            pixel_values: (B, 3, H, W) pre-processed image tensor on device.
        Returns:
            (B, D) float tensor of unit-norm image embeddings.
        """
        vision_out = self.model.vision_model(
            pixel_values=pixel_values,
            return_dict=True,
        )
        pooled = vision_out.pooler_output
        if pooled is None:
            pooled = vision_out.last_hidden_state[:, 0, :]
        feats = self._project_if_needed(pooled, modality="image")
        return F.normalize(feats, dim=-1)

    def get_text_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Runs the text encoder and returns L2-normalised embeddings.

        Args:
            input_ids:      (B, L) token ids on device.
            attention_mask: (B, L) mask on device.
        Returns:
            (B, D) float tensor of unit-norm text embeddings.
        """
        text_out = self.model.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        pooled = text_out.pooler_output
        if pooled is None:
            pooled = text_out.last_hidden_state[:, -1, :]
        feats = self._project_if_needed(pooled, modality="text")
        return F.normalize(feats, dim=-1)

    def score_matrix(
        self,
        pixel_values:   torch.Tensor,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Builds the NxN pairwise cosine similarity matrix for a batch.

        Unlike BLIP/ViLT (which require N^2 forward passes), CLIP only needs
        ONE image pass + ONE text pass, then a single matmul.

        Complexity: O(N) forward passes instead of O(N^2).

        Score matrix: S[i,j] = cosine_sim(img_i, txt_j) * exp(logit_scale)

        The logit_scale is clamped before exponentiation to keep the
        temperature in a stable range.

        Args:
            pixel_values:   (N, 3, H, W)
            input_ids:      (N, L)
            attention_mask: (N, L)
        Returns:
            scores: (N, N) float32 tensor.
        """
        image_feats = self.get_image_features(pixel_values)   # (N, D)
        text_feats  = self.get_text_features(input_ids, attention_mask)  # (N, D)

        # Clamp logit_scale to prevent temperature from blowing up.
        # max value log(100) ~= 4.6052 follows the original CLIP paper.
        logit_scale = self.model.logit_scale.exp().clamp(max=100.0)

        # (N, D) @ (D, N) -> (N, N), scaled by temperature
        scores = logit_scale * (image_feats @ text_feats.T)
        return scores

    def encode_images(self, images) -> torch.Tensor:
        """
        Processes a list of PIL images through the CLIP processor and encodes them.

        Returns:
            (B, D) L2-normalised image embeddings on self.device.
        """
        enc = self.processor(images=images, return_tensors="pt")
        pixel_values = enc["pixel_values"].to(self.device)
        return self.get_image_features(pixel_values)

    def encode_texts(self, texts) -> torch.Tensor:
        """
        Processes a list of strings through the CLIP processor and encodes them.

        Returns:
            (B, D) L2-normalised text embeddings on self.device.
        """
        enc = self.processor(
            text=texts, padding=True, truncation=True,
            max_length=77, return_tensors="pt",
        )
        input_ids      = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        return self.get_text_features(input_ids, attention_mask)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class Flickr30kDataset(Dataset):
    """
    Wraps AnyModal/flickr30k for CLIP retrieval training.

    Each HF row (1 image, 5 captions) is expanded to 5 (image, caption) pairs.
    The CLIP processor handles resizing to 224x224 and normalisation.

    __getitem__ returns a flat dict of tensors (batch dim squeezed out):
      pixel_values:   (3, 224, 224)
      input_ids:      (77,)            -- CLIP max context length
      attention_mask: (77,)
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
        # Squeeze out the batch dimension added by return_tensors="pt"
        return {k: v.squeeze(0) for k, v in enc.items()}


class Flickr30kEvalDataset:
    """
    Holds images and captions separately for Recall@K evaluation.

    Stores:
        self.images    : list of PIL images   (length N_images)
        self.captions  : list of str          (length N_images * 5)
        self.img2caps  : dict  image_idx -> list[caption_idx]
    """

    def __init__(self, hf_dataset):
        self.images:   list = []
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

    def n_images(self):    return len(self.images)
    def n_captions(self):  return len(self.captions)


# ---------------------------------------------------------------------------
# Collation  (CLIP: uniform 224x224, all tensors same shape -> simple stack)
# ---------------------------------------------------------------------------

def collate_fn_clip(batch: list[dict]) -> dict:
    """
    Collates CLIP samples. All tensors have fixed shape from the processor
    (pixel_values: (3,224,224), input_ids: (77,), attention_mask: (77,)),
    so a plain torch.stack on each key is sufficient.

    No spatial padding needed (unlike ViLT which preserved aspect ratio).
    """
    return {k: torch.stack([item[k] for item in batch]) for k in batch[0]}


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def contrastive_loss(scores: torch.Tensor) -> torch.Tensor:
    """
    Symmetric in-batch InfoNCE loss (identical to CLIP pre-training objective).

    Given NxN score matrix S where S[i,j] = similarity(image_i, text_j):
      - Diagonal entries S[i,i] are positive (matched) pairs.
      - Off-diagonal entries are negatives (unmatched pairs in the batch).

    Formula:
        targets  = [0, 1, ..., N-1]
        L_i2t    = CrossEntropy(S,   targets)   # each image finds its text
        L_t2i    = CrossEntropy(S.T, targets)   # each text finds its image
        L        = 0.5 * (L_i2t + L_t2i)

    Assumption: batch pairs are unique (no duplicate images or captions),
    so off-diagonal pairs are true negatives. With 31K images this holds
    with overwhelming probability even for large batches.

    Args:
        scores: (N, N) float tensor of scaled cosine similarities.
    Returns:
        Scalar loss.
    """
    N = scores.size(0)
    targets = torch.arange(N, device=scores.device)
    loss_i2t = F.cross_entropy(scores,   targets)
    loss_t2i = F.cross_entropy(scores.T, targets)
    return 0.5 * (loss_i2t + loss_t2i)


# ---------------------------------------------------------------------------
# Training step: build score matrix
# ---------------------------------------------------------------------------

def batch_clip_scores(
    wrapper:   CLIPRetrievalWrapper,
    batch:     dict,
    use_amp:   bool,
    amp_dtype,
) -> torch.Tensor:
    """
    Builds the NxN score matrix for a training batch using CLIP's dual-encoder.

    This replaces the O(N^2) loop over (image_i, text_j) pairs that was needed
    for cross-encoder models (BLIP/ViLT). Here we only need:
      - 1 vision encoder forward pass  (all N images at once)
      - 1 text encoder forward pass    (all N texts at once)
      - 1 matrix multiply              (N,D) @ (D,N) -> (N,N)

    Total: O(N) forward passes vs O(N^2) for cross-encoders.
    This is why CLIP can use much larger batch sizes (N=64+ vs N<=8 for BLIP).

    Args:
        wrapper:   CLIPRetrievalWrapper
        batch:     dict with keys pixel_values, input_ids, attention_mask
        use_amp:   whether mixed precision is enabled
        amp_dtype: torch.bfloat16 or torch.float16

    Returns:
        scores: (N, N) float32 score matrix on the model's device.
    """
    device = wrapper.device
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        scores = wrapper.score_matrix(
            batch["pixel_values"],
            batch["input_ids"],
            batch["attention_mask"],
        )
    return scores


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    wrapper:   CLIPRetrievalWrapper,
    eval_data: Flickr30kEvalDataset,
    device,
    use_amp,
    amp_dtype,
) -> dict:
    """
    Computes Recall@1/5/10 for image->text and text->image retrieval.

    Strategy:
      1. Encode all images in batches  -> (N_img, D)
      2. Encode all captions in batches -> (N_cap, D)
      3. Build full score matrix S = image_feats @ text_feats.T * scale
         Shape: (N_img, N_cap)
      4. Image->Text R@K:
           For each image i, rank captions by S[i,:] descending.
           Hit if any ground-truth caption index appears in top K.
      5. Text->Image R@K:
           For each caption j, rank images by S[:,j] descending.
           Hit if the source image index (j // CAPTIONS_PER_IMAGE) is in top K.

    Unlike BLIP/ViLT evaluation (which loops over image x caption pairs with
    N^2 forward passes), this only needs O(N_img + N_cap) forward passes and
    one matmul.

    Returns dict with keys: i2t_r1, i2t_r5, i2t_r10, t2i_r1, t2i_r5, t2i_r10
    (all as percentages 0-100).
    """
    wrapper.model.eval()
    N_img = eval_data.n_images()
    N_cap = eval_data.n_captions()

    # ---- Encode all images ----
    print(f"  Encoding {N_img} images...", flush=True)
    all_image_feats = []
    for start in range(0, N_img, EVAL_BATCH_SIZE):
        imgs = eval_data.images[start : start + EVAL_BATCH_SIZE]
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            feats = wrapper.encode_images(imgs)  # (B, D)
        all_image_feats.append(feats)
    image_feats = torch.cat(all_image_feats, dim=0)  # (N_img, D)

    # ---- Encode all captions ----
    print(f"  Encoding {N_cap} captions...", flush=True)
    all_text_feats = []
    for start in range(0, N_cap, EVAL_BATCH_SIZE):
        caps = eval_data.captions[start : start + EVAL_BATCH_SIZE]
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            feats = wrapper.encode_texts(caps)   # (B, D)
        all_text_feats.append(feats)
    text_feats = torch.cat(all_text_feats, dim=0)  # (N_cap, D)

    # ---- Score matrix ----
    # Clamp logit_scale consistent with training
    logit_scale = wrapper.model.logit_scale.exp().clamp(max=100.0)
    S = logit_scale * (image_feats @ text_feats.T)  # (N_img, N_cap)

    # ---- Recall@K ----
    ks = [1, 5, 10]
    i2t_hits = {k: 0 for k in ks}
    for img_idx in range(N_img):
        ranked_caps = S[img_idx].argsort(descending=True).tolist()
        correct_caps = set(eval_data.img2caps[img_idx])
        for k in ks:
            if any(c in correct_caps for c in ranked_caps[:k]):
                i2t_hits[k] += 1

    t2i_hits = {k: 0 for k in ks}
    for cap_idx in range(N_cap):
        src_img = cap_idx // CAPTIONS_PER_IMAGE
        ranked_imgs = S[:, cap_idx].argsort(descending=True).tolist()
        for k in ks:
            if src_img in ranked_imgs[:k]:
                t2i_hits[k] += 1

    wrapper.model.train()
    return {
        "i2t_r1":  100.0 * i2t_hits[1]  / N_img,
        "i2t_r5":  100.0 * i2t_hits[5]  / N_img,
        "i2t_r10": 100.0 * i2t_hits[10] / N_img,
        "t2i_r1":  100.0 * t2i_hits[1]  / N_cap,
        "t2i_r5":  100.0 * t2i_hits[5]  / N_cap,
        "t2i_r10": 100.0 * t2i_hits[10] / N_cap,
    }


# ---------------------------------------------------------------------------
# SABER coverage validation
# ---------------------------------------------------------------------------

def validate_saber_coverage(model: CLIPModel):
    """
    Checks that every trainable parameter belongs to a module type that
    SaberKFAC can handle.

    CLIP's full module inventory:
      - nn.Conv2d          patch embedding (vision)
      - nn.Embedding       token embedding (text)
      - nn.Linear          all Q/K/V/out projections, MLP layers, final heads
      - nn.LayerNorm       pre/post-attention norms in both encoders

    NOT covered by SABER (and don't need to be -- no grad):
      - positional_embedding: a plain buffer in the vision transformer
      - text positional embedding: also a buffer

    Raises ValueError if any trainable param is outside the supported set.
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

    uncovered = [
        n for n, p in model.named_parameters()
        if p.requires_grad and id(p) not in supported
    ]

    # Some vision-text backbones expose standalone trainable params not bound to
    # SABER-tracked module types (e.g. CLIP/BLIP class embeddings, logit_scale).
    # These are safe: SaberKFAC.step() updates any still-unseen params via its
    # fallback momentum loop.
    allow_fallback_substrings = (
        "logit_scale",
        "class_embedding",
        "position_embedding",
    )
    uncovered = [
        u for u in uncovered
        if not any(tok in u for tok in allow_fallback_substrings)
    ]

    if uncovered:
        preview = ", ".join(uncovered[:8])
        if len(uncovered) > 8:
            preview += f", ... (+{len(uncovered) - 8} more)"
        raise ValueError(
            f"Unsupported trainable params ({len(uncovered)}): {preview}"
        )


# ---------------------------------------------------------------------------
# Optimizer builder
# ---------------------------------------------------------------------------

def build_optimizer(model: CLIPModel, opt_name: str):
    """
    Constructs the optimizer and returns (optimizer, hyperparams_dict).

    Supports "adamw", "saber" (KFAC + Bose), and "kfac" (plain KFAC).

    Note on logit_scale:
        CLIP's logit_scale is a free scalar parameter (not inside any nn.Module
        that SABER tracks). It will be updated by SABER's fallback plain-SGD
        loop at the end of step(), which is the correct behaviour -- we don't
        want second-order curvature applied to a scalar temperature.
    """
    if opt_name == "adamw":
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=ADAMW_LR, weight_decay=ADAMW_WEIGHT_DECAY,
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
            "lr": SABER_LR, "damping": SABER_DAMPING,
            "update_freq": SABER_UPDATE_FREQ, "momentum": SABER_MOMENTUM,
            "weight_decay": SABER_WEIGHT_DECAY, "warmup_steps": SABER_WARMUP_STEPS,
            "enable_bose": SABER_ENABLE_BOSE,
            "max_full_factor_dim": SABER_MAX_FULL_FACTOR_DIM,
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
            "lr": KFAC_LR, "damping": KFAC_DAMPING,
            "update_freq": KFAC_UPDATE_FREQ, "momentum": KFAC_MOMENTUM,
            "weight_decay": KFAC_WEIGHT_DECAY, "warmup_steps": KFAC_WARMUP_STEPS,
            "enable_bose": False,
            "max_full_factor_dim": KFAC_MAX_FULL_FACTOR_DIM,
        }
        return opt, hp

    raise ValueError(f"Unknown optimizer: {opt_name}")


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def run_training(wrapper, train_loader, eval_data, optimizer, device, profiler):
    """
    Trains CLIP with symmetric InfoNCE loss.

    Each step:
      1. Encode all N images -> (N, D)
      2. Encode all N texts  -> (N, D)
      3. Build NxN score matrix via matmul
      4. Compute symmetric cross-entropy loss on the diagonal
      5. Backward + optimizer step

    This is dramatically faster per step than the BLIP/ViLT N^2 loop,
    which is why BATCH_SIZE=16+ is feasible here vs BATCH_SIZE=4 there.
    """
    wrapper.model.train()
    optimizer.zero_grad(set_to_none=True)
    start = time.time()

    amp_dtype  = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(MIXED_PRECISION)
    use_amp    = amp_dtype is not None and device.type == "cuda"
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler     = torch.amp.GradScaler("cuda", enabled=use_scaler)

    train_losses           = []
    val_metrics_per_epoch  = []
    step_times             = []
    global_step            = 0
    running_loss           = 0.0

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            with profiler.phase("forward"):
                scores = batch_clip_scores(wrapper, batch, use_amp, amp_dtype)
                loss   = contrastive_loss(scores)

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
        print(f"Epoch {epoch} done ({epoch_time:.1f}s) -- running eval...")
        vm = evaluate(wrapper, eval_data, device, use_amp, amp_dtype)
        val_metrics_per_epoch.append(vm)
        print(
            f"  i2t  R@1={vm['i2t_r1']:.1f}  R@5={vm['i2t_r5']:.1f}  "
            f"R@10={vm['i2t_r10']:.1f}"
            f"  |  t2i  R@1={vm['t2i_r1']:.1f}  R@5={vm['t2i_r5']:.1f}  "
            f"R@10={vm['t2i_r10']:.1f}"
        )

    total_time = time.time() - start
    last = val_metrics_per_epoch[-1] if val_metrics_per_epoch else {}
    return {
        "train_losses":          train_losses,
        "val_metrics_per_epoch": val_metrics_per_epoch,
        "step_times":            step_times,
        "total_time":            total_time,
        **{f"final_{k}": v for k, v in last.items()},
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_results(all_results: dict):
    """Plots training loss and validation Recall@1 for all runs."""
    fig, (ax_loss, ax_recall) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("white")

    for run_key, metrics in all_results.items():
        parts = run_key.split("_", 1)
        opt   = parts[1] if len(parts) > 1 else parts[0]
        color = OPTIMIZER_COLORS.get(opt, "#888888")
        label = run_key.upper().replace("_", " ")

        tl = metrics.get("train_losses", [])
        if tl:
            ax_loss.plot(range(1, len(tl) + 1), tl,
                         color=color, linewidth=2.0, label=label)

        vm = metrics.get("val_metrics_per_epoch", [])
        if vm:
            epochs = range(1, len(vm) + 1)
            ax_recall.plot(epochs, [m["i2t_r1"] for m in vm],
                           color=color, linewidth=2.0, marker="o",
                           label=f"{label} I->T")
            ax_recall.plot(epochs, [m["t2i_r1"] for m in vm],
                           color=color, linewidth=2.0, marker="s", alpha=0.6,
                           label=f"{label} T->I")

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

    fig.suptitle("Flickr30k Retrieval: CLIP x Optimizer Comparison",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(SAVE_PLOT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nPlot saved -> {SAVE_PLOT}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_runtime_args():
    parser = argparse.ArgumentParser(
        description="Flickr30k CLIP retrieval fine-tuning"
    )
    add_profiler_cli_args(parser)
    return parser.parse_args()


def main():
    args    = parse_runtime_args()
    run_dir = prepare_run_dir("flickr_clip")
    print(f"Run directory: {run_dir}")

    global SAVE_PLOT, SAVE_METRICS
    SAVE_PLOT    = str(run_dir / "flickr_clip_comparison.png")
    SAVE_METRICS = str(run_dir / "flickr_clip_metrics.json")

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if DEVICE == "auto" else torch.device(DEVICE)
    )
    print(f"Device: {device}")

    print(f"Loading {DATASET_NAME}...")
    raw_train = load_dataset(DATASET_NAME, split="train")
    raw_val   = load_dataset(DATASET_NAME, split="validation")

    if MAX_TRAIN_SAMPLES is not None:
        raw_train = raw_train.select(range(min(MAX_TRAIN_SAMPLES, len(raw_train))))
    if MAX_VAL_SAMPLES is not None:
        raw_val = raw_val.select(range(min(MAX_VAL_SAMPLES, len(raw_val))))

    print(f"Train images: {len(raw_train):,}  Val images: {len(raw_val):,}")
    print(
        f"After expansion: ~{len(raw_train) * CAPTIONS_PER_IMAGE:,} train pairs, "
        f"~{len(raw_val) * CAPTIONS_PER_IMAGE:,} val captions"
    )

    eval_data = Flickr30kEvalDataset(raw_val)
    all_results = {}

    for model_type in MODELS_TO_RUN:   # currently just ["clip"]
        print(f"\n{'#' * 60}")
        print(f"  Model: CLIP  ({CLIP_CHECKPOINT})")
        print(f"{'#' * 60}")

        print(f"Loading {CLIP_CHECKPOINT}...")
        processor  = CLIPProcessor.from_pretrained(CLIP_CHECKPOINT)
        base_model = CLIPModel.from_pretrained(CLIP_CHECKPOINT).to(device)

        total     = sum(p.numel() for p in base_model.parameters())
        trainable = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
        print(f"Parameters: {total:,} total, {trainable:,} trainable")

        print("Building training dataset...")
        train_dataset = Flickr30kDataset(raw_train, processor)
        print(f"Train pairs: {len(train_dataset):,}")

        loader_kw = dict(
            collate_fn=collate_fn_clip,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY and device.type == "cuda",
        )
        if NUM_WORKERS > 0:
            loader_kw["prefetch_factor"] = PREFETCH_FACTOR

        train_loader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE,
            shuffle=True, drop_last=True, **loader_kw,
        )

        for opt_name in OPTIMIZERS_TO_RUN:
            run_key = f"clip_{opt_name}"
            print(f"\n{'=' * 60}")
            print(f"  Run: {run_key.upper()}")
            print(f"{'=' * 60}")

            torch.manual_seed(SEED)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(SEED)

            model              = copy.deepcopy(base_model)
            optimizer, hp      = build_optimizer(model, opt_name)
            wrapper            = CLIPRetrievalWrapper(model, processor, device)

            print("  Hyperparams:")
            for k, v in sorted(hp.items()):
                print(f"    {k}: {v}")

            profile_this = (
                args.enable_profiler
                and should_profile_optimizer(opt_name, args.profile_optimizer_names)
            )
            profiler = create_profiler_session(
                enabled=profile_this, device=device,
                run_dir=run_dir, label=run_key,
                config_path=args.profiler_config,
            )
            profiler.attach_optimizer(optimizer)

            metrics = run_training(
                wrapper, train_loader, eval_data, optimizer, device, profiler,
            )
            profiler.finalize()
            all_results[run_key] = metrics

            print(
                f"\n[{run_key}] I2T R@1 {metrics.get('final_i2t_r1', 0):.1f}% | "
                f"T2I R@1 {metrics.get('final_t2i_r1', 0):.1f}% | "
                f"Time {metrics['total_time']:.1f}s"
            )

            del model, optimizer, wrapper
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        del base_model, processor, train_dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- Summary table ----
    print(f"\n{'=' * 70}")
    print(
        f"  {'Run':<20} {'I2T R@1':>10} {'T2I R@1':>10} "
        f"{'I2T R@10':>10} {'Time':>10}"
    )
    print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    for key, m in all_results.items():
        print(
            f"  {key:<20} "
            f"{m.get('final_i2t_r1', 0):>9.1f}% "
            f"{m.get('final_t2i_r1', 0):>9.1f}% "
            f"{m.get('final_i2t_r10', 0):>9.1f}% "
            f"{m['total_time']:>9.1f}s"
        )
    print(f"{'=' * 70}")

    plot_results(all_results)

    with open(SAVE_METRICS, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Metrics saved -> {SAVE_METRICS}")


if __name__ == "__main__":
    main()

