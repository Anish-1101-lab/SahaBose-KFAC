"""
Text-Image Retrieval: SigLIP on Flickr30k.
Tracks train_loss, I2T/T2I Recall@1, and optimizer diagnostics (Max LogDet, Mean Kappa, Mean k*, Mean r_eff).
Follows the same reporting pattern as ag_news.py / snli.py / squad.py.
"""
import copy
import gc
import inspect
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import SiglipModel, SiglipProcessor, Trainer, TrainerCallback, TrainingArguments

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))
from sahabose_kfac import SahaboseKFAC
from utils import load_config

# ==============================================================================
# CONFIG — module-level defaults
# These constants are placeholders only. At runtime, main() loads the YAML
# specified via --config and overwrites every constant here using `global`
# declarations before any helper function or class method runs.
# To change values, edit configs/text_retrieval.yaml — not this block.
# ==============================================================================

OPTIMIZERS_TO_RUN = ["sgd"]

SIGLIP_CHECKPOINT = "google/siglip-base-patch16-224"
DATASET_NAME = "AnyModal/flickr30k"
MAX_TRAIN_SAMPLES = None
MAX_VAL_SAMPLES = 200
CAPTIONS_PER_IMAGE = 5
CAPTION_FIELD = "original_alt_text"

EPOCHS = 1
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
MIXED_PRECISION = "bf16"
LOG_INTERVAL = 2
SEED = 1

OUTPUT_DIR = "./text_retrieval_siglip_eval"

ADAMW_LR = 3e-5
ADAMW_WEIGHT_DECAY = 0.01

SGD_LR = 3e-5
SGD_MOMENTUM = 0.9
SGD_WEIGHT_DECAY = 0.01
SGD_NESTEROV = True

SAHABOSE_LR = 3e-6
SAHABOSE_DAMPING = 2.3
SAHABOSE_UPDATE_FREQ = 50
SAHABOSE_MOMENTUM = 0.9
SAHABOSE_WEIGHT_DECAY = 0.01
SAHABOSE_WARMUP_STEPS = 500
SAHABOSE_MAX_FULL_FACTOR_DIM = 1024
SAHABOSE_ENABLE_BOSE = True
SAHABOSE_LP_TAIL = 10.0
SAHABOSE_MASS_TARGET = 0.7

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

# ==============================================================================
# DIAGNOSTICS
# ==============================================================================


def aggregate_diagnostics(opt) -> dict:
    """Aggregate optimizer diagnostics — same contract as LLM scripts."""
    diagnostics = {
        "max_logdet": 0.0,
        "mean_kappa": 0.0,
        "mean_kstar": 0.0,
        "mean_reff": 0.0,
    }
    if opt is None or not hasattr(opt, "diagnostics_history"):
        return diagnostics
    history = opt.diagnostics_history
    if not history:
        return diagnostics
    if "factor_type" in history[0]:
        factors = [d for d in history if "_annealed" in (d.get("factor_type") or "")]
        if not factors:
            factors = [d for d in history if "_raw" in (d.get("factor_type") or "")]
    else:
        factors = history
    if not factors:
        return diagnostics
    diagnostics["max_logdet"] = max(d["log_det"] for d in factors)
    diagnostics["mean_kappa"] = sum(d["kappa"] for d in factors) / len(factors)
    diagnostics["mean_kstar"] = sum(d["k_star"] for d in factors) / len(factors)
    diagnostics["mean_reff"] = sum(d.get("reff", 0.0) for d in factors) / len(factors)
    return diagnostics


# ==============================================================================
# DATASET
# ==============================================================================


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


class Flickr30kEvalData:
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


def collate_fn_siglip(batch: list[dict]) -> dict:
    return {k: torch.stack([item[k] for item in batch]) for k in batch[0]}


# ==============================================================================
# SIGLIP LOSS + EVAL
# ==============================================================================


def siglip_pairwise_loss(logits: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(logits.size(0), device=logits.device)
    signs = -torch.ones_like(logits) + 2 * eye
    return (-torch.sum(F.logsigmoid(signs * logits), dim=-1)).mean()


def _unwrap_features(output) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    po = getattr(output, "pooler_output", None)
    if po is not None:
        return po
    if isinstance(output, tuple) and output:
        first = output[0]
        if isinstance(first, torch.Tensor):
            return first
    raise TypeError(f"Unexpected feature output type: {type(output)!r}")


@torch.no_grad()
def run_recall_eval(model: SiglipModel, processor: SiglipProcessor,
                    eval_data: Flickr30kEvalData, device: torch.device) -> dict:
    model.eval()
    max_len = getattr(processor.tokenizer, "model_max_length", 64)
    n_img = len(eval_data.images)
    n_cap = len(eval_data.captions)

    def encode_images(images):
        enc = processor(images=images, return_tensors="pt")
        out = model.get_image_features(pixel_values=enc["pixel_values"].to(device))
        return F.normalize(_unwrap_features(out), dim=-1)

    def encode_texts(texts):
        enc = processor(text=texts, padding="max_length", truncation=True,
                        max_length=max_len, return_tensors="pt")
        out = model.get_text_features(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc.get("attention_mask", None) and enc["attention_mask"].to(device),
        )
        return F.normalize(_unwrap_features(out), dim=-1)

    img_feats = torch.cat([encode_images(eval_data.images[s:s + EVAL_BATCH_SIZE])
                           for s in range(0, n_img, EVAL_BATCH_SIZE)])
    txt_feats = torch.cat([encode_texts(eval_data.captions[s:s + EVAL_BATCH_SIZE])
                           for s in range(0, n_cap, EVAL_BATCH_SIZE)])

    scores = (img_feats @ txt_feats.T) * model.logit_scale.exp()
    lb = getattr(model, "logit_bias", None)
    if lb is not None:
        scores = scores + lb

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

    model.train()
    return {
        "i2t_r1": 100.0 * i2t_hits[1] / n_img,
        "i2t_r5": 100.0 * i2t_hits[5] / n_img,
        "i2t_r10": 100.0 * i2t_hits[10] / n_img,
        "t2i_r1": 100.0 * t2i_hits[1] / n_cap,
        "t2i_r5": 100.0 * t2i_hits[5] / n_cap,
        "t2i_r10": 100.0 * t2i_hits[10] / n_cap,
    }


# ==============================================================================
# CHECKPOINT CALLBACK
# ==============================================================================


class CheckpointCallback(TrainerCallback):
    """Saves model weights at the midpoint and end of training."""

    def __init__(self, model, output_dir: str):
        self.model = model
        self.output_dir = output_dir
        self._total_steps: int | None = None
        self._mid_saved = False

    def on_train_begin(self, args, state, control, **kwargs):
        self._total_steps = state.max_steps
        print(
            f"\n[Checkpoint] Training for {self._total_steps} steps. "
            f"Mid-checkpoint at step {self._total_steps // 2}."
        )
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if self._mid_saved or self._total_steps is None:
            return control
        if state.global_step >= self._total_steps // 2:
            save_path = os.path.join(self.output_dir, "checkpoint_mid")
            self.model.save_pretrained(save_path)
            print(
                f"\n[Checkpoint] Mid-training weights saved "
                f"(step {state.global_step}/{self._total_steps}) -> {save_path}"
            )
            self._mid_saved = True
        return control

    def on_train_end(self, args, state, control, **kwargs):
        save_path = os.path.join(self.output_dir, "checkpoint_final")
        self.model.save_pretrained(save_path)
        print(
            f"\n[Checkpoint] Final weights saved "
            f"(step {state.global_step}) -> {save_path}"
        )
        return control


# ==============================================================================
# SIGLIP TRAINER (custom compute_loss)
# ==============================================================================


class SiglipTrainer(Trainer):
    def __init__(self, *args, model_ref: SiglipModel, opt_name: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_ref = model_ref
        self.opt_name = opt_name
        self.train_losses: list[float] = []

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        text_out = model.get_text_features(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
        )
        img_out = model.get_image_features(pixel_values=inputs["pixel_values"])
        txt_feats = F.normalize(_unwrap_features(text_out), dim=-1)
        img_feats = F.normalize(_unwrap_features(img_out), dim=-1)
        logits = txt_feats @ img_feats.T
        logits = logits * model.logit_scale.exp()
        lb = getattr(model, "logit_bias", None)
        if lb is not None:
            logits = logits + lb
        loss = siglip_pairwise_loss(logits)
        return (loss, {"logits": logits}) if return_outputs else loss

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.train_losses.append(float(logs["loss"]))
        return control

    def create_optimizer(self):
        if self.opt_name == "adamw":
            return super().create_optimizer()
        if self.opt_name == "sgd":
            self.optimizer = torch.optim.SGD(
                [p for p in self.model.parameters() if p.requires_grad],
                lr=SGD_LR, momentum=SGD_MOMENTUM, weight_decay=SGD_WEIGHT_DECAY,
                nesterov=SGD_NESTEROV,
            )
            return self.optimizer
        if self.opt_name == "sahabose":
            self.optimizer = SahaboseKFAC(
                self.model,
                lr=SAHABOSE_LR, damping=SAHABOSE_DAMPING, lp_tail=SAHABOSE_LP_TAIL,
                mass_target=SAHABOSE_MASS_TARGET, update_freq=SAHABOSE_UPDATE_FREQ,
                momentum=SAHABOSE_MOMENTUM, weight_decay=SAHABOSE_WEIGHT_DECAY,
                warmup_steps=SAHABOSE_WARMUP_STEPS, enable_bose=SAHABOSE_ENABLE_BOSE,
                max_full_factor_dim=SAHABOSE_MAX_FULL_FACTOR_DIM,
                trainable_only=True, lora_only=False,
                enable_diagnostics=True, diagnostics_interval=SAHABOSE_UPDATE_FREQ,
            )
        elif self.opt_name == "kfac":
            self.optimizer = SahaboseKFAC(
                self.model,
                lr=KFAC_LR, damping=KFAC_DAMPING, update_freq=KFAC_UPDATE_FREQ,
                momentum=KFAC_MOMENTUM, weight_decay=KFAC_WEIGHT_DECAY,
                warmup_steps=KFAC_WARMUP_STEPS, enable_bose=False,
                max_full_factor_dim=KFAC_MAX_FULL_FACTOR_DIM,
                trainable_only=True, lora_only=False,
                enable_diagnostics=True, diagnostics_interval=KFAC_UPDATE_FREQ,
            )
        elif self.opt_name == "shampoo":
            from optims.shampoo import Shampoo
            self.optimizer = Shampoo(
                [p for p in self.model.parameters() if p.requires_grad],
                lr=SHAMPOO_LR, momentum=SHAMPOO_MOMENTUM, weight_decay=SHAMPOO_WEIGHT_DECAY,
                update_freq=SHAMPOO_UPDATE_FREQ, epsilon=SHAMPOO_EPSILON,
                max_full_factor_dim=SHAMPOO_MAX_FULL_FACTOR_DIM,
                enable_diagnostics=True, diagnostics_interval=SHAMPOO_UPDATE_FREQ,
            )
        elif self.opt_name == "ekfac":
            from optims.ekfac import EKFAC
            self.optimizer = EKFAC(
                self.model,
                lr=EKFAC_LR, momentum=EKFAC_MOMENTUM, weight_decay=EKFAC_WEIGHT_DECAY,
                update_freq=EKFAC_UPDATE_FREQ, epsilon=EKFAC_EPSILON,
                max_full_factor_dim=EKFAC_MAX_FULL_FACTOR_DIM,
                trainable_only=True,
                enable_diagnostics=True, diagnostics_interval=EKFAC_UPDATE_FREQ,
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.opt_name}")
        return self.optimizer


# ==============================================================================
# TRAINING ARGS
# ==============================================================================


def build_training_args(opt_name: str, run_dir: str) -> TrainingArguments:
    # All *_LR, EPOCHS, BATCH_SIZE, etc. are module-level constants injected
    # from the YAML config by main() before this function is first called.
    # Second-order methods (sahabose/kfac/ekfac/shampoo) use a constant LR
    # schedule — cosine decay would kill curvature benefit on short runs.
    params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "evaluation_strategy" if "evaluation_strategy" in params else "eval_strategy"
    is_second_order = opt_name in {"sahabose", "kfac", "ekfac", "shampoo"}
    bf16 = MIXED_PRECISION == "bf16"
    lr_map = {"adamw": ADAMW_LR, "sgd": SGD_LR, "sahabose": SAHABOSE_LR, "kfac": KFAC_LR,
              "ekfac": EKFAC_LR, "shampoo": SHAMPOO_LR}
    common = dict(
        output_dir=run_dir,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        learning_rate=lr_map[opt_name],
        bf16=bf16,
        logging_strategy="steps",
        logging_steps=LOG_INTERVAL,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        label_names=[],
        max_grad_norm=0.0,
        seed=SEED,
        lr_scheduler_type="constant" if is_second_order else "cosine",
    )
    common[eval_key] = "no"
    if opt_name == "adamw":
        common["weight_decay"] = ADAMW_WEIGHT_DECAY
    elif opt_name == "sgd":
        common["weight_decay"] = SGD_WEIGHT_DECAY
    return TrainingArguments(**common)


# ==============================================================================
# RUN TRAINING
# ==============================================================================


def run_training_for_optimizer(
    opt_name: str, model: SiglipModel, processor: SiglipProcessor,
    train_dataset, eval_data: Flickr30kEvalData, device: torch.device
) -> dict:
    print(f"\n{'=' * 60}")
    print(f"RUNNING OPTIMIZER: {opt_name}")
    print(f"{'=' * 60}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    run_dir = os.path.join(OUTPUT_DIR, opt_name)
    os.makedirs(run_dir, exist_ok=True)
    training_args = build_training_args(opt_name, run_dir)

    ckpt_cb = CheckpointCallback(model, run_dir)
    trainer = SiglipTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collate_fn_siglip,
        callbacks=[ckpt_cb],
        model_ref=model,
        opt_name=opt_name,
    )

    t0 = time.time()
    trainer.train()
    total_time = time.time() - t0

    recall_metrics = run_recall_eval(model, processor, eval_data, device)

    peak_mem = 0.0
    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)

    train_losses = [
        entry["loss"] for entry in trainer.state.log_history if "loss" in entry
    ]
    final_train_loss = train_losses[-1] if train_losses else None

    diag = aggregate_diagnostics(trainer.optimizer)
    return {
        "time": total_time,
        "peak_mem": peak_mem,
        "train_loss": final_train_loss,
        "train_losses": train_losses,
        "i2t_r1": recall_metrics["i2t_r1"],
        "t2i_r1": recall_metrics["t2i_r1"],
        "i2t_r10": recall_metrics["i2t_r10"],
        "t2i_r10": recall_metrics["t2i_r10"],
        "diagnostics": diag,
        "checkpoint_mid": os.path.join(run_dir, "checkpoint_mid"),
        "checkpoint_final": os.path.join(run_dir, "checkpoint_final"),
    }


# ==============================================================================
# MAIN
# ==============================================================================


def main():
    import argparse as _argparse
    _p = _argparse.ArgumentParser(description="SigLIP text-image retrieval on Flickr30k")
    _p.add_argument("--config", required=True, metavar="PATH",
                    help="Path to YAML config file (e.g. configs/text_retrieval.yaml)")
    _cfg = load_config(_p.parse_args().config)

    # Inject config values into module-level constants so all
    # helper functions and the SiglipTrainer class pick them up.
    global OPTIMIZERS_TO_RUN, OUTPUT_DIR, SEED
    global SIGLIP_CHECKPOINT, DATASET_NAME, CAPTION_FIELD, CAPTIONS_PER_IMAGE
    global MAX_TRAIN_SAMPLES, MAX_VAL_SAMPLES
    global EPOCHS, BATCH_SIZE, EVAL_BATCH_SIZE, MIXED_PRECISION, LOG_INTERVAL
    global ADAMW_LR, ADAMW_WEIGHT_DECAY
    global SGD_LR, SGD_MOMENTUM, SGD_WEIGHT_DECAY, SGD_NESTEROV
    global SAHABOSE_LR, SAHABOSE_DAMPING, SAHABOSE_UPDATE_FREQ, SAHABOSE_MOMENTUM
    global SAHABOSE_WEIGHT_DECAY, SAHABOSE_WARMUP_STEPS, SAHABOSE_MAX_FULL_FACTOR_DIM
    global SAHABOSE_ENABLE_BOSE, SAHABOSE_LP_TAIL, SAHABOSE_MASS_TARGET
    global KFAC_LR, KFAC_DAMPING, KFAC_UPDATE_FREQ, KFAC_MOMENTUM, KFAC_WEIGHT_DECAY
    global KFAC_WARMUP_STEPS, KFAC_MAX_FULL_FACTOR_DIM
    global SHAMPOO_LR, SHAMPOO_MOMENTUM, SHAMPOO_WEIGHT_DECAY, SHAMPOO_UPDATE_FREQ
    global SHAMPOO_EPSILON, SHAMPOO_MAX_FULL_FACTOR_DIM
    global EKFAC_LR, EKFAC_MOMENTUM, EKFAC_WEIGHT_DECAY, EKFAC_UPDATE_FREQ
    global EKFAC_EPSILON, EKFAC_MAX_FULL_FACTOR_DIM

    OPTIMIZERS_TO_RUN          = _cfg.optimizers_to_run
    OUTPUT_DIR                 = _cfg.output_dir
    SEED                       = _cfg.seed
    SIGLIP_CHECKPOINT          = _cfg.siglip_checkpoint
    DATASET_NAME               = _cfg.dataset_name
    CAPTION_FIELD              = _cfg.caption_field
    CAPTIONS_PER_IMAGE         = _cfg.captions_per_image
    MAX_TRAIN_SAMPLES          = _cfg.max_train_samples
    MAX_VAL_SAMPLES            = _cfg.max_val_samples
    EPOCHS                     = _cfg.epochs
    BATCH_SIZE                 = _cfg.batch_size
    EVAL_BATCH_SIZE            = _cfg.eval_batch_size
    MIXED_PRECISION            = _cfg.mixed_precision
    LOG_INTERVAL               = _cfg.log_interval
    ADAMW_LR                   = _cfg.adamw_lr
    ADAMW_WEIGHT_DECAY         = _cfg.adamw_weight_decay
    SGD_LR                     = _cfg.sgd_lr
    SGD_MOMENTUM               = _cfg.sgd_momentum
    SGD_WEIGHT_DECAY           = _cfg.sgd_weight_decay
    SGD_NESTEROV               = _cfg.sgd_nesterov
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
    EKFAC_LR                   = _cfg.ekfac_lr
    EKFAC_MOMENTUM             = _cfg.ekfac_momentum
    EKFAC_WEIGHT_DECAY         = _cfg.ekfac_weight_decay
    EKFAC_UPDATE_FREQ          = _cfg.ekfac_update_freq
    EKFAC_EPSILON              = _cfg.ekfac_epsilon
    EKFAC_MAX_FULL_FACTOR_DIM  = _cfg.ekfac_max_full_factor_dim

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading {DATASET_NAME}...")
    raw_train = load_dataset(DATASET_NAME, split="train")
    raw_val = load_dataset(DATASET_NAME, split="validation")
    if MAX_TRAIN_SAMPLES is not None:
        raw_train = raw_train.select(range(min(MAX_TRAIN_SAMPLES, len(raw_train))))
    if MAX_VAL_SAMPLES is not None:
        raw_val = raw_val.select(range(min(MAX_VAL_SAMPLES, len(raw_val))))
    print(f"Train: {len(raw_train):,} images | Val: {len(raw_val):,} images")

    print(f"Loading {SIGLIP_CHECKPOINT}...")
    processor = SiglipProcessor.from_pretrained(SIGLIP_CHECKPOINT)
    base_model = SiglipModel.from_pretrained(SIGLIP_CHECKPOINT).to(device)
    total = sum(p.numel() for p in base_model.parameters())
    trainable = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
    print(f"Parameters: {total:,} total, {trainable:,} trainable")

    train_dataset = Flickr30kSiglipDataset(raw_train, processor)
    eval_data = Flickr30kEvalData(raw_val)
    print(f"Train pairs: {len(train_dataset):,}")

    results = {}
    for opt_name in OPTIMIZERS_TO_RUN:
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

        model = copy.deepcopy(base_model)
        res = run_training_for_optimizer(opt_name, model, processor, train_dataset, eval_data, device)
        results[opt_name] = res

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- Final Report ---
    W = 130
    print("\n" + "=" * W)
    print(
        f"{'Optimizer':<12} | {'TrainLoss':<10} | {'I2T R@1':>8} | {'T2I R@1':>8} | "
        f"{'I2T R@10':>9} | {'MaxLogDet':<10} | {'MeanKappa':<10} | "
        f"{'Meank*':<8} | {'MeanReff':<10} | {'Time(s)':<10}"
    )
    print("-" * W)
    for opt_name in OPTIMIZERS_TO_RUN:
        r = results[opt_name]
        d = r["diagnostics"]
        tl = f"{r['train_loss']:.4f}" if r["train_loss"] is not None else "n/a"
        print(
            f"{opt_name:<12} | {tl:<10} | {r['i2t_r1']:>7.1f}% | {r['t2i_r1']:>7.1f}% | "
            f"{r['i2t_r10']:>8.1f}% | {d['max_logdet']:<10.2f} | {d['mean_kappa']:<10.2f} | "
            f"{d['mean_kstar']:<8.2f} | {d['mean_reff']:<10.2f} | {r['time']:<10.1f}"
        )
    print("=" * W)

    print("\n--- Checkpoint Paths ---")
    for opt_name in OPTIMIZERS_TO_RUN:
        r = results[opt_name]
        print(
            f"  {opt_name:<12}  mid -> {r['checkpoint_mid']}"
            f"\n  {'':12}  end -> {r['checkpoint_final']}"
        )


if __name__ == "__main__":
    main()
