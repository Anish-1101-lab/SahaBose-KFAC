"""
Text-Image Retrieval: SigLIP on Flickr30k
=========================================
Fine-tunes SigLIP on Flickr30k for bidirectional image-text retrieval.

This mirrors `src/train_text_retrieval.py`, but swaps the model family to
SigLIP. The optimizer stack stays the same; the main changes are model
loading, feature extraction, and coverage validation for SigLIP-specific
parameters.
"""

import argparse
import copy
import json
import time
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import SiglipModel, SiglipProcessor

import train_text_retrieval as clip_base
from profiler_toolbox import add_profiler_cli_args
from run_utils import prepare_run_dir


SIGLIP_CHECKPOINT = "google/siglip-base-patch16-224"
DATASET_NAME = clip_base.DATASET_NAME
MAX_TRAIN_SAMPLES = clip_base.MAX_TRAIN_SAMPLES
MAX_VAL_SAMPLES = clip_base.MAX_VAL_SAMPLES
CAPTIONS_PER_IMAGE = clip_base.CAPTIONS_PER_IMAGE
CAPTION_FIELD = clip_base.CAPTION_FIELD

EPOCHS = clip_base.EPOCHS
BATCH_SIZE = clip_base.BATCH_SIZE
EVAL_BATCH_SIZE = clip_base.EVAL_BATCH_SIZE
MIXED_PRECISION = clip_base.MIXED_PRECISION
LOG_INTERVAL = clip_base.LOG_INTERVAL

OPTIMIZERS_TO_RUN = clip_base.OPTIMIZERS_TO_RUN

ADAMW_LR = clip_base.ADAMW_LR
ADAMW_WEIGHT_DECAY = clip_base.ADAMW_WEIGHT_DECAY

SABER_LR = clip_base.SABER_LR
SABER_DAMPING = clip_base.SABER_DAMPING
SABER_UPDATE_FREQ = clip_base.SABER_UPDATE_FREQ
SABER_MOMENTUM = clip_base.SABER_MOMENTUM
SABER_WEIGHT_DECAY = clip_base.SABER_WEIGHT_DECAY
SABER_WARMUP_STEPS = clip_base.SABER_WARMUP_STEPS
SABER_MAX_FULL_FACTOR_DIM = clip_base.SABER_MAX_FULL_FACTOR_DIM
SABER_ENABLE_BOSE = clip_base.SABER_ENABLE_BOSE

KFAC_LR = clip_base.KFAC_LR
KFAC_DAMPING = clip_base.KFAC_DAMPING
KFAC_UPDATE_FREQ = clip_base.KFAC_UPDATE_FREQ
KFAC_MOMENTUM = clip_base.KFAC_MOMENTUM
KFAC_WEIGHT_DECAY = clip_base.KFAC_WEIGHT_DECAY
KFAC_WARMUP_STEPS = clip_base.KFAC_WARMUP_STEPS
KFAC_MAX_FULL_FACTOR_DIM = clip_base.KFAC_MAX_FULL_FACTOR_DIM

NUM_WORKERS = clip_base.NUM_WORKERS
PREFETCH_FACTOR = clip_base.PREFETCH_FACTOR
PIN_MEMORY = clip_base.PIN_MEMORY

SEED = clip_base.SEED
DEVICE = clip_base.DEVICE
SAVE_PLOT = "flickr_siglip_comparison.png"
SAVE_METRICS = "flickr_siglip_metrics.json"

OPTIMIZER_COLORS = clip_base.OPTIMIZER_COLORS


class Flickr30kSiglipDataset(Dataset):
    """
    Wraps AnyModal/flickr30k for SigLIP training.

    Each row (1 image, 5 captions) is expanded to 5 (image, caption) pairs.
    The processor decides the token length, so we read it from the tokenizer
    instead of hard-coding CLIP's 77-token context length.
    """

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


class SiglipRetrievalWrapper:
    """
    Feature extraction + score matrix helper for SigLIP.

    In the local Transformers version used by this repo, SigLIP's
    `get_image_features()` / `get_text_features()` return a
    BaseModelOutputWithPooling rather than the final embedding tensor.
    We therefore unwrap `pooler_output` manually and normalize it to match
    SigLIP's forward pass.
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
        img_f = self.get_image_features(pixel_values)
        txt_f = self.get_text_features(input_ids, attention_mask)
        scale = self.model.logit_scale.exp().clamp(max=100.0)
        scores = scale * (img_f @ txt_f.T)
        logit_bias = getattr(self.model, "logit_bias", None)
        if logit_bias is not None:
            scores = scores + logit_bias
        return scores

    def encode_images(self, images) -> torch.Tensor:
        enc = self.processor(images=images, return_tensors="pt")
        return self.get_image_features(enc["pixel_values"].to(self.device))

    def encode_texts(self, texts) -> torch.Tensor:
        enc = self.processor(
            text=texts,
            padding=True,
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


@torch.no_grad()
def run_recall_eval_siglip(
    wrapper: SiglipRetrievalWrapper,
    eval_data: clip_base.Flickr30kEvalDataset,
    device: torch.device,
    use_amp: bool,
    amp_dtype,
) -> dict:
    """
    SigLIP variant of Recall@K evaluation.
    """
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

    scale = wrapper.model.logit_scale.exp().clamp(max=100.0)
    scores = scale * (img_feats @ txt_feats.T)
    logit_bias = getattr(wrapper.model, "logit_bias", None)
    if logit_bias is not None:
        scores = scores + logit_bias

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


def validate_saber_coverage_siglip(model: SiglipModel):
    """
    Checks all trainable params are covered by SABER's registry or by the
    intentional fallback update path.
    """
    supported = set()
    for module in model.modules():
        if isinstance(
            module,
            (nn.Linear, nn.Conv2d, nn.LayerNorm, nn.Embedding, nn.MultiheadAttention),
        ):
            for name in ("weight", "bias", "in_proj_weight", "in_proj_bias"):
                param = getattr(module, name, None)
                if param is not None and getattr(param, "requires_grad", False):
                    supported.add(id(param))

    fallback = {
        "logit_scale",
        "logit_bias",
        "class_embedding",
        "position_embedding",
        "probe",
    }
    uncovered = [
        n
        for n, p in model.named_parameters()
        if p.requires_grad
        and id(p) not in supported
        and not any(tok in n for tok in fallback)
    ]
    if uncovered:
        preview = ", ".join(uncovered[:8])
        if len(uncovered) > 8:
            preview += f", ... (+{len(uncovered) - 8} more)"
        raise ValueError(f"Unsupported trainable params ({len(uncovered)}): {preview}")


class SiglipTrainer(clip_base.CLIPTrainer):
    """
    Reuses the retrieval Trainer flow, but swaps evaluation and the optimizer
    coverage check to SigLIP-aware versions.
    """

    def create_optimizer(self):
        if self.opt_name == "adamw":
            return super(clip_base.CLIPTrainer, self).create_optimizer()

        from saber_optim_loader import load_saber_kfac

        SaberKFAC = load_saber_kfac()

        if self.opt_name == "saber":
            validate_saber_coverage_siglip(self.model)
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

        raise ValueError(f"Unknown optimizer: {self.opt_name}")

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict,
        return_outputs: bool = False,
        num_items_in_batch=None,
    ):
        scores = self.wrapper.score_matrix(
            inputs["pixel_values"],
            inputs["input_ids"],
            inputs.get("attention_mask"),
        )
        loss = clip_base.contrastive_loss(scores)
        return (loss, scores) if return_outputs else loss

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix: str = "eval",
    ) -> dict:
        if self.eval_data is None:
            raise ValueError(
                "SiglipTrainer.evaluate requires eval_data (Flickr30kEvalDataset). "
                "Pass eval_data=... when constructing SiglipTrainer."
            )

        metrics = run_recall_eval_siglip(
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


def parse_runtime_args():
    parser = argparse.ArgumentParser(
        description="Flickr30k SigLIP retrieval fine-tuning (HF Trainer)"
    )
    add_profiler_cli_args(parser)
    return parser.parse_args()


def main():
    args = parse_runtime_args()
    run_dir = prepare_run_dir("flickr_siglip_trainer")
    print(f"Run directory: {run_dir}")

    save_plot = str(run_dir / "flickr_siglip_comparison.png")
    save_metrics = str(run_dir / "flickr_siglip_metrics.json")
    clip_base.SAVE_PLOT = save_plot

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
    eval_data = clip_base.Flickr30kEvalDataset(raw_val)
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

        training_args, hp = clip_base.build_training_args(opt_name, run_dir / run_key)
        print("  Hyperparams:")
        for k, v in sorted(hp.items()):
            print(f"    {k}: {v}")

        grad_norms: list[float] = []

        trainer = SiglipTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_data,
            data_collator=clip_base.collate_fn_clip,
            wrapper=wrapper,
            eval_data=eval_data,
            opt_name=opt_name,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            grad_norms=grad_norms,
        )

        vram_backend = clip_base.reset_vram_tracking(device)
        vram_start = clip_base.snapshot_vram_mb(device, vram_backend)

        start = time.time()
        trainer.train()
        total_time = time.time() - start

        final_metrics = trainer.evaluate()
        vram_end = clip_base.snapshot_vram_mb(device, vram_backend)
        peak_vram_mb = vram_end.get("peak_allocated_mb")
        if peak_vram_mb is None:
            peak_vram_mb = vram_end.get("current_allocated_mb")

        vram_suffix = (
            f"  Peak VRAM {peak_vram_mb:.1f} MB" if peak_vram_mb is not None else ""
        )
        diag_summary = clip_base.summarize_optimizer_diagnostics(trainer.optimizer)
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

    clip_base.plot_results(all_results)

    with open(save_metrics, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"Metrics saved -> {save_metrics}")


if __name__ == "__main__":
    main()
