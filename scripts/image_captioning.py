"""
Image Captioning: BLIP on Flickr30k (full fine-tune).
Tracks train_loss, BLEU-4, and optimizer diagnostics (Max LogDet, Mean Kappa, Mean k*, Mean r_eff).
Saves full model checkpoints at mid-training and end of training.
"""

import argparse
import gc
import os
import sys
import time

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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from sahabose_kfac import SahaboseKFAC

# ==============================================================================
# ARGS
# ==============================================================================


def parse_args():
    p = argparse.ArgumentParser(
        description="Fine-tune BLIP on Flickr30k (full fine-tune)"
    )

    # Run
    p.add_argument(
        "--optimizers",
        nargs="+",
        default=["sgd"],
        choices=["adamw", "sgd", "sahabose", "kfac", "shampoo"],
        help="One or more optimizers to benchmark",
    )
    p.add_argument("--output-dir", default="./image_captioning_results")
    p.add_argument("--seed", type=int, default=1)

    # Model / dataset
    p.add_argument(
        "--model-checkpoint", default="Salesforce/blip-image-captioning-base"
    )
    p.add_argument("--dataset-name", default="AnyModal/flickr30k")
    p.add_argument("--caption-field", default="original_alt_text")
    p.add_argument("--captions-per-image", type=int, default=5)
    p.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Cap on training images (None = use all)",
    )
    p.add_argument("--max-val-samples", type=int, default=500)
    p.add_argument("--max-caption-length", type=int, default=64)

    # Training loop
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=3)
    p.add_argument("--mixed-precision", choices=["no", "fp16", "bf16"], default="bf16")
    p.add_argument("--log-interval", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument(
        "--no-pin-memory",
        action="store_true",
        help="Disable DataLoader pin_memory (useful on CPU or MPS)",
    )

    # Generation / BLEU eval
    p.add_argument(
        "--eval-gen-samples",
        type=int,
        default=200,
        help="Number of val images to decode for BLEU scoring",
    )
    p.add_argument("--max-new-tokens", type=int, default=30)
    p.add_argument("--num-beams", type=int, default=3)

    # AdamW
    p.add_argument("--adamw-lr", type=float, default=2e-5)
    p.add_argument("--adamw-weight-decay", type=float, default=0.01)

    # SGD
    p.add_argument("--sgd-lr", type=float, default=2e-5)
    p.add_argument("--sgd-momentum", type=float, default=0.9)
    p.add_argument("--sgd-weight-decay", type=float, default=0.01)
    p.add_argument(
        "--no-sgd-nesterov",
        action="store_true",
        help="Disable Nesterov momentum for SGD",
    )

    # SAHABOSE-KFAC
    p.add_argument("--sahabose-lr", type=float, default=5e-6)
    p.add_argument("--sahabose-damping", type=float, default=0.01)
    p.add_argument("--sahabose-update-freq", type=int, default=20)
    p.add_argument("--sahabose-momentum", type=float, default=0.9)
    p.add_argument("--sahabose-weight-decay", type=float, default=0.01)
    p.add_argument("--sahabose-warmup-steps", type=int, default=500)
    p.add_argument("--sahabose-max-full-factor-dim", type=int, default=1024)
    p.add_argument(
        "--sahabose-enable-bose",
        action="store_true",
        help="Enable Bose curvature condensation (off by default for ablation)",
    )
    p.add_argument("--sahabose-lp-tail", type=float, default=10.0)
    p.add_argument("--sahabose-mass-target", type=float, default=0.7)

    # Vanilla KFAC (SAHABOSE with Bose disabled)
    p.add_argument("--kfac-lr", type=float, default=5e-6)
    p.add_argument("--kfac-damping", type=float, default=0.01)
    p.add_argument("--kfac-update-freq", type=int, default=20)
    p.add_argument("--kfac-momentum", type=float, default=0.9)
    p.add_argument("--kfac-weight-decay", type=float, default=0.01)
    p.add_argument("--kfac-warmup-steps", type=int, default=500)
    p.add_argument("--kfac-max-full-factor-dim", type=int, default=1024)

    # Shampoo
    p.add_argument("--shampoo-lr", type=float, default=5e-6)
    p.add_argument("--shampoo-momentum", type=float, default=0.9)
    p.add_argument("--shampoo-weight-decay", type=float, default=0.01)
    p.add_argument("--shampoo-update-freq", type=int, default=20)
    p.add_argument("--shampoo-epsilon", type=float, default=1e-4)
    p.add_argument("--shampoo-max-full-factor-dim", type=int, default=1024)

    return p.parse_args()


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


class Flickr30kCaptionDataset(Dataset):
    def __init__(self, hf_dataset, processor, args):
        self.processor = processor
        self.max_caption_length = args.max_caption_length
        self.pairs: list[tuple] = []
        for item in hf_dataset:
            img = item["image"].convert("RGB")
            for cap in item[args.caption_field][: args.captions_per_image]:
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
            max_length=self.max_caption_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"][0]
        attention_mask = enc["attention_mask"][0]
        pixel_values = enc["pixel_values"][0]
        labels = input_ids.clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "labels": labels,
        }


class Flickr30kEvalData:
    def __init__(self, hf_dataset, args):
        self.images: list = []
        self.references: list[list[str]] = []
        for item in hf_dataset:
            self.images.append(item["image"].convert("RGB"))
            self.references.append(item[args.caption_field][: args.captions_per_image])


def collate_fn(batch: list[dict]) -> dict:
    return {k: torch.stack([item[k] for item in batch]) for k in batch[0]}


# ==============================================================================
# BLEU EVALUATION
# ==============================================================================


@torch.no_grad()
def compute_bleu(
    model, processor, eval_data: Flickr30kEvalData, device, use_amp, amp_dtype, args
) -> dict:
    try:
        import sacrebleu
    except ImportError:
        print("  sacrebleu not installed -> skipping BLEU. pip install sacrebleu")
        return {"bleu1": 0.0, "bleu2": 0.0, "bleu3": 0.0, "bleu4": 0.0}

    model.eval()
    n = min(args.eval_gen_samples, len(eval_data.images))
    hypotheses: list[str] = []

    for img_idx in range(n):
        enc = processor(images=eval_data.images[img_idx], return_tensors="pt").to(
            device
        )
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out_ids = model.generate(
                pixel_values=enc["pixel_values"],
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
                no_repeat_ngram_size=2,
                length_penalty=0.8,
                early_stopping=True,
            )
        hypotheses.append(processor.decode(out_ids[0], skip_special_tokens=True))

    refs_transposed = [
        [eval_data.references[i][ref_idx] for i in range(n)]
        for ref_idx in range(args.captions_per_image)
    ]
    bleu_scores = {
        f"bleu{ng}": sacrebleu.metrics.BLEU(max_ngram_order=ng)
        .corpus_score(hypotheses, refs_transposed)
        .score
        for ng in range(1, 5)
    }
    model.train()
    return bleu_scores


# ==============================================================================
# CALLBACKS
# ==============================================================================


class CaptionCallback(TrainerCallback):
    def __init__(self, model, processor, eval_data, device, use_amp, amp_dtype, args):
        self.model = model
        self.processor = processor
        self.eval_data = eval_data
        self.device = device
        self.use_amp = use_amp
        self.amp_dtype = amp_dtype
        self.args = args
        self.train_losses: list[float] = []
        self.bleu_scores: list[dict] = []
        self.peak_memory: float = 0.0

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.train_losses.append(float(logs["loss"]))
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            mem = torch.cuda.max_memory_allocated() / (1024**2)
            if mem > self.peak_memory:
                self.peak_memory = mem
        return control

    def on_epoch_end(self, args, state, control, **kwargs):
        print(f"\n  Computing BLEU on {self.args.eval_gen_samples} val images...")
        scores = compute_bleu(
            self.model,
            self.processor,
            self.eval_data,
            self.device,
            self.use_amp,
            self.amp_dtype,
            self.args,
        )
        self.bleu_scores.append(scores)
        print(
            f"  BLEU-1={scores['bleu1']:.1f}  BLEU-2={scores['bleu2']:.1f}  "
            f"BLEU-3={scores['bleu3']:.1f}  BLEU-4={scores['bleu4']:.1f}"
        )
        return control


class AdapterCheckpointCallback(TrainerCallback):
    """Saves model weights at the midpoint and at the end of training."""

    def __init__(self, model, output_dir: str):
        self.model = model
        self.output_dir = output_dir
        self._total_steps: int | None = None
        self._mid_saved = False

    def on_train_begin(self, args, state, control, **kwargs):
        self._total_steps = state.max_steps
        mid = self._total_steps // 2
        print(
            f"\n[AdapterCheckpoint] Training for {self._total_steps} steps. "
            f"Mid-checkpoint at step {mid}."
        )
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if self._mid_saved or self._total_steps is None:
            return control
        if state.global_step >= self._total_steps // 2:
            save_path = os.path.join(self.output_dir, "checkpoint_mid")
            self.model.save_pretrained(save_path)
            print(
                f"\n[AdapterCheckpoint] Mid-training checkpoint saved "
                f"(step {state.global_step}/{self._total_steps}) -> {save_path}"
            )
            self._mid_saved = True
        return control

    def on_train_end(self, args, state, control, **kwargs):
        save_path = os.path.join(self.output_dir, "checkpoint_final")
        self.model.save_pretrained(save_path)
        print(
            f"\n[AdapterCheckpoint] Final checkpoint saved "
            f"(step {state.global_step}) -> {save_path}"
        )
        return control


# ==============================================================================
# MODEL
# ==============================================================================


def build_model(device: torch.device, bf16: bool, args):
    model = BlipForConditionalGeneration.from_pretrained(
        args.model_checkpoint,
        torch_dtype=torch.bfloat16 if bf16 else torch.float32,
    ).to(device)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {total:,} || all params: {total:,} || trainable%: 100.00")
    return model


# ==============================================================================
# OPTIMIZER
# ==============================================================================


def get_optimizer(opt_name: str, model, args):
    trainable = [p for p in model.parameters() if p.requires_grad]
    if opt_name == "adamw":
        return torch.optim.AdamW(
            trainable,
            lr=args.adamw_lr,
            weight_decay=args.adamw_weight_decay,
        )
    if opt_name == "sgd":
        return torch.optim.SGD(
            trainable,
            lr=args.sgd_lr,
            momentum=args.sgd_momentum,
            weight_decay=args.sgd_weight_decay,
            nesterov=not args.no_sgd_nesterov,
        )
    if opt_name == "sahabose":
        return SahaboseKFAC(
            model,
            lr=args.sahabose_lr,
            damping=args.sahabose_damping,
            lp_tail=args.sahabose_lp_tail,
            mass_target=args.sahabose_mass_target,
            update_freq=args.sahabose_update_freq,
            momentum=args.sahabose_momentum,
            weight_decay=args.sahabose_weight_decay,
            warmup_steps=args.sahabose_warmup_steps,
            enable_bose=args.sahabose_enable_bose,
            max_full_factor_dim=args.sahabose_max_full_factor_dim,
            enable_diagnostics=True,
            diagnostics_interval=args.sahabose_update_freq,
        )
    if opt_name == "kfac":
        return SahaboseKFAC(
            model,
            lr=args.kfac_lr,
            damping=args.kfac_damping,
            update_freq=args.kfac_update_freq,
            momentum=args.kfac_momentum,
            weight_decay=args.kfac_weight_decay,
            warmup_steps=args.kfac_warmup_steps,
            enable_bose=False,
            max_full_factor_dim=args.kfac_max_full_factor_dim,
            enable_diagnostics=True,
            diagnostics_interval=args.kfac_update_freq,
        )
    if opt_name == "shampoo":
        from optims.shampoo import Shampoo

        return Shampoo(
            trainable,
            lr=args.shampoo_lr,
            momentum=args.shampoo_momentum,
            weight_decay=args.shampoo_weight_decay,
            update_freq=args.shampoo_update_freq,
            epsilon=args.shampoo_epsilon,
            max_full_factor_dim=args.shampoo_max_full_factor_dim,
        )
    raise ValueError(f"Unknown optimizer: {opt_name!r}")


# ==============================================================================
# TRAINING
# ==============================================================================


def run_training_for_optimizer(
    opt_name: str, model, processor, train_dataset, eval_data, device, args
) -> dict:
    print(f"\n{'=' * 60}")
    print(f"RUNNING OPTIMIZER: {opt_name}")
    print(f"{'=' * 60}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(
        args.mixed_precision
    )
    use_amp = amp_dtype is not None and device.type == "cuda"
    bf16 = args.mixed_precision == "bf16" and device.type == "cuda"
    fp16 = args.mixed_precision == "fp16" and device.type == "cuda"

    is_second_order = opt_name in {"sahabose", "kfac", "shampoo"}
    lr_map = {
        "adamw": args.adamw_lr,
        "sgd": args.sgd_lr,
        "sahabose": args.sahabose_lr,
        "kfac": args.kfac_lr,
        "shampoo": args.shampoo_lr,
    }
    wd_map = {
        "adamw": args.adamw_weight_decay,
        "sgd": args.sgd_weight_decay,
        "sahabose": args.sahabose_weight_decay,
        "kfac": args.kfac_weight_decay,
        "shampoo": args.shampoo_weight_decay,
    }

    warmup_steps_count = (
        0
        if is_second_order
        else int(
            0.06
            * (len(train_dataset) // (args.batch_size * args.grad_accum))
            * args.epochs
        )
    )

    out_dir = os.path.join(args.output_dir, opt_name)
    os.makedirs(out_dir, exist_ok=True)

    pin_memory = (not args.no_pin_memory) and device.type == "cuda"

    training_args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=lr_map[opt_name],
        weight_decay=wd_map[opt_name],
        lr_scheduler_type="constant" if is_second_order else "cosine",
        warmup_steps=warmup_steps_count,
        logging_steps=args.log_interval,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        bf16=bf16,
        fp16=fp16,
        dataloader_num_workers=args.num_workers,
        dataloader_prefetch_factor=2 if args.num_workers > 0 else None,
        dataloader_pin_memory=pin_memory,
        dataloader_drop_last=True,
        gradient_checkpointing=False,
        remove_unused_columns=False,
    )

    opt = get_optimizer(opt_name, model, args)
    caption_cb = CaptionCallback(
        model, processor, eval_data, device, use_amp, amp_dtype, args
    )
    adapter_cb = AdapterCheckpointCallback(model, out_dir)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collate_fn,
        callbacks=[caption_cb, adapter_cb],
        optimizers=(opt, None),
    )

    t0 = time.time()
    train_out = trainer.train()
    total_time = time.time() - t0

    diag = aggregate_diagnostics(opt)
    final_bleu4 = caption_cb.bleu_scores[-1]["bleu4"] if caption_cb.bleu_scores else 0.0
    final_bleu1 = caption_cb.bleu_scores[-1]["bleu1"] if caption_cb.bleu_scores else 0.0
    return {
        "time": total_time,
        "peak_mem": caption_cb.peak_memory,
        "train_loss": getattr(train_out, "training_loss", None),
        "train_losses": caption_cb.train_losses,
        "bleu4": final_bleu4,
        "bleu1": final_bleu1,
        "bleu_scores": caption_cb.bleu_scores,
        "diagnostics": diag,
        "checkpoint_mid": os.path.join(out_dir, "checkpoint_mid"),
        "checkpoint_final": os.path.join(out_dir, "checkpoint_final"),
    }


# ==============================================================================
# MAIN
# ==============================================================================


def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading {args.dataset_name}...")
    raw_train = load_dataset(args.dataset_name, split="train")
    raw_val = load_dataset(args.dataset_name, split="validation")
    if args.max_train_samples is not None:
        raw_train = raw_train.select(range(min(args.max_train_samples, len(raw_train))))
    if args.max_val_samples is not None:
        raw_val = raw_val.select(range(min(args.max_val_samples, len(raw_val))))
    print(f"Train images: {len(raw_train):,}  Val images: {len(raw_val):,}")

    print(f"Loading {args.model_checkpoint}...")
    processor = BlipProcessor.from_pretrained(args.model_checkpoint)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    train_dataset = Flickr30kCaptionDataset(raw_train, processor, args)
    eval_data = Flickr30kEvalData(raw_val, args)
    print(f"Train pairs: {len(train_dataset):,}  Val images: {len(eval_data.images):,}")

    results = {}
    for opt_name in args.optimizers:
        print(f"\n{'=' * 60}\n  Optimizer: {opt_name.upper()}\n{'=' * 60}")
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        bf16 = args.mixed_precision == "bf16" and device.type == "cuda"
        model = build_model(device, bf16, args)
        print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

        res = run_training_for_optimizer(
            opt_name, model, processor, train_dataset, eval_data, device, args
        )
        results[opt_name] = res

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- Final Report ---
    W = 125
    print("\n" + "=" * W)
    print(
        f"{'Optimizer':<12} | {'TrainLoss':<10} | {'BLEU-4':>7} | {'BLEU-1':>7} | "
        f"{'MaxLogDet':<10} | {'MeanKappa':<10} | {'Meank*':<8} | {'MeanReff':<10} | "
        f"{'PeakMem(MB)':<12} | {'Time(s)':<10}"
    )
    print("-" * W)
    for opt_name in args.optimizers:
        r = results[opt_name]
        d = r["diagnostics"]
        tl = f"{r['train_loss']:.4f}" if r["train_loss"] is not None else "n/a"
        pm = f"{r['peak_mem']:.1f}" if r["peak_mem"] > 0 else "n/a"
        print(
            f"{opt_name:<12} | {tl:<10} | {r['bleu4']:>6.1f}% | {r['bleu1']:>6.1f}% | "
            f"{d['max_logdet']:<10.2f} | {d['mean_kappa']:<10.2f} | "
            f"{d['mean_kstar']:<8.2f} | {d['mean_reff']:<10.2f} | "
            f"{pm:<12} | {r['time']:<10.1f}"
        )
    print("=" * W)

    print("\n--- Checkpoint Paths ---")
    for opt_name in args.optimizers:
        r = results[opt_name]
        print(
            f"  {opt_name:<12}  mid -> {r['checkpoint_mid']}"
            f"\n  {'':12}  end -> {r['checkpoint_final']}"
        )


if __name__ == "__main__":
    main()
