"""
Natural Language Inference: LLaMA 3.2 1B/3B + LoRA on SNLI
============================================================
Fine-tunes LLaMA 3.2 as a 3-class sequence classifier on SNLI.
Task: given (premise, hypothesis), predict entailment / neutral / contradiction.

All config is hardcoded at the top. Primary training config is hardcoded; profiler flags are available via CLI.
Same backbone pattern as text_classification scripts.

Dataset: stanfordnlp/snli (~550k train, 10k val, 10k test)
Note: samples with label == -1 (no gold label) are filtered out.

Requires: torch, transformers, datasets, peft, matplotlib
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
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from profiler_toolbox import add_profiler_cli_args, create_profiler_session, should_profile_optimizer
from run_utils import prepare_run_dir
from saber_optim_loader import load_saber_kfac

SaberKFAC = load_saber_kfac()

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# CONFIG
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

# Which optimizers to run (in order). Options: "adamw", "kfac", "saber"
OPTIMIZERS_TO_RUN = ["adamw", "saber"]

# Model â€” requires HF login + Meta license acceptance
MODEL_NAME = "meta-llama/Llama-3.2-1B"       # or "meta-llama/Llama-3.2-3B"
NUM_CLASSES = 3                                # entailment, neutral, contradiction

# LoRA
USE_LORA = True
LORA_RANK = 16
LORA_ALPHA = 32.0
LORA_TARGET_MODULES = ["q_proj", "v_proj"]
GRADIENT_CHECKPOINTING = True

# Data
MAX_TRAIN_SAMPLES = 50000                      # None = full ~550k
MAX_VAL_SAMPLES = 5000                         # None = full 10k
MAX_LENGTH = 128                               # premise + hypothesis fit comfortably
DATASET_NUM_PROC = 4

# Training
EPOCHS = 1
BATCH_SIZE = 8
EVAL_BATCH_SIZE = 16
GRAD_ACCUM = 2                                 # effective batch = 16
MIXED_PRECISION = "bf16"
LOG_INTERVAL = 20

# DataLoader
NUM_WORKERS = min(4, os.cpu_count() or 1)
PREFETCH_FACTOR = 2
PIN_MEMORY = True
PERSISTENT_WORKERS = True

# AdamW hyperparams
ADAMW_LR = 2e-4
ADAMW_WEIGHT_DECAY = 0.01

# SABER-KFAC hyperparams
SABER_LR = 1e-4
SABER_DAMPING = 0.3
SABER_UPDATE_FREQ = 100
SABER_MOMENTUM = 0.9
SABER_WEIGHT_DECAY = 0.01
SABER_WARMUP_STEPS = 500
SABER_MAX_FULL_FACTOR_DIM = 2048
SABER_ENABLE_BOSE = True

# Vanilla KFAC
KFAC_LR = 1e-4
KFAC_DAMPING = 0.3
KFAC_UPDATE_FREQ = 100
KFAC_MOMENTUM = 0.9
KFAC_WEIGHT_DECAY = 0.01
KFAC_WARMUP_STEPS = 500
KFAC_MAX_FULL_FACTOR_DIM = 2048

# General
SEED = 1
DEVICE = "auto"
SAVE_PLOT = None

OPTIMIZER_COLORS = {
    "adamw": "#3498DB",
    "kfac": "#F39C12",
    "saber": "#2ECC71",
}


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# MODEL + LORA
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def load_model(device):
    print(f"Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_CLASSES,
        dtype=torch.bfloat16 if MIXED_PRECISION == "bf16" else torch.float32,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    if GRADIENT_CHECKPOINTING:
        model.gradient_checkpointing_enable()

    model = model.to(device)

    total = sum(p.numel() for p in model.parameters())
    print(f"Model loaded: {total:,} parameters")
    return model, tokenizer


def apply_lora(model):
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.0,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"LoRA applied (rank={LORA_RANK}, alpha={LORA_ALPHA}) | "
        f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)"
    )
    return model


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# DATA
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class SNLIDataset(Dataset):
    """
    Tokenized SNLI dataset for LLaMA sequence classification.

    Each sample is a (premise, hypothesis) pair with a 3-class label.
    The tokenizer encodes them as a single sequence with separator handling.
    """

    def __init__(self, hf_dataset, tokenizer, max_length):
        # Filter out samples with no gold label (label == -1)
        self.data = hf_dataset.filter(lambda x: x["label"] != -1)
        self.tokenizer = tokenizer
        self.max_length = max_length
        print(f"  Filtered dataset: {len(self.data)} samples (removed label=-1)")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        # Encode premise + hypothesis as a pair
        # For decoder-only models, this concatenates with the tokenizer's sep handling
        encoding = self.tokenizer(
            item["premise"],
            item["hypothesis"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(item["label"], dtype=torch.long),
        }


def collate_fn(batch):
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
    }


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# OPTIMIZER FACTORY
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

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
    if opt_name == "adamw":
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=ADAMW_LR, weight_decay=ADAMW_WEIGHT_DECAY,
        )
        hp = {"lr": ADAMW_LR, "weight_decay": ADAMW_WEIGHT_DECAY}
        return opt, hp

    if opt_name == "saber":
        validate_saber_coverage(model)
        opt = SaberKFAC(
            model, lr=SABER_LR, damping=SABER_DAMPING,
            update_freq=SABER_UPDATE_FREQ, momentum=SABER_MOMENTUM,
            weight_decay=SABER_WEIGHT_DECAY, warmup_steps=SABER_WARMUP_STEPS,
            enable_bose=SABER_ENABLE_BOSE,
            max_full_factor_dim=SABER_MAX_FULL_FACTOR_DIM,
            trainable_only=True,
            lora_only=True,
        )
        hp = {
            "lr": SABER_LR, "damping": SABER_DAMPING,
            "update_freq": SABER_UPDATE_FREQ, "momentum": SABER_MOMENTUM,
            "weight_decay": SABER_WEIGHT_DECAY, "warmup_steps": SABER_WARMUP_STEPS,
            "enable_bose": SABER_ENABLE_BOSE,
        }
        return opt, hp

    if opt_name == "kfac":
        validate_saber_coverage(model)
        opt = SaberKFAC(
            model, lr=KFAC_LR, damping=KFAC_DAMPING,
            update_freq=KFAC_UPDATE_FREQ, momentum=KFAC_MOMENTUM,
            weight_decay=KFAC_WEIGHT_DECAY, warmup_steps=KFAC_WARMUP_STEPS,
            enable_bose=False,
            max_full_factor_dim=KFAC_MAX_FULL_FACTOR_DIM,
            trainable_only=True,
            lora_only=True,
        )
        hp = {
            "lr": KFAC_LR, "damping": KFAC_DAMPING,
            "update_freq": KFAC_UPDATE_FREQ, "momentum": KFAC_MOMENTUM,
            "weight_decay": KFAC_WEIGHT_DECAY, "warmup_steps": KFAC_WARMUP_STEPS,
            "enable_bose": False,
        }
        return opt, hp

    raise ValueError(f"Unknown optimizer: {opt_name}")


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# TRAINING
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def evaluate(model, loader, device, use_amp, amp_dtype, profiler):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            with profiler.phase("eval_step"):
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    outputs = model(input_ids=ids, attention_mask=mask, labels=labels)

            total_loss += outputs.loss.item()
            correct += (outputs.logits.argmax(-1) == labels).sum().item()
            total += labels.size(0)
    model.train()
    return total_loss / max(len(loader), 1), 100.0 * correct / max(total, 1)


def run_training(model, train_loader, val_loader, optimizer, device, profiler):
    model.train()
    with profiler.phase("zero_grad"):
        optimizer.zero_grad(set_to_none=True)
    start = time.time()

    train_losses, val_losses, val_accs, step_times = [], [], [], []
    global_step = 0
    running_correct, running_total, running_loss = 0, 0, 0.0

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(MIXED_PRECISION)
    use_amp = amp_dtype is not None and device.type == "cuda"
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        for accum_step, batch in enumerate(train_loader):
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            with profiler.phase("forward"):
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    outputs = model(input_ids=ids, attention_mask=mask, labels=labels)
                    loss = outputs.loss / GRAD_ACCUM

            with profiler.phase("backward"):
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

            running_loss += loss.item() * GRAD_ACCUM
            running_correct += (outputs.logits.detach().argmax(-1) == labels).sum().item()
            running_total += labels.size(0)

            if (accum_step + 1) % GRAD_ACCUM == 0:
                with profiler.phase("optimizer_step"):
                    if use_scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                profiler.on_optimizer_step()
                with profiler.phase("zero_grad"):
                    optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % LOG_INTERVAL == 0:
                    elapsed = time.time() - start
                    avg_loss = running_loss / max(running_total, 1)
                    acc = 100.0 * running_correct / max(running_total, 1)
                    print(
                        f"Epoch {epoch} | Step {global_step:5d} | "
                        f"Loss {avg_loss:.4f} | Acc {acc:.2f}% | Time {elapsed:.1f}s"
                    )
                    train_losses.append(avg_loss)
                    step_times.append(elapsed)
                    running_correct, running_total, running_loss = 0, 0, 0.0

        # Flush remaining grads
        if len(train_loader) % GRAD_ACCUM != 0:
            with profiler.phase("optimizer_step"):
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
            profiler.on_optimizer_step()
            with profiler.phase("zero_grad"):
                optimizer.zero_grad(set_to_none=True)

        epoch_time = time.time() - epoch_start
        vl, va = evaluate(model, val_loader, device, use_amp, amp_dtype, profiler)
        val_losses.append(vl)
        val_accs.append(va)
        print(f"Epoch {epoch} done | Val Loss {vl:.4f} | Val Acc {va:.2f}% | Time {epoch_time:.1f}s")

    total_time = time.time() - start
    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_accs": val_accs,
        "step_times": step_times,
        "total_time": total_time,
        "final_val_acc": val_accs[-1] if val_accs else 0.0,
        "final_val_loss": val_losses[-1] if val_losses else 0.0,
    }


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# PLOTTING
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def plot_results(results):
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("white")

    for name, m in results.items():
        c = OPTIMIZER_COLORS.get(name, "#888888")
        if m["train_losses"]:
            ax_loss.plot(range(1, len(m["train_losses"]) + 1), m["train_losses"],
                         label=name, color=c, linewidth=2.0, alpha=0.9)
        if m["val_accs"]:
            ax_acc.plot(range(1, len(m["val_accs"]) + 1), m["val_accs"],
                        label=name, color=c, linewidth=2.0, marker="o", alpha=0.9)

    for ax, title, xlabel, ylabel in [
        (ax_loss, "Training Loss", "Optimizer Step", "Cross-Entropy Loss"),
        (ax_acc, "Validation Accuracy", "Epoch", "Accuracy (%)"),
    ]:
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.minorticks_on()
        ax.grid(which="minor", alpha=0.15)
        ax.legend()

    model_label = MODEL_NAME.split("/")[-1]
    lora_label = f"LoRA r={LORA_RANK}" if USE_LORA else "Full Fine-tune"
    fig.suptitle(f"SNLI: {model_label} ({lora_label})", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(SAVE_PLOT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nPlot saved -> {SAVE_PLOT}")


def parse_runtime_args():
    parser = argparse.ArgumentParser(description="NLI training")
    add_profiler_cli_args(parser)
    return parser.parse_args()


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# MAIN
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def main():
    args = parse_runtime_args()
    run_dir = prepare_run_dir("snli")
    print(f"Run directory: {run_dir}")

    global SAVE_PLOT
    SAVE_PLOT = str(run_dir / "snli_comparison.png")

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = True

    if DEVICE == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(DEVICE)
    print(f"Device: {device}")

    # â”€â”€ Load data â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print("Loading SNLI dataset...")
    raw = load_dataset("stanfordnlp/snli")

    raw_train = raw["train"]
    raw_val = raw["validation"]

    if MAX_TRAIN_SAMPLES is not None:
        raw_train = raw_train.select(range(min(MAX_TRAIN_SAMPLES, len(raw_train))))
    if MAX_VAL_SAMPLES is not None:
        raw_val = raw_val.select(range(min(MAX_VAL_SAMPLES, len(raw_val))))

    print(f"Raw train: {len(raw_train)}, Raw val: {len(raw_val)}")

    # â”€â”€ Load model â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    base_model, tokenizer = load_model(device)

    if USE_LORA:
        base_model = apply_lora(base_model)

    # â”€â”€ Build datasets (filtering happens inside SNLIDataset) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print("Building datasets...")
    train_dataset = SNLIDataset(raw_train, tokenizer, MAX_LENGTH)
    val_dataset = SNLIDataset(raw_val, tokenizer, MAX_LENGTH)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    use_persistent = PERSISTENT_WORKERS and NUM_WORKERS > 0
    loader_kw = dict(
        collate_fn=collate_fn,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY and device.type == "cuda",
        persistent_workers=use_persistent,
    )
    if NUM_WORKERS > 0:
        loader_kw["prefetch_factor"] = PREFETCH_FACTOR

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, **loader_kw)

    # â”€â”€ Run optimizers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    results = {}
    for opt_name in OPTIMIZERS_TO_RUN:
        print(f"\n{'=' * 60}")
        print(f"  Optimizer: {opt_name.upper()}")
        print(f"{'=' * 60}")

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

        metrics = run_training(model, train_loader, val_loader, optimizer, device, profiler)
        profiler.finalize()
        results[opt_name] = metrics

        print(
            f"\n[{opt_name}] Val Acc {metrics['final_val_acc']:.2f}% | "
            f"Val Loss {metrics['final_val_loss']:.4f} | Time {metrics['total_time']:.1f}s"
        )

        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # â”€â”€ Summary â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print(f"\n{'=' * 60}")
    print(f"  {'Optimizer':<10} {'Val Acc':>10} {'Val Loss':>10} {'Time':>10}")
    print(f"  {'-' * 10} {'-' * 10} {'-' * 10} {'-' * 10}")
    for name, m in results.items():
        print(f"  {name:<10} {m['final_val_acc']:>9.2f}% {m['final_val_loss']:>10.4f} {m['total_time']:>9.1f}s")
    print(f"{'=' * 60}")

    plot_results(results)
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()





