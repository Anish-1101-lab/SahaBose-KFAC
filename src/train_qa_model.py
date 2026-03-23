"""
QA Fine-tuning: LLaMA 3.2 (1B/3B) on SQuAD
=============================================
Fine-tunes LLaMA 3.2 on SQuAD formatted as causal LM.
Supports LoRA and full fine-tuning. Runs AdamW and SABER side by side.

All config is hardcoded at the top. Primary training config is hardcoded; profiler flags are available via CLI.
Same backbone pattern as text_classification.py.

Requires: torch, transformers, datasets, peft, matplotlib
    pip install transformers datasets peft matplotlib
"""

import argparse
import json
import os
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from profiler_toolbox import add_profiler_cli_args, create_profiler_session, should_profile_optimizer
from run_utils import prepare_run_dir

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════

# Which optimizers to run (in order). Options: "adamw", "kfac", "saber"
OPTIMIZERS_TO_RUN = ["saber"]

# Model — requires HF login + Meta license acceptance
MODEL_NAME = "meta-llama/Llama-3.2-1B"       # or "meta-llama/Llama-3.2-3B"

# LoRA — set USE_LORA = False for full fine-tuning
USE_LORA = True
LORA_RANK = 16
LORA_ALPHA = 32.0
LORA_TARGET_MODULES = ["q_proj", "v_proj"]
GRADIENT_CHECKPOINTING = True                 # recommended for 1B+

# Data
DATASET_SIZE = 10000
MAX_LENGTH = 256
EVAL_SPLIT_RATIO = 0.05

# Training
EPOCHS = 1
BATCH_SIZE = 4
EVAL_BATCH_SIZE = 8
GRAD_ACCUM = 4                                # effective batch = 16
MIXED_PRECISION = "bf16"
LOG_INTERVAL = 10

# DataLoader
NUM_WORKERS = min(4, os.cpu_count() or 1)
PREFETCH_FACTOR = 2
PIN_MEMORY = True

# AdamW
ADAMW_LR = 2e-5
ADAMW_WEIGHT_DECAY = 0.01

# SABER-KFAC
SABER_LR = 3e-4
SABER_DAMPING = 0.1
SABER_UPDATE_FREQ = 50
SABER_MOMENTUM = 0.9
SABER_WEIGHT_DECAY = 0.01
SABER_WARMUP_STEPS = 200
SABER_MAX_FULL_FACTOR_DIM = 2048
SABER_ENABLE_BOSE = True

# Vanilla KFAC
KFAC_LR = 1e-4
KFAC_DAMPING = 0.1
KFAC_UPDATE_FREQ = 50
KFAC_MOMENTUM = 0.9
KFAC_WEIGHT_DECAY = 0.01
KFAC_WARMUP_STEPS = 200
KFAC_MAX_FULL_FACTOR_DIM = 2048

# General
SEED = 1
DEVICE = "auto"
SAVE_PLOT = "qa_optimizer_comparison.png"
SAVE_METRICS = "qa_metrics.json"

OPTIMIZER_COLORS = {
    "adamw": "#3498DB",
    "kfac": "#F39C12",
    "saber": "#2ECC71",
}


# ═══════════════════════════════════════════════════════════════════════════
# MODEL + LORA
# ═══════════════════════════════════════════════════════════════════════════

def load_tokenizer():
    print(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model_and_tokenizer(device, tokenizer=None):
    if tokenizer is None:
        print(f"Loading tokenizer and model: {MODEL_NAME}")
        tokenizer = load_tokenizer()
    else:
        print(f"Loading model: {MODEL_NAME}")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16 if MIXED_PRECISION == "bf16" else torch.float32,
    )

    if GRADIENT_CHECKPOINTING:
        model.gradient_checkpointing_enable()

    model = model.to(device)

    total = sum(p.numel() for p in model.parameters())
    print(f"Model loaded: {total:,} parameters")

    return model, tokenizer


def apply_lora(model):
    from peft import LoraConfig, TaskType, get_peft_model

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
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


# ═══════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════

class SQuADCLMDataset(Dataset):
    """
    Formats SQuAD as causal LM: concatenates context + question + answer
    into a single sequence. Labels = input_ids (shifted internally by the model).
    """

    def __init__(self, hf_dataset, tokenizer, max_length):
        self.data = hf_dataset
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        context = item["context"][:500]  # truncate long contexts at char level
        question = item["question"]
        answer = item["answers"]["text"][0] if item["answers"]["text"] else ""

        text = f"Context: {context}\nQuestion: {question}\nAnswer: {answer}"

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": input_ids.clone(),
        }


def collate_fn(batch):
    return {k: torch.stack([item[k] for item in batch]) for k in batch[0].keys()}


# ═══════════════════════════════════════════════════════════════════════════
# OPTIMIZER FACTORY
# ═══════════════════════════════════════════════════════════════════════════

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
    # Late import so the script doesn't fail if saber isn't installed
    # when only running adamw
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


# ═══════════════════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════════════════

def evaluate(model, loader, device, use_amp, amp_dtype, profiler):
    model.eval()
    total_loss, total_tokens = 0.0, 0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            # Mask padding tokens in labels
            labels = labels.masked_fill(attention_mask == 0, -100)

            with profiler.phase("eval_step"):
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

            # Count non-padding tokens for proper averaging
            num_tokens = (labels != -100).sum().item()
            total_loss += outputs.loss.item() * num_tokens
            total_tokens += num_tokens

    model.train()
    return total_loss / max(total_tokens, 1)


def run_training(model, train_loader, val_loader, optimizer, device, profiler):
    model.train()
    with profiler.phase("zero_grad"):
        optimizer.zero_grad(set_to_none=True)
    start = time.time()

    train_losses, val_losses, step_times = [], [], []
    global_step = 0
    accum_loss = 0.0

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(MIXED_PRECISION)
    use_amp = amp_dtype is not None and device.type == "cuda"
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        for accum_step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            labels = labels.masked_fill(attention_mask == 0, -100)

            with profiler.phase("forward"):
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss / GRAD_ACCUM

            with profiler.phase("backward"):
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

            accum_loss += loss.item()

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
                    avg_loss = accum_loss / LOG_INTERVAL / GRAD_ACCUM
                    ppl = min(torch.exp(torch.tensor(avg_loss)).item(), 1e6)
                    print(
                        f"Epoch {epoch} | Step {global_step:5d} | "
                        f"Loss {avg_loss:.4f} | PPL {ppl:.1f} | Time {elapsed:.1f}s"
                    )
                    train_losses.append(avg_loss)
                    step_times.append(elapsed)
                    accum_loss = 0.0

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
        vl = evaluate(model, val_loader, device, use_amp, amp_dtype, profiler)
        val_ppl = min(torch.exp(torch.tensor(vl)).item(), 1e6)
        val_losses.append(vl)
        print(f"Epoch {epoch} done | Val Loss {vl:.4f} | Val PPL {val_ppl:.1f} | Time {epoch_time:.1f}s")

    total_time = time.time() - start
    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "step_times": step_times,
        "total_time": total_time,
        "final_val_loss": val_losses[-1] if val_losses else 0.0,
    }


# ═══════════════════════════════════════════════════════════════════════════
# PLOTTING
# ═══════════════════════════════════════════════════════════════════════════

def plot_results(results):
    fig, (ax_loss, ax_val) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("white")

    for name, m in results.items():
        c = OPTIMIZER_COLORS.get(name, "#888888")
        if m["train_losses"]:
            ax_loss.plot(range(1, len(m["train_losses"]) + 1), m["train_losses"],
                         label=name, color=c, linewidth=2.0, alpha=0.9)
        if m["val_losses"]:
            ax_val.plot(range(1, len(m["val_losses"]) + 1), m["val_losses"],
                        label=name, color=c, linewidth=2.0, marker="o", alpha=0.9)

    for ax, title, xlabel, ylabel in [
        (ax_loss, "Training Loss", "Optimizer Step", "Cross-Entropy Loss"),
        (ax_val, "Validation Loss", "Epoch", "Cross-Entropy Loss"),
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
    fig.suptitle(f"SQuAD QA: {model_label} ({lora_label})", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(SAVE_PLOT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nPlot saved -> {SAVE_PLOT}")


def parse_runtime_args():
    parser = argparse.ArgumentParser(description="QA model training")
    add_profiler_cli_args(parser)
    return parser.parse_args()


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    args = parse_runtime_args()
    run_dir = prepare_run_dir("qa")
    print(f"Run directory: {run_dir}")

    global SAVE_PLOT, SAVE_METRICS
    SAVE_PLOT = str(run_dir / "qa_optimizer_comparison.png")
    SAVE_METRICS = str(run_dir / "qa_metrics.json")

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = True

    if DEVICE == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(DEVICE)
    print(f"Device: {device}")

    # ── Load data ──────────────────────────────────────────────────────
    print("Loading SQuAD...")
    raw = load_dataset("squad", split="train")
    raw = raw.select(range(min(DATASET_SIZE, len(raw))))

    split = raw.train_test_split(test_size=EVAL_SPLIT_RATIO, seed=SEED)
    raw_train = split["train"]
    raw_val = split["test"]
    print(f"Train: {len(raw_train)}, Val: {len(raw_val)}")

    # ── Load tokenizer once; instantiate models per optimizer run ──────
    tokenizer = load_tokenizer()

    # ── Build datasets ─────────────────────────────────────────────────
    train_dataset = SQuADCLMDataset(raw_train, tokenizer, MAX_LENGTH)
    val_dataset = SQuADCLMDataset(raw_val, tokenizer, MAX_LENGTH)

    loader_kw = dict(
        collate_fn=collate_fn,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY and device.type == "cuda",
    )
    if NUM_WORKERS > 0:
        loader_kw["prefetch_factor"] = PREFETCH_FACTOR

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, **loader_kw
    )
    val_loader = DataLoader(
        val_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, **loader_kw
    )

    # ── Run optimizers ─────────────────────────────────────────────────
    results = {}
    for opt_name in OPTIMIZERS_TO_RUN:
        print(f"\n{'=' * 60}")
        print(f"  Optimizer: {opt_name.upper()}")
        print(f"{'=' * 60}")

        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

        model, _ = load_model_and_tokenizer(device, tokenizer=tokenizer)
        if USE_LORA:
            model = apply_lora(model)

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

        val_ppl = min(torch.exp(torch.tensor(metrics["final_val_loss"])).item(), 1e6)
        print(
            f"\n[{opt_name}] Val Loss {metrics['final_val_loss']:.4f} | "
            f"Val PPL {val_ppl:.1f} | Time {metrics['total_time']:.1f}s"
        )

        # Free memory before next optimizer run
        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Summary ────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"  {'Optimizer':<10} {'Val Loss':>10} {'Val PPL':>10} {'Time':>10}")
    print(f"  {'-' * 10} {'-' * 10} {'-' * 10} {'-' * 10}")
    for name, m in results.items():
        val_ppl = min(torch.exp(torch.tensor(m["final_val_loss"])).item(), 1e6)
        print(f"  {name:<10} {m['final_val_loss']:>10.4f} {val_ppl:>10.1f} {m['total_time']:>9.1f}s")
    print(f"{'=' * 60}")

    plot_results(results)

    with open(SAVE_METRICS, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Metrics saved -> {SAVE_METRICS}")


if __name__ == "__main__":
    main()








