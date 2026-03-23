"""
Text Classification: BERT + LoRA on SST-2
==========================================
All config is hardcoded at the top. Primary training config is hardcoded; profiler flags are available via CLI.
Runs: AdamW baseline, then SABER-KFAC with tuned hyperparams.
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
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from transformers import BertModel, BertTokenizer, RobertaModel, RobertaTokenizer

from profiler_toolbox import add_profiler_cli_args, create_profiler_session, should_profile_optimizer
from run_utils import prepare_run_dir
from saber_optim_loader import load_saber_kfac

SaberKFAC = load_saber_kfac()

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# CONFIG â€” edit everything here
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

# Which optimizers to run (in order). Options: "adamw", "kfac", "saber"
OPTIMIZERS_TO_RUN = ["adamw", "saber"]

# Model
MODEL_NAME = "bert"          # "bert" or "roberta"
NUM_CLASSES = 2

# LoRA
LORA_RANK = 32
LORA_ALPHA = 32.0
GRADIENT_CHECKPOINTING = False

# Data
MAX_SAMPLES = 20000
MAX_LENGTH = 1024
DATASET_NUM_PROC = 1

# Training
EPOCHS = 1
BATCH_SIZE = 16
EVAL_BATCH_SIZE = 64
GRAD_ACCUM = 2
MIXED_PRECISION = "bf16"     # "none", "bf16", "fp16"
LOG_INTERVAL = 5

# DataLoader
NUM_WORKERS = min(4, os.cpu_count() or 1)
PREFETCH_FACTOR = 2
PIN_MEMORY = True
PERSISTENT_WORKERS = True

# AdamW hyperparams
ADAMW_LR = 3e-4
ADAMW_WEIGHT_DECAY = 0.01

# SABER-KFAC hyperparams (tuned for LoRA fine-tuning)
SABER_LR = 3e-4              # much lower than default 1e-3; preconditioner amplifies
SABER_DAMPING = 0.1          # raised from 0.01 â€” critical for small LoRA factors
SABER_UPDATE_FREQ = 50       # less frequent; let model settle before estimating curvature
SABER_MOMENTUM = 0.9
SABER_WEIGHT_DECAY = 0.01
SABER_WARMUP_STEPS = 300     # longer warmup so Saha annealing ramps slowly
SABER_MAX_FULL_FACTOR_DIM = 2048
SABER_ENABLE_BOSE = True

# Vanilla KFAC (same as SABER but bose disabled)
KFAC_LR = 3e-4
KFAC_DAMPING = 0.1
KFAC_UPDATE_FREQ = 50
KFAC_MOMENTUM = 0.9
KFAC_WEIGHT_DECAY = 0.01
KFAC_WARMUP_STEPS = 300
KFAC_MAX_FULL_FACTOR_DIM = 2048

# General
SEED = 1
DEVICE = "auto"              # "auto", "cpu", "cuda"
SAVE_PLOT = None

OPTIMIZER_COLORS = {
    "adamw": "#3498DB",
    "kfac": "#F39C12",
    "saber": "#2ECC71",
}

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# MODEL
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class TextClassifier(nn.Module):
    def __init__(self, model_name: str, num_classes: int):
        super().__init__()
        if model_name == "bert":
            self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
            self.encoder = BertModel.from_pretrained("bert-base-uncased")
            hidden_size = 768
        elif model_name == "roberta":
            self.tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
            self.encoder = RobertaModel.from_pretrained("roberta-base")
            hidden_size = 768
        else:
            raise ValueError(f"Model {model_name} not supported")
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids, attention_mask=attention_mask)
        pooled = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs[1]
        return self.classifier(pooled)


def apply_lora(model):
    lora_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.0,
        target_modules=["query", "value"],
        bias="none",
    )
    model.encoder = get_peft_model(model.encoder, lora_cfg)
    model.encoder.enable_input_require_grads()
    if GRADIENT_CHECKPOINTING:
        model.encoder.gradient_checkpointing_enable()
    elif hasattr(model.encoder, "gradient_checkpointing_disable"):
        model.encoder.gradient_checkpointing_disable()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"LoRA applied (rank={LORA_RANK}, alpha={LORA_ALPHA}) | "
        f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)"
    )


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# DATA
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def prepare_split(hf_split, tokenizer):
    data = hf_split
    if MAX_SAMPLES is not None:
        data = data.select(range(min(MAX_SAMPLES, len(data))))

    def _tok(batch):
        return tokenizer(batch["sentence"], truncation=True, max_length=MAX_LENGTH, padding=False)

    map_kw = dict(batched=True, remove_columns=["sentence", "idx"], desc="Tokenizing")
    if DATASET_NUM_PROC > 1:
        map_kw["num_proc"] = DATASET_NUM_PROC

    tokenized = data.map(_tok, **map_kw)
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    return tokenized


def make_collate_fn(tokenizer, pad_multiple):
    def _collate(features):
        labels = torch.tensor([int(f["label"]) for f in features], dtype=torch.long)
        inputs = [{"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]} for f in features]
        batch = tokenizer.pad(inputs, padding=True, return_tensors="pt", pad_to_multiple_of=pad_multiple)
        batch["label"] = labels
        return batch
    return _collate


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
        if isinstance(module, nn.MultiheadAttention):
            for attr in ("in_proj_weight", "in_proj_bias"):
                p = getattr(module, attr, None)
                if p is not None and p.requires_grad:
                    supported.add(id(p))

    uncovered = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in supported]
    if uncovered:
        preview = ", ".join(uncovered[:8])
        if len(uncovered) > 8:
            preview += f", ... (+{len(uncovered) - 8} more)"
        raise ValueError(f"Unsupported trainable params ({len(uncovered)}): {preview}")


def build_optimizer(model, opt_name):
    if opt_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=ADAMW_LR, weight_decay=ADAMW_WEIGHT_DECAY)
        hp = {"lr": ADAMW_LR, "weight_decay": ADAMW_WEIGHT_DECAY}
        return opt, hp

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
            lora_only=True,
        )
        hp = {
            "lr": SABER_LR, "damping": SABER_DAMPING, "update_freq": SABER_UPDATE_FREQ,
            "momentum": SABER_MOMENTUM, "weight_decay": SABER_WEIGHT_DECAY,
            "warmup_steps": SABER_WARMUP_STEPS, "enable_bose": SABER_ENABLE_BOSE,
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
            lora_only=True,
        )
        hp = {
            "lr": KFAC_LR, "damping": KFAC_DAMPING, "update_freq": KFAC_UPDATE_FREQ,
            "momentum": KFAC_MOMENTUM, "weight_decay": KFAC_WEIGHT_DECAY,
            "warmup_steps": KFAC_WARMUP_STEPS, "enable_bose": False,
            "max_full_factor_dim": KFAC_MAX_FULL_FACTOR_DIM,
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
                    logits = model(ids, mask)
                    loss = F.cross_entropy(logits, labels)
            total_loss += loss.item()
            correct += (logits.argmax(-1) == labels).sum().item()
            total += labels.size(0)
    model.train()
    return total_loss / len(loader), 100.0 * correct / total


def run_training(model, train_loader, val_loader, optimizer, device, profiler):
    model.train()
    with profiler.phase("zero_grad"):
        optimizer.zero_grad(set_to_none=True)
    start = time.time()

    train_losses, val_losses, val_accs, step_times = [], [], [], []
    global_step = 0
    running_correct, running_total = 0, 0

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
                    logits = model(ids, mask)
                    loss = F.cross_entropy(logits, labels) / GRAD_ACCUM

            with profiler.phase("backward"):
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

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

            running_correct += (logits.argmax(-1) == labels).sum().item()
            running_total += labels.size(0)
            global_step += 1

            if global_step % LOG_INTERVAL == 0:
                elapsed = time.time() - start
                acc = 100.0 * running_correct / max(running_total, 1)
                print(
                    f"Epoch {epoch} | Step {global_step:5d} | "
                    f"Loss {loss.item() * GRAD_ACCUM:.4f} | Acc {acc:.2f}% | Time {elapsed:.1f}s"
                )
                train_losses.append(loss.item() * GRAD_ACCUM)
                step_times.append(elapsed)
                running_correct, running_total = 0, 0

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
        (ax_loss, "Training Loss", "Step", "Cross-Entropy Loss"),
        (ax_acc, "Validation Accuracy", "Epoch", "Accuracy (%)"),
    ]:
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.minorticks_on()
        ax.grid(which="minor", alpha=0.15)
        ax.legend()

    fig.suptitle("SST-2: Optimizer Comparison (BERT + LoRA)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(SAVE_PLOT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nPlot saved -> {SAVE_PLOT}")


def parse_runtime_args():
    parser = argparse.ArgumentParser(description="Text classification")
    add_profiler_cli_args(parser)
    return parser.parse_args()


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# MAIN
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def main():
    args = parse_runtime_args()
    run_dir = prepare_run_dir("text_classification")
    print(f"Run directory: {run_dir}")

    global SAVE_PLOT
    SAVE_PLOT = str(run_dir / "text_clf_comparison.png")

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    if DEVICE == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(DEVICE)
    print(f"Device: {device}")

    raw = load_dataset("glue", "sst2")

    print(f"Loading tokenizer: {MODEL_NAME}")
    bootstrap_model = TextClassifier(MODEL_NAME, NUM_CLASSES).to(device)

    tokenizer = bootstrap_model.tokenizer
    del bootstrap_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_ds = prepare_split(raw["train"], tokenizer)
    val_ds = prepare_split(raw["validation"], tokenizer)

    pad_mult = 8 if device.type == "cuda" else None
    collate = make_collate_fn(tokenizer, pad_mult)

    use_persistent = PERSISTENT_WORKERS and NUM_WORKERS > 0
    loader_kw = dict(
        collate_fn=collate, num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY and device.type == "cuda",
        persistent_workers=use_persistent,
    )
    if NUM_WORKERS > 0:
        loader_kw["prefetch_factor"] = PREFETCH_FACTOR

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=EVAL_BATCH_SIZE, shuffle=False, **loader_kw)

    results = {}
    for opt_name in OPTIMIZERS_TO_RUN:
        print(f"\n{'=' * 60}")
        print(f"  Optimizer: {opt_name.upper()}")
        print(f"{'=' * 60}")

        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

        model = TextClassifier(MODEL_NAME, NUM_CLASSES).to(device)
        apply_lora(model)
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

    # Summary table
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












