"""
Visual Question Answering: ViLT on VQAv2
==========================================
Fine-tunes ViLT (Vision-and-Language Transformer) on VQAv2
using AdamW as a baseline. VQA is treated as multi-label
classification over ~3k answer classes.

All config is hardcoded at the top. Primary training config is hardcoded; profiler flags are available via CLI.

Requires: torch, transformers, datasets, Pillow, matplotlib
    pip install transformers datasets Pillow matplotlib

Note: First run downloads COCO images (~13GB train, ~6GB val).
      Use MAX_SAMPLES to limit data for quick experiments.
"""

import argparse
import itertools
import json
import os
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import ViltProcessor, ViltForQuestionAnswering

from profiler_toolbox import add_profiler_cli_args, create_profiler_session, should_profile_optimizer
from run_utils import prepare_run_dir

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# CONFIG
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

# Model
MODEL_CHECKPOINT = "dandelin/vilt-b32-mlm"  # MLM-pretrained ViLT (no VQA head yet)

# Data
MAX_TRAIN_SAMPLES = 10000       # None = use full dataset (~443k)
MAX_VAL_SAMPLES = 2000          # None = use full validation
DATASET_NUM_PROC = 4

# Training
EPOCHS = 5
BATCH_SIZE = 8
EVAL_BATCH_SIZE = 16
MIXED_PRECISION = "bf16"        # "none", "bf16", "fp16"
LOG_INTERVAL = 20

# AdamW
LR = 5e-5
WEIGHT_DECAY = 0.01

# DataLoader
NUM_WORKERS = min(4, os.cpu_count() or 1)
PREFETCH_FACTOR = 2
PIN_MEMORY = True

# General
SEED = 1
DEVICE = "auto"
SAVE_PLOT = "vqa_adamw_baseline.png"
SAVE_METRICS = "vqa_adamw_metrics.json"


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# DATASET
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class VQADataset(Dataset):
    """
    Wraps the Graphcore/vqa dataset for ViLT.

    Each sample is an (image, question) pair with soft multi-label targets
    over the answer vocabulary. The label field contains answer ids and
    their confidence weights (scores).
    """

    def __init__(self, hf_dataset, processor, id2label, label2id):
        self.data = hf_dataset
        self.processor = processor
        self.num_labels = len(id2label)
        self.id2label = id2label
        self.label2id = label2id

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Load image from path
        image = Image.open(item["image_id"]).convert("RGB")
        question = item["question"]

        # Process image + text
        encoding = self.processor(
            image, question,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        # Remove batch dim added by processor
        encoding = {k: v.squeeze(0) for k, v in encoding.items()}

        # Build soft target vector
        target = torch.zeros(self.num_labels)
        for label_id, score in zip(item["label"]["ids"], item["label"]["weights"]):
            if label_id in self.label2id.values() or label_id < self.num_labels:
                target[label_id] = score
        encoding["labels"] = target

        return encoding


def build_label_mappings(dataset):
    """
    Builds id2label and label2id from the dataset's label vocabulary.
    Labels in Graphcore/vqa are string answer ids that map to answer text.
    """
    all_label_ids = []
    for item in dataset:
        all_label_ids.extend(item["label"]["ids"])

    unique_ids = sorted(set(all_label_ids))
    # The ids in Graphcore/vqa are already integer indices into the VQA answer vocab.
    # We just need to know how many there are.
    num_labels = max(unique_ids) + 1 if unique_ids else 0

    # For ViLT VQA, the standard label file has 3129 classes.
    # We'll use the standard label file for id2label mapping.
    # If labels in our subset are within that range, this works directly.
    try:
        from huggingface_hub import hf_hub_download
        label_file = hf_hub_download(
            repo_id="datasets/huggingface/label-files",
            filename="vqa2-id2label.json",
            repo_type="dataset",
        )
        with open(label_file, "r") as f:
            id2label = json.load(f)
        id2label = {int(k): v for k, v in id2label.items()}
        label2id = {v: k for k, v in id2label.items()}
        print(f"Loaded standard VQA label file: {len(id2label)} answer classes")
    except Exception as e:
        print(f"Could not load standard label file ({e}), building from data...")
        id2label = {i: str(i) for i in range(num_labels)}
        label2id = {str(i): i for i in range(num_labels)}

    return id2label, label2id


def collate_fn(batch):
    """Collates a list of encoded samples into a batch."""
    keys = batch[0].keys()
    collated = {}
    for k in keys:
        if k == "labels":
            collated[k] = torch.stack([item[k] for item in batch])
        else:
            collated[k] = torch.stack([item[k] for item in batch])
    return collated


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# TRAINING
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def evaluate(model, loader, device, use_amp, amp_dtype, profiler):
    """Computes val loss and top-1 accuracy (argmax match against best answer)."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device, non_blocking=True)
            pixel_mask = batch.get("pixel_mask")
            if pixel_mask is not None:
                pixel_mask = pixel_mask.to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with profiler.phase("eval_step"):
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    pixel_values=pixel_values,
                    pixel_mask=pixel_mask,
                    labels=labels,
                )
                loss = outputs.loss

            total_loss += loss.item()

            # Top-1 accuracy: does our argmax match the highest-weight answer?
            preds = outputs.logits.argmax(dim=-1)
            targets = labels.argmax(dim=-1)
            correct += (preds == targets).sum().item()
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
    running_loss_sum, running_correct, running_total = 0.0, 0, 0

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(MIXED_PRECISION)
    use_amp = amp_dtype is not None and device.type == "cuda"
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        for batch in train_loader:
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device, non_blocking=True)
            pixel_mask = batch.get("pixel_mask")
            if pixel_mask is not None:
                pixel_mask = pixel_mask.to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with profiler.phase("forward"):
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    pixel_values=pixel_values,
                    pixel_mask=pixel_mask,
                    labels=labels,
                )
                loss = outputs.loss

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

            # Track metrics
            preds = outputs.logits.detach().argmax(dim=-1)
            targets = labels.argmax(dim=-1)
            running_correct += (preds == targets).sum().item()
            running_total += labels.size(0)
            running_loss_sum += loss.item()
            global_step += 1

            if global_step % LOG_INTERVAL == 0:
                elapsed = time.time() - start
                avg_loss = running_loss_sum / LOG_INTERVAL
                acc = 100.0 * running_correct / max(running_total, 1)
                print(
                    f"Epoch {epoch} | Step {global_step:5d} | "
                    f"Loss {avg_loss:.4f} | Acc {acc:.2f}% | Time {elapsed:.1f}s"
                )
                train_losses.append(avg_loss)
                step_times.append(elapsed)
                running_loss_sum, running_correct, running_total = 0.0, 0, 0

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

def plot_results(metrics):
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("white")

    if metrics["train_losses"]:
        steps = range(1, len(metrics["train_losses"]) + 1)
        ax_loss.plot(steps, metrics["train_losses"], color="#3498DB", linewidth=2.0, label="AdamW")
    if metrics["val_accs"]:
        epochs = range(1, len(metrics["val_accs"]) + 1)
        ax_acc.plot(epochs, metrics["val_accs"], color="#3498DB", linewidth=2.0, marker="o", label="AdamW")

    for ax, title, xlabel, ylabel in [
        (ax_loss, "Training Loss", "Log Step", "BCE Loss"),
        (ax_acc, "Validation Accuracy (Top-1)", "Epoch", "Accuracy (%)"),
    ]:
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.minorticks_on()
        ax.grid(which="minor", alpha=0.15)
        ax.legend()

    fig.suptitle("VQAv2: ViLT Fine-tuning (AdamW Baseline)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(SAVE_PLOT, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nPlot saved -> {SAVE_PLOT}")


def parse_runtime_args():
    parser = argparse.ArgumentParser(description="VQA model training")
    add_profiler_cli_args(parser)
    return parser.parse_args()


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# MAIN
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def main():
    args = parse_runtime_args()
    run_dir = prepare_run_dir("vqa")
    print(f"Run directory: {run_dir}")

    global SAVE_PLOT, SAVE_METRICS
    SAVE_PLOT = str(run_dir / "vqa_adamw_baseline.png")
    SAVE_METRICS = str(run_dir / "vqa_adamw_metrics.json")

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    if DEVICE == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(DEVICE)
    print(f"Device: {device}")

    # â”€â”€ Load dataset â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print("Loading VQAv2 dataset (this downloads COCO images on first run)...")
    raw_train = load_dataset("Graphcore/vqa", split="train")
    raw_val = load_dataset("Graphcore/vqa", split="validation")

    if MAX_TRAIN_SAMPLES is not None:
        raw_train = raw_train.select(range(min(MAX_TRAIN_SAMPLES, len(raw_train))))
    if MAX_VAL_SAMPLES is not None:
        raw_val = raw_val.select(range(min(MAX_VAL_SAMPLES, len(raw_val))))

    print(f"Train samples: {len(raw_train)}, Val samples: {len(raw_val)}")

    # â”€â”€ Build label mappings â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # Use train set to determine answer vocabulary
    id2label, label2id = build_label_mappings(raw_train)
    num_labels = len(id2label)
    print(f"Number of answer classes: {num_labels}")

    # â”€â”€ Load processor and model â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print(f"Loading processor and model from {MODEL_CHECKPOINT}...")
    processor = ViltProcessor.from_pretrained(MODEL_CHECKPOINT)

    model = ViltForQuestionAnswering.from_pretrained(
        MODEL_CHECKPOINT,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    model = model.to(device)

    param_count = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {param_count:,} total, {trainable_count:,} trainable")

    # â”€â”€ Build datasets and loaders â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print("Building datasets...")
    train_dataset = VQADataset(raw_train, processor, id2label, label2id)
    val_dataset = VQADataset(raw_val, processor, id2label, label2id)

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

    # â”€â”€ Build optimizer â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    profile_this_run = args.enable_profiler and should_profile_optimizer("adamw", args.profile_optimizer_names)
    profiler = create_profiler_session(
        enabled=profile_this_run,
        device=device,
        run_dir=run_dir,
        label="adamw",
        config_path=args.profiler_config,
    )
    profiler.attach_optimizer(optimizer)

    print(f"\n{'=' * 60}")
    print(f"  Optimizer: AdamW (lr={LR}, wd={WEIGHT_DECAY})")
    print(f"  Epochs: {EPOCHS}, Batch: {BATCH_SIZE}, AMP: {MIXED_PRECISION}")
    print(f"{'=' * 60}\n")

    # â”€â”€ Train â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    metrics = run_training(model, train_loader, val_loader, optimizer, device, profiler)
    profiler.finalize()

    # â”€â”€ Report â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print(f"\n{'=' * 60}")
    print(f"  Final Val Acc: {metrics['final_val_acc']:.2f}%")
    print(f"  Final Val Loss: {metrics['final_val_loss']:.4f}")
    print(f"  Total Time: {metrics['total_time']:.1f}s")
    print(f"{'=' * 60}")

    plot_results(metrics)

    # Save metrics
    with open(SAVE_METRICS, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved -> {SAVE_METRICS}")


if __name__ == "__main__":
    main()


