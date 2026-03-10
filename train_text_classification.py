import argparse
import copy
import math
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import BertModel, BertTokenizer, RobertaModel, RobertaTokenizer

from saber.optimizer import SaberKFAC

# ── Optimizer colors (consistent with other scripts) ────────────────────────
OPTIMIZER_COLORS = {
    "adamw": "#3498DB",
    "kfac":  "#F39C12",
    "saber": "#2ECC71",
}


# ════════════════════════════════════════════════════════════════════════════
# 1.  LORA
# ════════════════════════════════════════════════════════════════════════════

class LoRALinear(nn.Module):
    """Drop-in replacement for nn.Linear with low-rank adaptation (LoRA)."""

    def __init__(self, linear: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.linear = linear
        # Freeze the pretrained weight
        self.linear.weight.requires_grad_(False)
        if self.linear.bias is not None:
            self.linear.bias.requires_grad_(False)

        in_f, out_f = linear.in_features, linear.out_features
        self.lora_A = nn.Linear(in_f, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_f, bias=False)
        self.scaling = alpha / rank

        # Standard LoRA init: A ~ kaiming, B = 0 (so delta-W starts at 0)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.lora_B(self.lora_A(x)) * self.scaling


def apply_lora(model: "TextClassifier", rank: int, alpha: float) -> None:
    """Freeze the encoder and inject LoRA into every attention Q and V projection."""
    # Freeze all encoder parameters
    for param in model.encoder.parameters():
        param.requires_grad_(False)

    # Patch Q and V in every transformer layer (same attribute path for BERT & RoBERTa)
    for layer in model.encoder.encoder.layer:
        self_attn = layer.attention.self
        self_attn.query = LoRALinear(self_attn.query, rank, alpha)
        self_attn.value = LoRALinear(self_attn.value, rank, alpha)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"LoRA applied (rank={rank}, alpha={alpha}) | "
          f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")


# ════════════════════════════════════════════════════════════════════════════
# 2.  MODEL & DATASET
# ════════════════════════════════════════════════════════════════════════════

class TextClassifier(nn.Module):
    def __init__(self, model_name, num_classes=2):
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

    def forward(self, input_ids, attention_mask) -> torch.Tensor:
        outputs = self.encoder(input_ids, attention_mask=attention_mask)
        pooled = outputs[1]  # [CLS] pooled output
        return self.classifier(pooled)


class SST2Dataset(Dataset):
    def __init__(self, hf_dataset, tokenizer, max_length=128, max_samples=None):
        self.data = hf_dataset if max_samples is None else hf_dataset.select(range(min(max_samples, len(hf_dataset))))
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        encoding = self.tokenizer(
            str(item["sentence"]),
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(item["label"], dtype=torch.long),
        }


# ════════════════════════════════════════════════════════════════════════════
# 2.  UTILITY FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════

def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but not available. Use --device auto or --device cpu.")
    return torch.device(device_arg)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_saber_coverage(model: nn.Module) -> None:
    """Fail if any trainable parameters are not handled by SABER's supported layer types."""
    supported_param_ids = set()

    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv2d, nn.LayerNorm, nn.Embedding)):
            if getattr(module, "weight", None) is not None and module.weight.requires_grad:
                supported_param_ids.add(id(module.weight))
            if getattr(module, "bias", None) is not None and module.bias.requires_grad:
                supported_param_ids.add(id(module.bias))
        if isinstance(module, nn.MultiheadAttention):
            if getattr(module, "in_proj_weight", None) is not None and module.in_proj_weight.requires_grad:
                supported_param_ids.add(id(module.in_proj_weight))
            if getattr(module, "in_proj_bias", None) is not None and module.in_proj_bias.requires_grad:
                supported_param_ids.add(id(module.in_proj_bias))

    uncovered = [
        name
        for name, param in model.named_parameters()
        if param.requires_grad and id(param) not in supported_param_ids
    ]

    if uncovered:
        preview_count = 8
        preview = ", ".join(uncovered[:preview_count])
        remaining = len(uncovered) - preview_count
        if remaining > 0:
            preview = f"{preview}, ... (+{remaining} more)"
        raise ValueError(
            "SABER currently supports parameters in Linear/Conv2d/LayerNorm/Embedding/MultiheadAttention modules. "
            f"Found {len(uncovered)} unsupported trainable parameters: {preview}"
        )


def print_full_config(args: argparse.Namespace, device: torch.device, optimizer_hyperparams: dict) -> None:
    print("\n=== Full Config ===")
    print(f"device: {device}")
    print("training:")
    for key in sorted(vars(args)):
        print(f"  {key}: {getattr(args, key)}")
    print("optimizer_effective:")
    for key in sorted(optimizer_hyperparams):
        print(f"  {key}: {optimizer_hyperparams[key]}")
    print()


# ════════════════════════════════════════════════════════════════════════════
# 3.  BUILD OPTIMIZER
# ════════════════════════════════════════════════════════════════════════════

def build_optimizer(model: nn.Module, args: argparse.Namespace, optimizer_name: str | None = None):
    name = optimizer_name if optimizer_name is not None else args.optimizer

    if name == "adamw":
        lr = 3e-4 if args.lr is None else args.lr
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=args.weight_decay,
        )
        hyperparams = {"lr": lr, "weight_decay": args.weight_decay}
        return optimizer, hyperparams

    if name in ("saber", "kfac"):
        validate_saber_coverage(model)
        lr = 1e-3 if args.lr is None else args.lr
        enable_bose = name == "saber"
        optimizer = SaberKFAC(
            model,
            lr=lr,
            damping=args.damping,
            update_freq=args.update_freq,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
            enable_bose=enable_bose,
        )
        hyperparams = {
            "lr": lr,
            "weight_decay": args.weight_decay,
            "damping": args.damping,
            "update_freq": args.update_freq,
            "momentum": args.momentum,
            "warmup_steps": args.warmup_steps,
            "enable_bose": enable_bose,
        }
        return optimizer, hyperparams

    raise ValueError(f"Unknown optimizer: {name}")


# ════════════════════════════════════════════════════════════════════════════
# 4.  EVALUATE
# ════════════════════════════════════════════════════════════════════════════

def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            logits = model(input_ids, attention_mask)
            total_loss += F.cross_entropy(logits, labels).item()
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += labels.size(0)
    model.train()
    return total_loss / len(loader), 100.0 * correct / total


# ════════════════════════════════════════════════════════════════════════════
# 5.  TRAINING LOOP
# ════════════════════════════════════════════════════════════════════════════

def run_training(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    model.train()
    start_time = time.time()

    train_losses = []
    val_losses = []
    val_accs = []
    step_times = []

    global_step = 0
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_correct += (logits.argmax(dim=-1) == labels).sum().item()
            running_total += labels.size(0)
            global_step += 1

            if global_step % args.log_interval == 0:
                elapsed = time.time() - start_time
                acc = 100.0 * running_correct / running_total
                print(
                    f"Epoch {epoch} | Step {global_step:5d} | Loss {loss.item():.4f} | "
                    f"Acc {acc:.2f}% | Time {elapsed:.1f}s"
                )
                train_losses.append(loss.item())
                step_times.append(elapsed)
                running_loss = 0.0
                running_correct = 0
                running_total = 0

        epoch_time = time.time() - epoch_start
        val_loss, val_acc = evaluate(model, val_loader, device)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        print(
            f"Epoch {epoch} complete | Val Loss {val_loss:.4f} | "
            f"Val Acc {val_acc:.2f}% | Epoch Time {epoch_time:.1f}s"
        )

    total_time = time.time() - start_time
    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_accs": val_accs,
        "step_times": step_times,
        "total_time": total_time,
        "final_val_acc": val_accs[-1] if val_accs else 0.0,
        "final_val_loss": val_losses[-1] if val_losses else 0.0,
    }


# ════════════════════════════════════════════════════════════════════════════
# 6.  PLOTTING
# ════════════════════════════════════════════════════════════════════════════

def plot_results(results: dict, save_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("white")

    ax_loss, ax_acc = axes

    for opt_name, metrics in results.items():
        color = OPTIMIZER_COLORS.get(opt_name, "#888888")

        # Panel 1: Training loss
        if metrics["train_losses"]:
            steps = list(range(1, len(metrics["train_losses"]) + 1))
            ax_loss.plot(
                steps, metrics["train_losses"],
                label=opt_name, color=color, linewidth=2.0, alpha=0.9,
            )

        # Panel 2: Validation accuracy
        if metrics["val_accs"]:
            epochs = list(range(1, len(metrics["val_accs"]) + 1))
            ax_acc.plot(
                epochs, metrics["val_accs"],
                label=opt_name, color=color, linewidth=2.0,
                marker="o", alpha=0.9,
            )

    ax_loss.set_title("Training Loss")
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.grid(alpha=0.3)
    ax_loss.minorticks_on()
    ax_loss.grid(which="minor", alpha=0.15)
    ax_loss.legend()

    ax_acc.set_title("Validation Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.grid(alpha=0.3)
    ax_acc.minorticks_on()
    ax_acc.grid(which="minor", alpha=0.15)
    ax_acc.legend()

    fig.suptitle(
        "Text Classification: Optimizer Comparison (SST-2)",
        fontsize=14, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nPlot saved → {save_path}")


# ════════════════════════════════════════════════════════════════════════════
# 7.  ARGPARSE
# ════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a BERT/RoBERTa text classifier on SST-2")
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        choices=["adamw", "kfac", "saber", "all"],
        help="Optimizer to use. 'all' runs adamw, kfac, and saber sequentially (default: adamw)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="bert",
        choices=["bert", "roberta"],
        help="Pretrained encoder to use (default: bert)",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs (default: 3)")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--log-interval", type=int, default=50, help="Logging interval in steps (default: 50)")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap dataset size for quick runs (default: None = full dataset)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate override (default: adamw=3e-4, kfac/saber=1e-3)",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay (default: 0.01)")
    parser.add_argument("--damping", type=float, default=0.01, help="SABER/KFAC damping (default: 0.01)")
    parser.add_argument("--update-freq", type=int, default=10, help="SABER/KFAC inverse update frequency (default: 10)")
    parser.add_argument("--momentum", type=float, default=0.9, help="SABER/KFAC momentum (default: 0.9)")
    parser.add_argument("--warmup-steps", type=int, default=200, help="SABER/KFAC warmup steps (default: 200)")
    parser.add_argument("--lora-rank", type=int, default=64, help="LoRA rank for Q and V projections (default: 64)")
    parser.add_argument("--lora-alpha", type=float, default=128.0, help="LoRA alpha scaling (default: 128)")
    parser.add_argument("--seed", type=int, default=1, help="Random seed (default: 1)")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device selection (default: auto)",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default="text_clf_comparison.png",
        help="Path to save the comparison plot (default: text_clf_comparison.png)",
    )
    return parser.parse_args()


# ════════════════════════════════════════════════════════════════════════════
# 8.  MAIN
# ════════════════════════════════════════════════════════════════════════════

def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = resolve_device(args.device)
    print(f"Device: {device}")

    # Load dataset once
    raw = load_dataset("glue", "sst2")

    # Build base model with LoRA applied (will be deepcopied per optimizer)
    print(f"Loading model: {args.model_name}")
    base_model = TextClassifier(args.model_name, num_classes=2).to(device)
    apply_lora(base_model, rank=args.lora_rank, alpha=args.lora_alpha)

    train_ds = SST2Dataset(raw["train"], base_model.tokenizer, max_samples=args.max_samples)
    val_ds = SST2Dataset(raw["validation"], base_model.tokenizer, max_samples=args.max_samples)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    optimizers_to_run = ["adamw", "kfac", "saber"] if args.optimizer == "all" else [args.optimizer]

    results = {}
    for opt_name in optimizers_to_run:
        print(f"\n{'═' * 60}")
        print(f"  Optimizer: {opt_name.upper()}")
        print(f"{'═' * 60}")

        model = copy.deepcopy(base_model)
        optimizer, hyperparams = build_optimizer(model, args, opt_name)
        print_full_config(args, device, hyperparams)

        metrics = run_training(model, train_loader, val_loader, optimizer, args, device)
        results[opt_name] = metrics

        print(
            f"\n[{opt_name}] Done | Val Acc {metrics['final_val_acc']:.2f}% | "
            f"Val Loss {metrics['final_val_loss']:.4f} | Total Time {metrics['total_time']:.1f}s"
        )

    # Final comparison table
    print(f"\n{'═' * 60}")
    print(f"  {'Optimizer':<10} {'Val Acc':>10} {'Val Loss':>10} {'Time':>10}")
    print(f"  {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    for opt_name, metrics in results.items():
        print(
            f"  {opt_name:<10} {metrics['final_val_acc']:>9.2f}% "
            f"{metrics['final_val_loss']:>10.4f} {metrics['total_time']:>9.1f}s"
        )
    print(f"{'═' * 60}")

    # Generate plots
    plot_results(results, args.save_plot)


if __name__ == "__main__":
    main()
