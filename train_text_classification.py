import argparse
import copy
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

from saber.optimizer import SaberKFAC

OPTIMIZER_COLORS = {
    "adamw": "#3498DB",
    "kfac": "#F39C12",
    "saber": "#2ECC71",
}


def apply_lora(
    model: "TextClassifier",
    rank: int,
    alpha: float,
    enable_gradient_checkpointing: bool,
) -> None:
    """Wrap the encoder with LoRA adapters on Q and V projections."""
    lora_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.0,
        target_modules=["query", "value"],
        bias="none",
    )
    model.encoder = get_peft_model(model.encoder, lora_cfg)

    # Needed for gradient flow when base weights are frozen.
    model.encoder.enable_input_require_grads()
    if enable_gradient_checkpointing:
        model.encoder.gradient_checkpointing_enable()
    elif hasattr(model.encoder, "gradient_checkpointing_disable"):
        model.encoder.gradient_checkpointing_disable()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"LoRA applied (rank={rank}, alpha={alpha}, "
        f"gradient_checkpointing={enable_gradient_checkpointing}) | "
        f"Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)"
    )


class TextClassifier(nn.Module):
    def __init__(self, model_name: str, num_classes: int = 2):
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

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids, attention_mask=attention_mask)
        pooled = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs[1]
        return self.classifier(pooled)


def prepare_sst2_split(
    hf_split,
    tokenizer,
    max_length: int,
    max_samples: int | None,
    num_proc: int,
):
    """Tokenize once using batched map and keep variable sequence lengths for dynamic padding."""
    data = hf_split
    if max_samples is not None:
        data = data.select(range(min(max_samples, len(data))))

    def _tokenize(batch):
        return tokenizer(batch["sentence"], truncation=True, max_length=max_length, padding=False)

    map_kwargs = dict(
        batched=True,
        remove_columns=["sentence", "idx"],
        desc="Tokenizing SST-2",
    )
    if num_proc > 1:
        map_kwargs["num_proc"] = num_proc

    tokenized = data.map(_tokenize, **map_kwargs)
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    return tokenized


def make_collate_fn(tokenizer, pad_to_multiple_of: int | None):
    def _collate(features):
        labels = torch.tensor([int(f["label"]) for f in features], dtype=torch.long)
        model_inputs = [
            {
                "input_ids": f["input_ids"],
                "attention_mask": f["attention_mask"],
            }
            for f in features
        ]
        batch = tokenizer.pad(
            model_inputs,
            padding=True,
            return_tensors="pt",
            pad_to_multiple_of=pad_to_multiple_of,
        )
        batch["label"] = labels
        return batch

    return _collate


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
    """Fail if any trainable parameters are unsupported by SABER's module handlers."""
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
            max_full_factor_dim=args.max_full_factor_dim,
            trainable_only=True,
        )
        hyperparams = {
            "lr": lr,
            "weight_decay": args.weight_decay,
            "damping": args.damping,
            "update_freq": args.update_freq,
            "momentum": args.momentum,
            "warmup_steps": args.warmup_steps,
            "enable_bose": enable_bose,
            "max_full_factor_dim": args.max_full_factor_dim,
            "trainable_only": True,
        }
        return optimizer, hyperparams

    raise ValueError(f"Unknown optimizer: {name}")


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype | None,
):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(input_ids, attention_mask)
                loss = F.cross_entropy(logits, labels)

            total_loss += loss.item()
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += labels.size(0)

    model.train()
    return total_loss / len(loader), 100.0 * correct / total


def run_training(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    start_time = time.time()

    train_losses = []
    val_losses = []
    val_accs = []
    step_times = []

    global_step = 0
    running_correct = 0
    running_total = 0

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(args.mixed_precision)
    use_amp = amp_dtype is not None and device.type == "cuda"
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        for accum_step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(input_ids, attention_mask)
                loss = F.cross_entropy(logits, labels) / args.grad_accum

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            should_step = (accum_step + 1) % args.grad_accum == 0
            if should_step:
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            running_correct += (logits.argmax(dim=-1) == labels).sum().item()
            running_total += labels.size(0)
            global_step += 1

            if global_step % args.log_interval == 0:
                elapsed = time.time() - start_time
                acc = 100.0 * running_correct / max(running_total, 1)
                current_loss = loss.item() * args.grad_accum
                print(
                    f"Epoch {epoch} | Step {global_step:5d} | Loss {current_loss:.4f} | "
                    f"Acc {acc:.2f}% | Time {elapsed:.1f}s"
                )
                train_losses.append(current_loss)
                step_times.append(elapsed)
                running_correct = 0
                running_total = 0

        # Flush any remaining accumulated gradients at epoch boundary.
        if len(train_loader) % args.grad_accum != 0:
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        epoch_time = time.time() - epoch_start
        val_loss, val_acc = evaluate(model, val_loader, device, use_amp=use_amp, amp_dtype=amp_dtype)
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


def plot_results(results: dict, save_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("white")

    ax_loss, ax_acc = axes

    for opt_name, metrics in results.items():
        color = OPTIMIZER_COLORS.get(opt_name, "#888888")

        if metrics["train_losses"]:
            steps = list(range(1, len(metrics["train_losses"]) + 1))
            ax_loss.plot(
                steps,
                metrics["train_losses"],
                label=opt_name,
                color=color,
                linewidth=2.0,
                alpha=0.9,
            )

        if metrics["val_accs"]:
            epochs = list(range(1, len(metrics["val_accs"]) + 1))
            ax_acc.plot(
                epochs,
                metrics["val_accs"],
                label=opt_name,
                color=color,
                linewidth=2.0,
                marker="o",
                alpha=0.9,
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
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nPlot saved -> {save_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a BERT/RoBERTa text classifier on SST-2")
    parser.add_argument(
        "--optimizer",
        type=str,
        default="saber",
        choices=["adamw", "kfac", "saber", "all"],
        help="Optimizer to use. 'all' runs adamw, kfac, and saber sequentially.",
    )
    parser.add_argument("--model-name", type=str, default="bert", choices=["bert", "roberta"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--max-samples", type=int, default=10000)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--dataset-num-proc", type=int, default=1)

    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--damping", type=float, default=0.01)
    parser.add_argument("--update-freq", type=int, default=50)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--max-full-factor-dim", type=int, default=2048)

    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=float, default=128.0)
    parser.add_argument("--gradient-checkpointing", action="store_true")

    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--mixed-precision", type=str, default="bf16", choices=["none", "bf16", "fp16"])

    parser.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--no-persistent-workers", action="store_true")

    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--save-plot", type=str, default="text_clf_comparison.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = resolve_device(args.device)
    print(f"Device: {device}")

    raw = load_dataset("glue", "sst2")

    print(f"Loading model: {args.model_name}")
    base_model = TextClassifier(args.model_name, num_classes=2).to(device)
    apply_lora(
        base_model,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        enable_gradient_checkpointing=args.gradient_checkpointing,
    )

    train_ds = prepare_sst2_split(
        raw["train"],
        base_model.tokenizer,
        max_length=args.max_length,
        max_samples=args.max_samples,
        num_proc=args.dataset_num_proc,
    )
    val_ds = prepare_sst2_split(
        raw["validation"],
        base_model.tokenizer,
        max_length=args.max_length,
        max_samples=args.max_samples,
        num_proc=args.dataset_num_proc,
    )

    pad_to_multiple_of = 8 if device.type == "cuda" else None
    collate_fn = make_collate_fn(base_model.tokenizer, pad_to_multiple_of=pad_to_multiple_of)

    pin_memory = (device.type == "cuda") and (not args.no_pin_memory)
    persistent_workers = (args.num_workers > 0) and (not args.no_persistent_workers)

    train_loader_kwargs = dict(
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    val_loader_kwargs = dict(
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    if args.num_workers > 0:
        train_loader_kwargs["prefetch_factor"] = args.prefetch_factor
        val_loader_kwargs["prefetch_factor"] = args.prefetch_factor

    train_loader = DataLoader(train_ds, **train_loader_kwargs)
    val_loader = DataLoader(val_ds, **val_loader_kwargs)

    optimizers_to_run = ["adamw", "kfac", "saber"] if args.optimizer == "all" else [args.optimizer]

    results = {}
    for opt_name in optimizers_to_run:
        print(f"\n{'=' * 60}")
        print(f"  Optimizer: {opt_name.upper()}")
        print(f"{'=' * 60}")

        model = copy.deepcopy(base_model)
        optimizer, hyperparams = build_optimizer(model, args, opt_name)
        print_full_config(args, device, hyperparams)

        metrics = run_training(model, train_loader, val_loader, optimizer, args, device)
        results[opt_name] = metrics

        print(
            f"\n[{opt_name}] Done | Val Acc {metrics['final_val_acc']:.2f}% | "
            f"Val Loss {metrics['final_val_loss']:.4f} | Total Time {metrics['total_time']:.1f}s"
        )

    print(f"\n{'=' * 60}")
    print(f"  {'Optimizer':<10} {'Val Acc':>10} {'Val Loss':>10} {'Time':>10}")
    print(f"  {'-' * 10} {'-' * 10} {'-' * 10} {'-' * 10}")
    for opt_name, metrics in results.items():
        print(
            f"  {opt_name:<10} {metrics['final_val_acc']:>9.2f}% "
            f"{metrics['final_val_loss']:>10.4f} {metrics['total_time']:>9.1f}s"
        )
    print(f"{'=' * 60}")

    plot_results(results, args.save_plot)


if __name__ == "__main__":
    main()
