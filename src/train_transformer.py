import argparse
import json
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from profiler_toolbox import add_profiler_cli_args, create_profiler_session, should_profile_optimizer
from run_utils import prepare_run_dir
from saber_optim_loader import load_saber_kfac

SaberKFAC = load_saber_kfac()


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    d_model: int = 96
    n_heads: int = 4
    d_ff: int = 384
    n_layers: int = 5
    max_seq_len: int = 128
    dropout: float = 0.1


class FeedForward(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, config.d_ff)
        self.fc2 = nn.Linear(config.d_ff, config.d_model)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = nn.MultiheadAttention(
            config.d_model,
            config.n_heads,
            dropout=config.dropout,
            bias=False,
            batch_first=True,
        )
        self.resid_drop = nn.Dropout(config.dropout)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.ff = FeedForward(config)
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(config.max_seq_len, config.max_seq_len, dtype=torch.bool), diagonal=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        ln1_out = self.ln1(x)
        attn_out, _ = self.attn(
            ln1_out,
            ln1_out,
            ln1_out,
            attn_mask=self.causal_mask[:T, :T],
            need_weights=False,
        )
        x = x + self.resid_drop(attn_out)
        x = x + self.ff(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_f = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.MultiheadAttention):
                nn.init.normal_(module.in_proj_weight, mean=0.0, std=0.02)
                nn.init.normal_(module.out_proj.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, seq_len = idx.size()
        pos = torch.arange(0, seq_len, dtype=torch.long, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.head(x)


def build_dataset(config: GPTConfig, num_tokens: int = 2_560_000) -> TensorDataset:
    try:
        import tiktoken
    except ImportError as exc:
        raise ImportError("tiktoken is required for dataset tokenization. Install dependencies from requirements.txt.") from exc

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("datasets is required for streaming FineWeb-Edu. Install dependencies from requirements.txt.") from exc

    print("Loading tokenizer...")
    enc = tiktoken.get_encoding("gpt2")

    print("Streaming FineWeb-Edu and tokenizing...")
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )

    seq_len = config.max_seq_len + 1
    all_tokens = []
    for example in ds:
        tokens = enc.encode_ordinary(example["text"])
        all_tokens.extend(tokens)
        if len(all_tokens) >= num_tokens:
            break

    num_sequences = len(all_tokens) // seq_len
    all_tokens = all_tokens[: num_sequences * seq_len]
    data = torch.tensor(all_tokens, dtype=torch.long).view(num_sequences, seq_len)

    print(f"Dataset: {num_sequences} sequences, {num_sequences * config.max_seq_len:,} tokens")
    return TensorDataset(data[:, :-1], data[:, 1:])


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


def build_optimizer(model: nn.Module, args: argparse.Namespace):
    if args.optimizer == "adamw":
        lr = 3e-4 if args.lr is None else args.lr
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=args.weight_decay,
        )
        hyperparams = {
            "lr": lr,
            "weight_decay": args.weight_decay,
        }
        return optimizer, hyperparams

    if args.optimizer in ["saber", "kfac"]:
        validate_saber_coverage(model)
        lr = 1e-3 if args.lr is None else args.lr
        enable_bose = args.optimizer == "saber"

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

    raise ValueError(f"Unknown optimizer: {args.optimizer}")


def run_training(model: nn.Module, loader: DataLoader, optimizer, config: GPTConfig, args: argparse.Namespace, device: torch.device, profiler):
    model.train()
    step = 0
    start_time = time.time()

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    for _ in range(1, args.epochs + 1):
        for input_ids, targets in loader:
            if step >= args.max_steps:
                break

            input_ids = input_ids.to(device)
            targets = targets.to(device)

            with profiler.phase("zero_grad"):
                optimizer.zero_grad()
            with profiler.phase("forward"):
                logits = model(input_ids)
                loss = F.cross_entropy(
                logits.view(-1, config.vocab_size),
                targets.view(-1),
            )
            with profiler.phase("backward"):
                loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            with profiler.phase("optimizer_step"):
                optimizer.step()
            profiler.on_optimizer_step()

            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                correct = (preds == targets).sum().item()
                token_count = targets.numel()
                batch_acc = 100.0 * correct / token_count
                batch_ppl = torch.exp(loss.detach()).item()

            total_loss += loss.item()
            total_correct += correct
            total_tokens += token_count

            if step % args.log_interval == 0:
                elapsed = time.time() - start_time
                print(
                    f"Step {step:5d} | Loss {loss.item():.4f} | "
                    f"PPL {batch_ppl:.2f} | Acc {batch_acc:.2f}% | Time {elapsed:.1f}s"
                )

            step += 1

        if step >= args.max_steps:
            break

    total_time = time.time() - start_time
    avg_loss = total_loss / step if step > 0 else 0.0
    avg_ppl = torch.exp(torch.tensor(avg_loss)).item() if step > 0 else 0.0
    avg_acc = 100.0 * total_correct / total_tokens if total_tokens > 0 else 0.0

    print(
        f"\nTraining complete. {step} steps in {total_time:.1f}s | "
        f"Avg Loss {avg_loss:.4f} | Avg PPL {avg_ppl:.2f} | Avg Acc {avg_acc:.2f}%"
    )
    return step, total_time, avg_loss, avg_ppl, avg_acc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a GPT-style transformer on streamed FineWeb-Edu")
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        choices=["adamw", "kfac", "saber"],
        help="Optimizer to use (default: adamw). kfac = baseline K-FAC (SABER with Bose disabled)",
    )
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs (default: 1)")
    parser.add_argument("--batch-size", type=int, default=24, help="Batch size (default: 24)")
    parser.add_argument("--max-steps", type=int, default=3000, help="Maximum training steps (default: 3000)")
    parser.add_argument("--log-interval", type=int, default=50, help="Logging interval in steps (default: 50)")
    parser.add_argument(
        "--num-tokens",
        type=int,
        default=2_560_000,
        help="Number of tokens to stream/tokenize for training dataset (default: 2560000)",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=None,
        help="Path to save model checkpoint (default: src/results/transformer/<timestamp>/gpt_saber_pretrained.pt)",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate override (default: adamw=3e-4, kfac/saber=1e-3)",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay (default: 0.01)")

    parser.add_argument("--damping", type=float, default=0.01, help="SABER damping (default: 0.01)")
    parser.add_argument("--update-freq", type=int, default=50, help="SABER inverse update frequency (default: 50)")
    parser.add_argument("--momentum", type=float, default=0.9, help="SABER momentum (default: 0.9)")
    parser.add_argument("--warmup-steps", type=int, default=500, help="SABER warmup steps (default: 500)")

    parser.add_argument("--seed", type=int, default=1, help="Random seed (default: 1)")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device selection (default: auto)",
    )
    add_profiler_cli_args(parser)
    return parser.parse_args()


def print_full_config(config: GPTConfig, args: argparse.Namespace, device: torch.device, optimizer_hyperparams: dict) -> None:
    print("\n=== Full Config ===")
    print(f"device: {device}")

    print("model:")
    for key, value in asdict(config).items():
        print(f"  {key}: {value}")

    print("training:")
    for key in sorted(vars(args)):
        print(f"  {key}: {getattr(args, key)}")

    print("optimizer_effective:")
    for key in sorted(optimizer_hyperparams):
        print(f"  {key}: {optimizer_hyperparams[key]}")


def main() -> None:
    args = parse_args()
    run_dir = prepare_run_dir("transformer")
    print(f"Run directory: {run_dir}")

    if args.checkpoint_path is None:
        args.checkpoint_path = str(run_dir / "gpt_saber_pretrained.pt")

    set_seed(args.seed)

    device = resolve_device(args.device)
    print(f"Device: {device}")

    config = GPTConfig()
    model = GPT(config).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params / 1e6:.2f}M")

    optimizer, hyperparams = build_optimizer(model, args)
    formatted_hparams = ", ".join(f"{k}={v}" for k, v in hyperparams.items())
    print(f"Optimizer: {args.optimizer} ({formatted_hparams})")
    print_full_config(config, args, device, hyperparams)

    dataset = build_dataset(config, num_tokens=args.num_tokens)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    profile_this_run = args.enable_profiler and should_profile_optimizer(args.optimizer, args.profile_optimizer_names)
    profiler = create_profiler_session(
        enabled=profile_this_run,
        device=device,
        run_dir=run_dir,
        label=args.optimizer,
        config_path=args.profiler_config,
    )
    profiler.attach_optimizer(optimizer)

    steps, total_time, avg_loss, avg_ppl, avg_acc = run_training(model, loader, optimizer, config, args, device, profiler)
    profiler.finalize()

    torch.save(model.state_dict(), args.checkpoint_path)
    print(f"Checkpoint saved to {args.checkpoint_path}")

    summary = {
        "run_dir": str(run_dir),
        "checkpoint_path": args.checkpoint_path,
        "optimizer": args.optimizer,
        "hyperparams": hyperparams,
        "steps": steps,
        "total_time_s": total_time,
        "avg_loss": avg_loss,
        "avg_ppl": avg_ppl,
        "avg_acc": avg_acc,
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()



