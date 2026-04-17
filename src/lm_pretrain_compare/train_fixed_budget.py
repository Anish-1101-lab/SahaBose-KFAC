import argparse
import copy
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


THIS_DIR = Path(__file__).resolve().parent
SRC_DIR = THIS_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from run_utils import prepare_run_dir
from saber_optim_loader import load_saber_kfac

from lm_pretrain_compare.utils import (
    Muon,
    ModelConfig,
    cosine_decay_with_warmup,
    count_parameters,
    load_tokenized_corpus,
    make_windows,
    resolve_device,
    resolve_model_config,
    save_json,
    set_seed,
    validate_saber_coverage,
)

SaberKFAC = load_saber_kfac()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float, max_seq_len: int):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        self.register_buffer("cos_cached", torch.cos(freqs).repeat_interleave(2, dim=-1), persistent=False)
        self.register_buffer("sin_cached", torch.sin(freqs).repeat_interleave(2, dim=-1), persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.size(-2)
        cos = self.cos_cached[:seq_len].view(1, 1, seq_len, -1).to(dtype=q.dtype, device=q.device)
        sin = self.sin_cached[:seq_len].view(1, 1, seq_len, -1).to(dtype=q.dtype, device=q.device)
        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)
        return q, k


class GQAAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.k_proj = nn.Linear(config.d_model, config.kv_dim, bias=config.bias)
        self.v_proj = nn.Linear(config.d_model, config.kv_dim, bias=config.bias)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)
        self.rope = RotaryEmbedding(self.head_dim, base=config.rope_base, max_seq_len=config.max_seq_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = self.rope(q, k)

        if self.n_heads != self.n_kv_heads:
            repeat_factor = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(repeat_factor, dim=1)
            v = v.repeat_interleave(repeat_factor, dim=1)

        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=True,
        )
        attn = attn.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return self.o_proj(attn)


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(config.d_model, config.ffn_dim, bias=config.bias)
        self.w2 = nn.Linear(config.ffn_dim, config.d_model, bias=config.bias)
        self.w3 = nn.Linear(config.d_model, config.ffn_dim, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model, bias=True)
        self.attn = GQAAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model, bias=True)
        self.ffn = SwiGLU(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class DeepSeekStyleLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_f = nn.LayerNorm(config.d_model, bias=True)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        x = self.dropout(self.tok_emb(input_ids))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return {"logits": logits, "loss": loss}


def build_optimizer(model: nn.Module, args: argparse.Namespace, optimizer_name: str):
    name = optimizer_name.lower()
    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=args.adamw_lr,
            betas=(args.adamw_beta1, args.adamw_beta2),
            eps=args.adamw_eps,
            weight_decay=args.weight_decay,
        )

    if name == "muon":
        return Muon(
            model.parameters(),
            lr=args.muon_lr,
            momentum=args.muon_momentum,
            weight_decay=args.weight_decay,
            ns_steps=args.muon_ns_steps,
            adamw_betas=(args.muon_adamw_beta1, args.muon_adamw_beta2),
            adamw_eps=args.muon_adamw_eps,
        )

    if name in {"kfac", "saber-kfac"}:
        validate_saber_coverage(model)
        return SaberKFAC(
            model,
            lr=args.kfac_lr if name == "kfac" else args.saber_lr,
            damping=args.kfac_damping if name == "kfac" else args.saber_damping,
            update_freq=args.kfac_update_freq if name == "kfac" else args.saber_update_freq,
            momentum=args.kfac_momentum if name == "kfac" else args.saber_momentum,
            weight_decay=args.weight_decay,
            warmup_steps=args.kfac_warmup_steps if name == "kfac" else args.saber_warmup_steps,
            enable_bose=name == "saber-kfac",
        )

    raise ValueError(f"Unknown optimizer '{optimizer_name}'")


def maybe_update_lr(optimizer, step: int, total_steps: int, args: argparse.Namespace, optimizer_name: str) -> float:
    name = optimizer_name.lower()
    if name == "adamw":
        scale = cosine_decay_with_warmup(step, total_steps, args.adamw_warmup_steps)
        lr = args.adamw_lr * scale
    elif name == "muon":
        scale = cosine_decay_with_warmup(step, total_steps, args.muon_warmup_steps)
        lr = args.muon_lr * scale
    else:
        lr = optimizer.param_groups[0]["lr"]

    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, max_batches: int | None = None) -> dict:
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for batch_idx, (input_ids, targets) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(input_ids, targets=targets)
        total_loss += outputs["loss"].item() * targets.numel()
        total_tokens += targets.numel()

    mean_loss = total_loss / max(1, total_tokens)
    return {
        "loss": mean_loss,
        "ppl": math.exp(mean_loss) if mean_loss < 20 else float("inf"),
        "tokens": total_tokens,
    }


def train_one_optimizer(
    *,
    optimizer_name: str,
    init_state_dict: dict,
    model_config: ModelConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    run_dir: Path,
) -> dict:
    set_seed(args.seed)
    model = DeepSeekStyleLM(model_config).to(device)
    model.load_state_dict(copy.deepcopy(init_state_dict))
    optimizer = build_optimizer(model, args, optimizer_name)

    total_steps = args.train_tokens // (args.batch_size * model_config.max_seq_len)
    total_steps = min(total_steps, len(train_loader))

    history = []
    model.train()
    start_time = time.time()
    tokens_seen = 0

    for step, (input_ids, targets) in enumerate(train_loader):
        if step >= total_steps:
            break

        lr = maybe_update_lr(optimizer, step, total_steps, args, optimizer_name)

        input_ids = input_ids.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(input_ids, targets=targets)
        loss = outputs["loss"]
        loss.backward()

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        optimizer.step()

        batch_tokens = targets.numel()
        tokens_seen += batch_tokens

        if step % args.log_interval == 0 or step == total_steps - 1:
            metrics = {
                "step": step,
                "lr": lr,
                "train_loss": loss.item(),
                "train_ppl": math.exp(loss.item()) if loss.item() < 20 else float("inf"),
                "tokens_seen": tokens_seen,
            }
            if args.eval_interval > 0 and (step % args.eval_interval == 0 or step == total_steps - 1):
                metrics.update(
                    {
                        f"val_{k}": v
                        for k, v in evaluate(model, val_loader, device, max_batches=args.max_eval_batches).items()
                    }
                )
                model.train()

            history.append(metrics)
            print(
                f"[{optimizer_name}] step={step:05d} "
                f"lr={metrics['lr']:.3e} "
                f"train_loss={metrics['train_loss']:.4f} "
                f"tokens={tokens_seen:,}"
            )

    elapsed = time.time() - start_time
    final_eval = evaluate(model, val_loader, device, max_batches=args.max_eval_batches)

    summary = {
        "optimizer": optimizer_name,
        "model_config": asdict(model_config),
        "num_parameters": count_parameters(model),
        "train_tokens_budget": args.train_tokens,
        "val_tokens": args.val_tokens,
        "effective_steps": total_steps,
        "tokens_seen": tokens_seen,
        "runtime_sec": elapsed,
        "tokens_per_sec": tokens_seen / max(elapsed, 1e-8),
        "final_val": final_eval,
        "history": history,
    }

    save_json(run_dir / f"{optimizer_name.replace('-', '_')}_metrics.json", summary)
    torch.save(
        {
            "model_config": asdict(model_config),
            "model_state_dict": model.state_dict(),
            "summary": summary,
        },
        run_dir / f"{optimizer_name.replace('-', '_')}_checkpoint.pt",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fixed-token-budget LM pretraining comparison scaffold.")

    parser.add_argument("--model-preset", type=str, default="180m", choices=["90m", "180m", "380m"])
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument(
        "--optimizers",
        nargs="+",
        default=["adamw", "muon", "kfac", "saber-kfac"],
        choices=["adamw", "muon", "kfac", "saber-kfac"],
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train-tokens", type=int, default=50_000_000)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--max-eval-batches", type=int, default=32)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])

    parser.add_argument("--tokenizer-name", type=str, default="gpt2")
    parser.add_argument("--text-file", type=str, default=None)
    parser.add_argument("--dataset-name", type=str, default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--dataset-config", type=str, default="sample-10BT")
    parser.add_argument("--dataset-split", type=str, default="train")
    parser.add_argument("--text-field", type=str, default="text")

    parser.add_argument("--weight-decay", type=float, default=0.1)

    parser.add_argument("--adamw-lr", type=float, default=3e-4)
    parser.add_argument("--adamw-beta1", type=float, default=0.9)
    parser.add_argument("--adamw-beta2", type=float, default=0.95)
    parser.add_argument("--adamw-eps", type=float, default=1e-8)
    parser.add_argument("--adamw-warmup-steps", type=int, default=200)

    parser.add_argument("--muon-lr", type=float, default=2e-2)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--muon-ns-steps", type=int, default=5)
    parser.add_argument("--muon-adamw-beta1", type=float, default=0.9)
    parser.add_argument("--muon-adamw-beta2", type=float, default=0.95)
    parser.add_argument("--muon-adamw-eps", type=float, default=1e-8)
    parser.add_argument("--muon-warmup-steps", type=int, default=100)

    parser.add_argument("--kfac-lr", type=float, default=2e-3)
    parser.add_argument("--kfac-damping", type=float, default=0.03)
    parser.add_argument("--kfac-update-freq", type=int, default=20)
    parser.add_argument("--kfac-momentum", type=float, default=0.9)
    parser.add_argument("--kfac-warmup-steps", type=int, default=100)

    parser.add_argument("--saber-lr", type=float, default=2e-3)
    parser.add_argument("--saber-damping", type=float, default=0.03)
    parser.add_argument("--saber-update-freq", type=int, default=20)
    parser.add_argument("--saber-momentum", type=float, default=0.9)
    parser.add_argument("--saber-warmup-steps", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    model_config = resolve_model_config(args.model_preset, seq_len=args.seq_len)

    run_dir = prepare_run_dir("lm_pretrain_compare")
    print(f"run_dir={run_dir}")
    print(f"device={device}")
    print(f"model_preset={args.model_preset}")

    total_tokens_needed = args.train_tokens + args.val_tokens + (model_config.max_seq_len + 1)
    token_buffer = load_tokenized_corpus(
        total_tokens=total_tokens_needed,
        tokenizer_name=args.tokenizer_name,
        text_file=args.text_file,
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        dataset_split=args.dataset_split,
        text_field=args.text_field,
    )

    train_tokens = token_buffer[: args.train_tokens]
    val_tokens = token_buffer[args.train_tokens : args.train_tokens + args.val_tokens]
    train_x, train_y = make_windows(train_tokens, model_config.max_seq_len)
    val_x, val_y = make_windows(val_tokens, model_config.max_seq_len)

    train_loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=True,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        TensorDataset(val_x, val_y),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=device.type == "cuda",
    )

    reference_model = DeepSeekStyleLM(model_config)
    init_state_dict = copy.deepcopy(reference_model.state_dict())
    num_parameters = count_parameters(reference_model)
    print(f"num_parameters={num_parameters:,} ({num_parameters / 1e6:.2f}M)")

    manifest = {
        "args": vars(args),
        "device": str(device),
        "model_config": asdict(model_config),
        "num_parameters": num_parameters,
        "train_examples": len(train_loader.dataset),
        "val_examples": len(val_loader.dataset),
    }
    save_json(run_dir / "manifest.json", manifest)

    all_results = []
    for optimizer_name in args.optimizers:
        result = train_one_optimizer(
            optimizer_name=optimizer_name,
            init_state_dict=init_state_dict,
            model_config=model_config,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            args=args,
            run_dir=run_dir,
        )
        all_results.append(result)

    comparison = {
        "run_dir": str(run_dir),
        "optimizers": args.optimizers,
        "results": all_results,
    }
    save_json(run_dir / "comparison.json", comparison)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
