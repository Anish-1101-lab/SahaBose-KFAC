from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"
PROFILER_DIR = Path(__file__).resolve().parent

for p in (SRC_ROOT, PROFILER_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from saber_optim_loader import load_saber_kfac
from saber_profiler import OptimizerBreakpointProfiler

SaberKFAC = load_saber_kfac()


class TinyMLP(nn.Module):
    def __init__(self, input_dim: int = 1024, hidden_dim: int = 2048, num_classes: int = 1000, depth: int = 3):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.GELU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.flatten(1)
        return self.head(x)


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size: int = 8192, d_model: int = 256, nhead: int = 8, layers: int = 2, num_classes: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        x = self.encoder(x)
        x = self.norm(x)
        x = x.mean(dim=1)
        return self.head(x)


def make_model(name: str) -> nn.Module:
    if name == "mlp":
        return TinyMLP()
    if name == "cnn":
        return TinyCNN()
    if name == "transformer":
        return TinyTransformer()
    raise ValueError(f"Unknown model family: {name}")


def random_batch(model_name: str, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if model_name == "mlp":
        x = torch.randn(batch_size, 1024, device=device)
        y = torch.randint(0, 1000, (batch_size,), device=device)
        return x, y
    if model_name == "cnn":
        x = torch.randn(batch_size, 3, 32, 32, device=device)
        y = torch.randint(0, 10, (batch_size,), device=device)
        return x, y
    if model_name == "transformer":
        x = torch.randint(0, 8192, (batch_size, 128), device=device)
        y = torch.randint(0, 2, (batch_size,), device=device)
        return x, y
    raise ValueError(f"Unknown model family: {model_name}")


def pick_activities(device: torch.device) -> list[ProfilerActivity]:
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda" and torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
    return activities


def profiler_sort_key(device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available():
        return "self_cuda_time_total"
    return "self_cpu_time_total"


def default_output_dir() -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return SRC_ROOT / "results" / "profiling" / ts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Internal SABER-KFAC profiling runner")
    parser.add_argument("--model", choices=["mlp", "cnn", "transformer"], default="mlp")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--profile-wait", type=int, default=2)
    parser.add_argument("--profile-warmup", type=int, default=2)
    parser.add_argument("--profile-active", type=int, default=12)
    parser.add_argument("--update-freq", type=int, default=10)
    parser.add_argument("--max-full-factor-dim", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--enable-bose", action="store_true")
    parser.add_argument("--include-precondition", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--top-ops", type=int, default=40)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device(args.device)
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    model = make_model(args.model).to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = SaberKFAC(
        model,
        lr=args.lr,
        update_freq=args.update_freq,
        max_full_factor_dim=args.max_full_factor_dim,
        enable_bose=args.enable_bose,
    )

    internal_prof = OptimizerBreakpointProfiler(
        optimizer=optimizer,
        include_precondition=args.include_precondition,
    )
    internal_prof.attach()

    prof_schedule = schedule(
        wait=args.profile_wait,
        warmup=args.profile_warmup,
        active=args.profile_active,
        repeat=1,
    )

    activities = pick_activities(device)
    sort_key = profiler_sort_key(device)

    with profile(
        activities=activities,
        schedule=prof_schedule,
        on_trace_ready=tensorboard_trace_handler(str(output_dir / "tb_trace")),
        profile_memory=True,
        record_shapes=True,
        with_stack=False,
    ) as prof:
        for step in range(args.steps):
            x, y = random_batch(args.model, args.batch_size, device)

            iter_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            iter_elapsed = time.perf_counter() - iter_start
            internal_prof.add_iteration_duration(iter_elapsed)

            prof.step()

            if device.type == "cuda":
                torch.cuda.synchronize()

            if step > 0 and step % 10 == 0:
                print(f"[profile] step={step} loss={float(loss.detach().item()):.4f}")

    table = prof.key_averages().table(sort_by=sort_key, row_limit=args.top_ops)
    (output_dir / "torch_profiler_table.txt").write_text(table, encoding="utf-8")

    internal_path = output_dir / "saber_breakdown.json"
    internal_prof.dump_json(internal_path)

    run_meta = {
        "model": args.model,
        "device": str(device),
        "steps": args.steps,
        "profile_wait": args.profile_wait,
        "profile_warmup": args.profile_warmup,
        "profile_active": args.profile_active,
        "update_freq": args.update_freq,
        "max_full_factor_dim": args.max_full_factor_dim,
        "enable_bose": args.enable_bose,
        "include_precondition": args.include_precondition,
    }
    (output_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    internal_prof.detach()

    print("\n=== SABER Internal Profiling Complete ===")
    print(f"Output directory: {output_dir.resolve()}")
    print(f"Torch profiler table: {(output_dir / 'torch_profiler_table.txt').resolve()}")
    print(f"SABER breakdown JSON: {internal_path.resolve()}")
    print("\nTop torch profiler ops:")
    print(table)


if __name__ == "__main__":
    main()
