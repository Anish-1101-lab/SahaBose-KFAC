import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer


@dataclass
class ModelConfig:
    vocab_size: int = 50304
    d_model: int = 768
    n_layers: int = 20
    n_heads: int = 12
    n_kv_heads: int = 4
    ffn_mult: float = 3.5
    max_seq_len: int = 2048
    dropout: float = 0.0
    rope_base: float = 10000.0
    tie_embeddings: bool = True
    bias: bool = False

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        return self.d_model // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def ffn_dim(self) -> int:
        raw = int(self.d_model * self.ffn_mult)
        return ((raw + 255) // 256) * 256


MODEL_PRESETS = {
    "90m": ModelConfig(d_model=768, n_layers=12, n_heads=12, n_kv_heads=4, ffn_mult=3.5),
    "180m": ModelConfig(d_model=896, n_layers=18, n_heads=14, n_kv_heads=4, ffn_mult=4.0),
    "380m": ModelConfig(d_model=1152, n_layers=24, n_heads=18, n_kv_heads=6, ffn_mult=4.0),
}


def resolve_model_config(preset: str, seq_len: int | None = None) -> ModelConfig:
    if preset not in MODEL_PRESETS:
        choices = ", ".join(sorted(MODEL_PRESETS))
        raise ValueError(f"Unknown model preset '{preset}'. Expected one of: {choices}")
    config = MODEL_PRESETS[preset]
    if seq_len is not None:
        config = ModelConfig(**{**asdict(config), "max_seq_len": seq_len})
    return config


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but not available.")
    return torch.device(device_arg)


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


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
        preview = ", ".join(uncovered[:8])
        if len(uncovered) > 8:
            preview = f"{preview}, ... (+{len(uncovered) - 8} more)"
        raise ValueError(
            "SABER-KFAC/KFAC comparison requires every trainable parameter to live under "
            "Linear/Conv2d/LayerNorm/Embedding/MultiheadAttention modules. "
            f"Unsupported parameters: {preview}"
        )


def load_tokenized_corpus(
    *,
    total_tokens: int,
    tokenizer_name: str,
    text_file: str | None,
    dataset_name: str,
    dataset_config: str | None,
    dataset_split: str,
    text_field: str,
) -> torch.Tensor:
    try:
        import tiktoken
    except ImportError as exc:
        raise ImportError("tiktoken is required to tokenize the corpus.") from exc

    enc = tiktoken.get_encoding(tokenizer_name)
    buffer: list[int] = []

    if text_file is not None:
        text = Path(text_file).read_text(encoding="utf-8")
        buffer.extend(enc.encode_ordinary(text))
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError("datasets is required when loading from Hugging Face datasets.") from exc

        ds = load_dataset(
            dataset_name,
            name=dataset_config,
            split=dataset_split,
            streaming=True,
        )
        for example in ds:
            text = example[text_field]
            if not isinstance(text, str) or not text.strip():
                continue
            buffer.extend(enc.encode_ordinary(text))
            if len(buffer) >= total_tokens:
                break

    if len(buffer) < total_tokens:
        raise ValueError(f"Requested {total_tokens:,} tokens, but only collected {len(buffer):,}.")

    return torch.tensor(buffer[:total_tokens], dtype=torch.long)


def make_windows(tokens: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    tokens_per_example = seq_len + 1
    n_examples = tokens.numel() // tokens_per_example
    usable = tokens[: n_examples * tokens_per_example]
    packed = usable.view(n_examples, tokens_per_example)
    return packed[:, :-1].contiguous(), packed[:, 1:].contiguous()


def cosine_decay_with_warmup(step: int, total_steps: int, warmup_steps: int, min_lr_scale: float = 0.1) -> float:
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return 1.0
    progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return min_lr_scale + (1.0 - min_lr_scale) * cosine


class Muon(Optimizer):
    """
    Initial Muon-style optimizer for experiment scaffolding.

    Matrix-shaped parameters use momentum followed by Newton-Schulz
    orthogonalization of the update direction. Non-matrix parameters fall back
    to AdamW-style updates so embeddings, norms, and biases remain trainable.
    """

    def __init__(
        self,
        params,
        lr: float = 0.02,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-8,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            eps=eps,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _orthogonalize(update: torch.Tensor, steps: int, eps: float) -> torch.Tensor:
        orig_shape = update.shape
        if update.ndim < 2:
            return update

        matrix = update.view(update.shape[0], -1)
        transposed = matrix.shape[0] > matrix.shape[1]
        if transposed:
            matrix = matrix.t()

        matrix = matrix / (matrix.norm() + eps)
        for _ in range(steps):
            gram = matrix @ matrix.t()
            matrix = 1.5 * matrix - 0.5 * gram @ matrix

        if transposed:
            matrix = matrix.t()
        return matrix.reshape(orig_shape)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            eps = group["eps"]
            beta1, beta2 = group["adamw_betas"]
            adamw_eps = group["adamw_eps"]

            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients.")

                state = self.state[param]

                if wd != 0:
                    param.mul_(1.0 - lr * wd)

                if param.ndim >= 2:
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = state["momentum_buffer"] = torch.zeros_like(param)
                    buf.mul_(momentum).add_(grad)
                    update = grad.add(buf, alpha=momentum) if nesterov else buf
                    update = self._orthogonalize(update, steps=ns_steps, eps=eps)
                    scale = math.sqrt(max(1.0, update.shape[-1] / max(1, update.shape[0])))
                    param.add_(update, alpha=-lr * scale)
                    continue

                exp_avg = state.get("exp_avg")
                exp_avg_sq = state.get("exp_avg_sq")
                step = state.get("step", 0) + 1
                if exp_avg is None:
                    exp_avg = state["exp_avg"] = torch.zeros_like(param)
                    exp_avg_sq = state["exp_avg_sq"] = torch.zeros_like(param)
                state["step"] = step

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                bias_correction1 = 1.0 - beta1 ** step
                bias_correction2 = 1.0 - beta2 ** step
                denom = exp_avg_sq.sqrt().div_(math.sqrt(bias_correction2)).add_(adamw_eps)
                step_size = lr / bias_correction1
                param.addcdiv_(exp_avg, denom, value=-step_size)

        return loss
