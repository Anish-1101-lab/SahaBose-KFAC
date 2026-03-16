import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SahaScheduler:
    """Cosine warmup schedule for the Saha annealing parameter alpha."""

    def __init__(self, alpha_min: float = 0.3, alpha_max: float = 1.0, warmup_steps: int = 1000):
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.warmup_steps = warmup_steps

    def get_alpha(self, step: int) -> float:
        if step >= self.warmup_steps or self.warmup_steps == 0:
            return self.alpha_max

        phase = float(step) / float(self.warmup_steps) * math.pi
        progress = 0.5 * (1 - math.cos(phase))
        return self.alpha_min + (self.alpha_max - self.alpha_min) * progress


class KFACUtils:
    """Utilities for extracting and computing K-FAC Kronecker factors."""

    @staticmethod
    def get_layer_type(layer):
        if isinstance(layer, nn.Linear):
            return "linear"
        if isinstance(layer, nn.Conv2d):
            return "conv2d"
        if isinstance(layer, nn.LayerNorm):
            return "layernorm"
        if isinstance(layer, nn.Embedding):
            return "embedding"
        if isinstance(layer, nn.RNN):
            return "rnn"
        if isinstance(layer, nn.MultiheadAttention):
            return "mha"
        return None

    @staticmethod
    def extract_factors(layer: nn.Module, input: torch.Tensor, grad_output: torch.Tensor):
        layer_type = KFACUtils.get_layer_type(layer)

        if layer_type == "linear":
            a = input[0] if isinstance(input, tuple) else input
            g = grad_output[0] if isinstance(grad_output, tuple) else grad_output

            if a.dim() == 3:
                a = a.reshape(-1, a.shape[-1])
            if g.dim() == 3:
                g = g.reshape(-1, g.shape[-1])

            if layer.bias is not None:
                ones = torch.ones_like(a[:, :1])
                a = torch.cat([a, ones], dim=1)

            return a, g

        if layer_type == "conv2d":
            a = input[0] if isinstance(input, tuple) else input
            g = grad_output[0] if isinstance(grad_output, tuple) else grad_output

            k_h, k_w = layer.kernel_size
            a_unfolded = F.unfold(
                a,
                kernel_size=(k_h, k_w),
                dilation=layer.dilation,
                padding=layer.padding,
                stride=layer.stride,
            )
            a_expanded = a_unfolded.transpose(1, 2).reshape(-1, a_unfolded.size(1))

            if layer.bias is not None:
                ones = torch.ones_like(a_expanded[:, :1])
                a_expanded = torch.cat([a_expanded, ones], dim=1)

            g_expanded = g.permute(0, 2, 3, 1).reshape(-1, g.size(1))
            return a_expanded, g_expanded

        if layer_type == "layernorm":
            x = input[0] if isinstance(input, tuple) else input
            g = grad_output[0] if isinstance(grad_output, tuple) else grad_output

            feature_dim = x.shape[-1]
            x_flat = x.reshape(-1, feature_dim)
            g_flat = g.reshape(-1, feature_dim)

            mean = x_flat.mean(dim=-1, keepdim=True)
            var = x_flat.var(dim=-1, unbiased=False, keepdim=True)
            x_hat = (x_flat - mean) / torch.sqrt(var + layer.eps)

            x_hat_1d = x_hat.reshape(-1, 1)
            ones = torch.ones_like(x_hat_1d)
            a = torch.cat([x_hat_1d, ones], dim=1)

            return a, g_flat

        if layer_type == "embedding":
            indices = input[0] if isinstance(input, tuple) else input
            g = grad_output[0] if isinstance(grad_output, tuple) else grad_output

            idx_flat = indices.reshape(-1)
            g_flat = g.reshape(-1, g.shape[-1])

            counts = torch.bincount(idx_flat, minlength=layer.num_embeddings).to(g_flat.dtype)
            total = counts.sum().clamp(min=1.0)
            freq = counts / total
            return freq, g_flat

        if layer_type == "rnn":
            a = input[0] if isinstance(input, tuple) else input
            g = grad_output[0] if isinstance(grad_output, tuple) else grad_output

            if a.dim() == 3:
                a = a.reshape(-1, a.shape[-1])
            if g.dim() == 3:
                g = g.reshape(-1, g.shape[-1])

            return a, g

        if layer_type == "mha":
            a = input[0] if isinstance(input, tuple) else input
            g = grad_output[0] if isinstance(grad_output, tuple) else grad_output

            if a.dim() == 3:
                a = a.reshape(-1, a.shape[-1])
            if g.dim() == 3:
                g = g.reshape(-1, g.shape[-1])

            return a, g

        return None, None

    @staticmethod
    def compute_cov(data: torch.Tensor):
        if data is None:
            return None
        if data.dim() != 2:
            raise ValueError("compute_cov expects a 2D tensor")
        batch_size = data.size(0)
        return torch.matmul(data.t(), data) / batch_size

    @staticmethod
    def compute_diag_cov(data: torch.Tensor):
        if data is None:
            return None
        if data.dim() != 2:
            raise ValueError("compute_diag_cov expects a 2D tensor")
        return (data * data).mean(dim=0)


__all__ = ["SahaScheduler", "KFACUtils"]
