import torch
import torch.nn as nn
import torch.nn.functional as F


class KFACUtils:
    """Utilities for extracting and computing K-FAC Kronecker factors."""

    @staticmethod
    def get_layer_type(layer):
        """Returns optimizer layer kind for supported modules, else None."""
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
    def extract_factors(
        layer: nn.Module, 
        input: torch.Tensor, 
        grad_output: torch.Tensor
    ):
        """
        Extracts activation-like (A) and gradient-like (G) factors.

        Returns:
            (a_factor, g_factor)
            - Linear/Conv2d/LayerNorm: both are 2D tensors
            - Embedding: a_factor is 1D normalized token frequency vector, g_factor is 2D tensor
        """
        layer_type = KFACUtils.get_layer_type(layer)

        if layer_type == "linear":
            a = input[0] if isinstance(input, tuple) else input
            g = grad_output[0] if isinstance(grad_output, tuple) else grad_output

            # Handle transformer-style tensors: (B, T, D) -> (B*T, D)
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
            stride = layer.stride
            padding = layer.padding
            dilation = layer.dilation

            a_unfolded = F.unfold(
                a,
                kernel_size=(k_h, k_w),
                dilation=dilation,
                padding=padding,
                stride=stride,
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

            # Compact affine view: y = gamma * x_hat + beta
            # A is 2x2 covariance over [x_hat, 1], shared across features.
            x_hat_1d = x_hat.reshape(-1, 1)
            ones = torch.ones_like(x_hat_1d)
            a = torch.cat([x_hat_1d, ones], dim=1)

            # G is feature-wise covariance over output gradients.
            # Shape: (feature_dim, feature_dim), matching LayerNorm affine rows.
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
            # input is (input_tensor, h_0); grad_output is (grad_output, grad_h_n)
            a = input[0] if isinstance(input, tuple) else input
            g = grad_output[0] if isinstance(grad_output, tuple) else grad_output

            # Flatten batch and time dimensions: (B, T, D) -> (B*T, D)
            if a.dim() == 3:
                a = a.reshape(-1, a.shape[-1])
            if g.dim() == 3:
                g = g.reshape(-1, g.shape[-1])

            return a, g

        if layer_type == "mha":
            # input tuple: (query, key, value, ...); for self-attention query == key == value == x
            # grad_output tuple: (grad_attn_out, ...)
            a = input[0] if isinstance(input, tuple) else input
            g = grad_output[0] if isinstance(grad_output, tuple) else grad_output

            # Flatten batch and time: (B, T, embed_dim) -> (B*T, embed_dim)
            if a.dim() == 3:
                a = a.reshape(-1, a.shape[-1])
            if g.dim() == 3:
                g = g.reshape(-1, g.shape[-1])

            return a, g

        return None, None

    @staticmethod
    def compute_cov(data: torch.Tensor):
        """Computes sample covariance (1/N) * X^T X for 2D factors."""
        if data is None:
            return None
        if data.dim() != 2:
            raise ValueError("compute_cov expects a 2D tensor")
        batch_size = data.size(0)
        return torch.matmul(data.t(), data) / batch_size

    @staticmethod
    def compute_diag_cov(data: torch.Tensor):
        """Computes diagonal covariance approximation E[x^2] for 2D factors."""
        if data is None:
            return None
        if data.dim() != 2:
            raise ValueError("compute_diag_cov expects a 2D tensor")
        return (data * data).mean(dim=0)


