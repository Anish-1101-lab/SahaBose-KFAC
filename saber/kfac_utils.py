import torch
import torch.nn as nn
import torch.nn.functional as F

class KFACUtils:
    """Utilities for extracting and computing K-FAC Kronecker factors."""

    @staticmethod
    def get_layer_type(layer):
        """Returns 'linear' or 'conv2d' for supported layers, None otherwise."""
        if isinstance(layer, nn.Linear):
            return 'linear'
        elif isinstance(layer, nn.Conv2d):
            return 'conv2d'
        return None

    @staticmethod
    def extract_factors(layer: nn.Module, input: torch.Tensor, grad_output: torch.Tensor):
        """
        Extracts activation (A) and gradient (G) factors for K-FAC.
        
        Args:
            layer: The layer module (Linear or Conv2d).
            input: Input tensor to the layer.
            grad_output: Gradient w.r.t. output.
            
        Returns:
            a_factor: Activation vectors for covariance A = E[a a^T].
            g_factor: Gradient vectors for covariance G = E[g g^T].
        """
        layer_type = KFACUtils.get_layer_type(layer)
        
        if layer_type == 'linear':
            a = input[0] if isinstance(input, tuple) else input
            g = grad_output[0] if isinstance(grad_output, tuple) else grad_output

            # Handle 3D inputs from transformer layers: (B, T, D) -> (B*T, D)
            if a.dim() == 3:
                a = a.reshape(-1, a.shape[-1])
            if g.dim() == 3:
                g = g.reshape(-1, g.shape[-1])

            # Append homogeneous coordinate for bias
            if layer.bias is not None:
                ones = torch.ones_like(a[:, :1])
                a = torch.cat([a, ones], dim=1)
            
            return a, g

        elif layer_type == 'conv2d':
            a = input[0] if isinstance(input, tuple) else input
            g = grad_output[0] if isinstance(grad_output, tuple) else grad_output

            # Unfold input to patches: (B, C_in*k*k, L) where L = H_out*W_out
            k_h, k_w = layer.kernel_size
            stride = layer.stride
            padding = layer.padding
            dilation = layer.dilation
            
            a_unfolded = F.unfold(a, kernel_size=(k_h, k_w), dilation=dilation, padding=padding, stride=stride)
            # Reshape to (B*L, C_in*k*k)
            a_expanded = a_unfolded.transpose(1, 2).reshape(-1, a_unfolded.size(1))
            
            # Append homogeneous coordinate for bias
            if layer.bias is not None:
                ones = torch.ones_like(a_expanded[:, :1])
                a_expanded = torch.cat([a_expanded, ones], dim=1)

            # Reshape grad to (B*L, C_out)
            g_expanded = g.permute(0, 2, 3, 1).reshape(-1, g.size(1))
            
            return a_expanded, g_expanded

        return None, None

    @staticmethod
    def compute_cov(data: torch.Tensor):
        """
        Computes sample covariance: (1/N) * X^T X.
        
        Args:
            data: Input matrix of shape (N, D).
            
        Returns:
            Covariance matrix of shape (D, D).
        """
        if data is None:
            return None
        batch_size = data.size(0)
        return torch.matmul(data.t(), data) / batch_size
