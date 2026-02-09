import torch
import torch.nn as nn
import torch.nn.functional as F

class KFACUtils:
    @staticmethod
    def get_layer_type(layer):
        if isinstance(layer, nn.Linear):
            return 'linear'
        elif isinstance(layer, nn.Conv2d):
            return 'conv2d'
        return None

    @staticmethod
    def extract_factors(layer: nn.Module, input: torch.Tensor, grad_output: torch.Tensor):
        """
        Extracts activation (A) and gradient (G) factors for a layer.
        
        Args:
           layer: The layer module (Linear or Conv2d).
           input: Input tensor to the layer (batch_size, ...).
           grad_output: Gradient w.r.t. output (batch_size, ...).
           
        Returns:
           a_factor: Covariance basis for activations (A = E[a a^T]).
           g_factor: Covariance basis for gradients (G = E[g g^T]).
        """
        layer_type = KFACUtils.get_layer_type(layer)
        
        if layer_type == 'linear':
            # Linear: y = xA^T + b
            # Input a: (B, D_in) -> add bias dim if needed, but typically KFAC
            # treats weights and bias separately or combined.
            # Standard KFAC for Linear(in, out):
            # A = E[a a^T] where a is (B, in) plus homogenous 1 if bias included.
            # G = E[g g^T] where g is grad_output (B, out).
            
            # For simplicity, let's assume bias is handled by appending 1 to input.
            a = input[0] # The hook gives a tuple (input,)
            g = grad_output[0] # hooks give tuple? grad_input/grad_output usually tensors.
            # wait, register_forward_hook signature: hook(module, input, output)
            # input is a tuple.
            # register_full_backward_hook signature: hook(module, grad_input, grad_output)
            # grad_output is a tuple.
            
            if isinstance(input, tuple):
                a = input[0]
            else:
                a = input
                
            if isinstance(grad_output, tuple):
                g = grad_output[0]
            else:
                g = grad_output

            if layer.bias is not None:
                # Add homogeneous coordinate 1 for bias
                ones = torch.ones_like(a[:, :1])
                a = torch.cat([a, ones], dim=1)
            
            return a, g

        elif layer_type == 'conv2d':
            # Conv2d: A is derived from unfolded input patches.
            # G is derived from gradients at each spatial location.
            # Input: (B, C_in, H, W)
            # Output Grad: (B, C_out, H_out, W_out)
            
            if isinstance(input, tuple):
                a = input[0]
            else:
                a = input
                
            if isinstance(grad_output, tuple):
                g = grad_output[0]
            else:
                g = grad_output
            
            # Unfold input to form patches
            # Patches will be (B, C_in*k*k, L) where L = H_out*W_out
            k_h, k_w = layer.kernel_size
            stride = layer.stride
            padding = layer.padding
            dilation = layer.dilation
            
            a_unfolded = F.unfold(a, kernel_size=(k_h, k_w), dilation=dilation, padding=padding, stride=stride)
            # Shape: (B, C_in*k*k, L)
            # Reshape to (B*L, C_in*k*k)
            a_expanded = a_unfolded.transpose(1, 2).reshape(-1, a_unfolded.size(1))
            
            if layer.bias is not None:
                ones = torch.ones_like(a_expanded[:, :1])
                a_expanded = torch.cat([a_expanded, ones], dim=1)

            # For gradients:
            # Grad: (B, C_out, H_out, W_out)
            # Permute to (B, H_out, W_out, C_out) -> (B*L, C_out)
            g_expanded = g.permute(0, 2, 3, 1).reshape(-1, g.size(1))
            
            return a_expanded, g_expanded

        return None, None

    @staticmethod
    def compute_cov(data: torch.Tensor):
        """
        Computes E[x x^T] = (1/N) * X^T X or (1/N) * sum(x_i x_i^T).
        Assuming data is (N, D).
        Result (D, D).
        """
        if data is None:
            return None
        # (D, N) @ (N, D) -> (D, D) could be large.
        # usually batch size is N. (N, D).
        # We want (1/N) * data.T @ data
        batch_size = data.size(0)
        return torch.matmul(data.t(), data) / batch_size
