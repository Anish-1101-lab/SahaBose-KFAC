import abc
import sys
from pathlib import Path

import torch
import torch.nn as nn

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from utils import KFACUtils


class BaseLayerUpdater(abc.ABC):
    def __init__(self, module: nn.Module):
        self.module = module

    @abc.abstractmethod
    def extract_factors(self, input, grad_output):
        pass

    @abc.abstractmethod
    def precondition(self, grad, inv_a, inv_g, a_is_diag, g_is_diag, **kwargs):
        pass

    @abc.abstractmethod
    def handles(self, module: nn.Module) -> bool:
        pass


class LinearLayerUpdater(BaseLayerUpdater):
    def extract_factors(self, input, grad_output):
        return KFACUtils.extract_factors(self.module, input, grad_output)

    def precondition(self, grad, inv_a, inv_g, a_is_diag, g_is_diag, **kwargs):
        precon = grad
        if inv_g is not None:
            precon = _left_multiply(precon, inv_g, g_is_diag)
        if inv_a is not None:
            precon = _right_multiply(precon, inv_a, a_is_diag)
        return precon

    def handles(self, module):
        return isinstance(module, nn.Linear)


class EmbeddingLayerUpdater(BaseLayerUpdater):
    def extract_factors(self, input, grad_output):
        return KFACUtils.extract_factors(self.module, input, grad_output)

    def precondition(self, grad, inv_a, inv_g, a_is_diag, g_is_diag, **kwargs):
        precon = grad.to_dense() if grad.is_sparse else grad
        if inv_a is not None:
            precon = _left_multiply(precon, inv_a, True)
        if inv_g is not None:
            precon = _right_multiply(precon, inv_g, g_is_diag)
        return precon

    def handles(self, module):
        return isinstance(module, nn.Embedding)



class PositionalEmbeddingLayerUpdater(BaseLayerUpdater):
    def extract_factors(self, input, grad_output):
        return KFACUtils.extract_factors(self.module, input, grad_output)

    def precondition(self, grad, inv_a, inv_g, a_is_diag, g_is_diag, **kwargs):
        precon = grad if grad.dim() > 1 else grad.unsqueeze(0)

        if inv_a is not None:
            precon = _left_multiply(precon, inv_a, a_is_diag)
        if inv_g is not None:
            precon = _right_multiply(precon, inv_g, g_is_diag)

        return precon if grad.dim() > 1 else precon.squeeze(0)

    def handles(self, module):
        class_embedding = getattr(module, "class_embedding", None)
        position_embedding = getattr(module, "position_embedding", None)
        return isinstance(class_embedding, nn.Parameter) and isinstance(position_embedding, nn.Parameter)

class Conv2dLayerUpdater(BaseLayerUpdater):
    def extract_factors(self, input, grad_output):
        return KFACUtils.extract_factors(self.module, input, grad_output)

    def precondition(self, grad, inv_a, inv_g, a_is_diag, g_is_diag, **kwargs):
        spatial_size = kwargs.get("spatial_size", 1)
        orig_shape = grad.shape
        grad_2d = grad.view(grad.shape[0], -1)

        precon = grad_2d
        if inv_g is not None:
            precon = _left_multiply(precon, inv_g, g_is_diag)
        if inv_a is not None:
            precon = _right_multiply(precon, inv_a, a_is_diag)

        precon = precon / max(spatial_size, 1)
        return precon.view(orig_shape)

    def handles(self, module):
        return isinstance(module, nn.Conv2d)


class LayerNormUpdater(BaseLayerUpdater):
    def extract_factors(self, input, grad_output):
        return KFACUtils.extract_factors(self.module, input, grad_output)

    def precondition(self, grad, inv_a, inv_g, a_is_diag, g_is_diag, **kwargs):
        precon = grad
        if precon.dim() == 1:
            precon = precon.unsqueeze(1)

        if inv_g is not None:
            inv_g_eff = _match_left(inv_g, precon.shape[0], g_is_diag)
            precon = _left_multiply(precon, inv_g_eff, g_is_diag)
        if inv_a is not None:
            inv_a_eff = _match_right(inv_a, precon.shape[1], a_is_diag)
            precon = _right_multiply(precon, inv_a_eff, a_is_diag)

        return precon.squeeze(1) if grad.dim() == 1 else precon

    def handles(self, module):
        return isinstance(module, nn.LayerNorm)


def _left_multiply(grad: torch.Tensor, inv_factor: torch.Tensor, is_diag: bool) -> torch.Tensor:
    grad_dtype = grad.dtype
    grad_work = grad if grad.dtype == inv_factor.dtype else grad.to(inv_factor.dtype)
    if is_diag:
        out = inv_factor.unsqueeze(1) * grad_work
    else:
        out = inv_factor @ grad_work
    return out if out.dtype == grad_dtype else out.to(grad_dtype)


def _right_multiply(grad: torch.Tensor, inv_factor: torch.Tensor, is_diag: bool) -> torch.Tensor:
    grad_dtype = grad.dtype
    grad_work = grad if grad.dtype == inv_factor.dtype else grad.to(inv_factor.dtype)
    if is_diag:
        out = grad_work * inv_factor.unsqueeze(0)
    else:
        out = grad_work @ inv_factor
    return out if out.dtype == grad_dtype else out.to(grad_dtype)


def _match_left(inv_factor: torch.Tensor, target_rows: int, is_diag: bool) -> torch.Tensor:
    if is_diag and inv_factor.dim() == 1 and inv_factor.shape[0] != target_rows:
        return inv_factor[:target_rows]
    if (not is_diag) and inv_factor.dim() == 2 and inv_factor.shape[0] != target_rows:
        return inv_factor[:target_rows, :target_rows]
    return inv_factor


def _match_right(inv_factor: torch.Tensor, target_cols: int, is_diag: bool) -> torch.Tensor:
    if is_diag and inv_factor.dim() == 1 and inv_factor.shape[0] != target_cols:
        return inv_factor[:target_cols]
    if (not is_diag) and inv_factor.dim() == 2 and inv_factor.shape[0] != target_cols:
        return inv_factor[:target_cols, :target_cols]
    return inv_factor
