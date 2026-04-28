from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import Optimizer


class Shampoo(Optimizer):
    """Practical Shampoo optimizer with diagonal fallback for large tensors.

    This implementation keeps the constructor used by the existing experiment
    scripts. For 1D tensors or tensors with any dimension larger than
    ``max_full_factor_dim``, it uses an Adagrad-style diagonal preconditioner.
    For 2D+ tensors with manageable dimensions, it maintains one second-moment
    matrix per tensor dimension and applies inverse fourth/root Shampoo factors.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        update_freq: int = 1,
        epsilon: float = 1e-4,
        max_full_factor_dim: int = 1024,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if update_freq < 1:
            raise ValueError(f"Invalid update_freq value: {update_freq}")
        if epsilon <= 0.0:
            raise ValueError(f"Invalid epsilon value: {epsilon}")
        if max_full_factor_dim < 1:
            raise ValueError(f"Invalid max_full_factor_dim value: {max_full_factor_dim}")

        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            update_freq=update_freq,
            epsilon=epsilon,
            max_full_factor_dim=max_full_factor_dim,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue

                grad = param.grad.detach()
                if grad.is_sparse:
                    grad = grad.to_dense()

                if group["weight_decay"] != 0.0:
                    grad = grad.add(param, alpha=group["weight_decay"])

                state = self.state[param]
                if len(state) == 0:
                    self._init_state(param, grad, group, state)

                state["step"] += 1
                precond_grad = self._precondition(grad, group, state)

                momentum = group["momentum"]
                if momentum != 0.0:
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = state["momentum_buffer"] = precond_grad.clone()
                    else:
                        buf.mul_(momentum).add_(precond_grad)
                    precond_grad = buf

                param.add_(precond_grad, alpha=-group["lr"])

        return loss

    def _init_state(self, param, grad, group, state):
        shape = tuple(grad.shape)
        state["step"] = 0
        state["shape"] = shape
        state["use_full"] = self._can_use_full_factors(shape, group["max_full_factor_dim"])

        if state["use_full"]:
            state["factors"] = [
                torch.zeros(dim, dim, device=grad.device, dtype=torch.float32)
                for dim in shape
            ]
            state["inv_factors"] = [
                torch.eye(dim, device=grad.device, dtype=torch.float32)
                for dim in shape
            ]
        else:
            state["diag_accumulator"] = torch.zeros_like(grad, dtype=torch.float32)

    @staticmethod
    def _can_use_full_factors(shape: tuple[int, ...], max_dim: int) -> bool:
        return len(shape) >= 2 and all(dim <= max_dim for dim in shape)

    def _precondition(self, grad, group, state):
        if not state["use_full"]:
            acc = state["diag_accumulator"]
            acc.add_(grad.float().pow(2))
            return grad / (acc.sqrt().to(dtype=grad.dtype) + group["epsilon"])

        factors = state["factors"]
        inv_factors = state["inv_factors"]
        grad_float = grad.float()

        for axis, factor in enumerate(factors):
            mat = grad_float.moveaxis(axis, 0).reshape(factor.shape[0], -1)
            factor.add_(mat @ mat.T)

        if state["step"] == 1 or state["step"] % group["update_freq"] == 0:
            root = 2 * len(factors)
            for i, factor in enumerate(factors):
                inv_factors[i] = self._matrix_inverse_root(
                    factor,
                    root=root,
                    epsilon=group["epsilon"],
                )

        precond = grad_float
        for axis, inv_factor in enumerate(inv_factors):
            precond = torch.tensordot(inv_factor, precond, dims=([1], [axis]))
            precond = precond.movedim(0, axis)

        return precond.to(dtype=grad.dtype)

    @staticmethod
    def _matrix_inverse_root(matrix, *, root: int, epsilon: float):
        matrix = 0.5 * (matrix + matrix.T)
        eye = torch.eye(matrix.shape[0], device=matrix.device, dtype=matrix.dtype)
        matrix = matrix + epsilon * eye
        eigvals, eigvecs = torch.linalg.eigh(matrix)
        eigvals = eigvals.clamp_min(epsilon)
        inv_root = eigvals.pow(-1.0 / root)
        return (eigvecs * inv_root.unsqueeze(0)) @ eigvecs.T
