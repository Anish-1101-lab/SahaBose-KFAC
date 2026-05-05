from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer


class EKFAC(Optimizer):
    """Practical EKFAC with diagonal fallback for unsupported or oversized tensors.

    The optimizer keeps Kronecker eigenbases for supported `Linear` and `Conv2d`
    modules, tracks the gradient second moment in that eigenbasis, and applies a
    diagonal preconditioner there. Parameters that do not belong to a supported
    small-enough module fall back to an Adagrad-style diagonal preconditioner.
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        update_freq: int = 10,
        epsilon: float = 1e-4,
        factor_decay: float = 0.95,
        diag_decay: float = 0.95,
        max_full_factor_dim: int = 1024,
        trainable_only: bool = False,
    ) -> None:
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
        if not (0.0 <= factor_decay < 1.0):
            raise ValueError(f"Invalid factor_decay value: {factor_decay}")
        if not (0.0 <= diag_decay < 1.0):
            raise ValueError(f"Invalid diag_decay value: {diag_decay}")
        if max_full_factor_dim < 1:
            raise ValueError(
                f"Invalid max_full_factor_dim value: {max_full_factor_dim}"
            )

        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            update_freq=update_freq,
            epsilon=epsilon,
            factor_decay=factor_decay,
            diag_decay=diag_decay,
            max_full_factor_dim=max_full_factor_dim,
        )
        super().__init__(model.parameters(), defaults)

        self.model = model
        self.update_freq = update_freq
        self.max_full_factor_dim = max_full_factor_dim
        self.trainable_only = trainable_only

        self.steps = 0
        self.diagnostics_history: list[dict] = []
        self.modules: list[nn.Module] = []
        self.module_states: dict[nn.Module, dict] = {}
        self._register_hooks()

    def _register_hooks(self) -> None:
        for module in self.model.modules():
            if not isinstance(module, (nn.Linear, nn.Conv2d)):
                continue
            if self.trainable_only and not self._module_has_trainable_params(module):
                continue

            self.modules.append(module)
            self.module_states[module] = {
                "factor_a": None,
                "factor_g": None,
                "eigvec_a": None,
                "eigvec_g": None,
                "kfe_diag": None,
                "use_full": False,
                "last_input": None,
                "last_grad_output": None,
            }
            module.register_forward_hook(self._save_input)
            module.register_full_backward_pre_hook(self._save_grad_output)

    @staticmethod
    def _module_has_trainable_params(module: nn.Module) -> bool:
        weight = getattr(module, "weight", None)
        bias = getattr(module, "bias", None)
        return (weight is not None and weight.requires_grad) or (
            bias is not None and bias.requires_grad
        )

    def _save_input(self, module: nn.Module, inputs, _output) -> None:
        state = self.module_states.get(module)
        if state is None or not inputs:
            return
        state["last_input"] = inputs[0].detach()

    def _save_grad_output(self, module: nn.Module, grad_output) -> None:
        state = self.module_states.get(module)
        if state is None or not grad_output:
            return
        state["last_grad_output"] = grad_output[0].detach()

    @staticmethod
    def _ema_update(old: torch.Tensor | None, new: torch.Tensor, decay: float):
        if old is None:
            return new
        return old.mul(decay).add(new, alpha=1.0 - decay)

    @staticmethod
    def _safe_eigh(matrix: torch.Tensor, epsilon: float) -> tuple[torch.Tensor, torch.Tensor]:
        matrix = 0.5 * (matrix + matrix.T)
        eye = torch.eye(matrix.shape[0], device=matrix.device, dtype=matrix.dtype)
        regularized = matrix + epsilon * eye
        try:
            evals, evecs = torch.linalg.eigh(regularized)
        except RuntimeError:
            evals_cpu, evecs_cpu = torch.linalg.eigh(regularized.detach().cpu())
            evals = evals_cpu.to(regularized.device)
            evecs = evecs_cpu.to(regularized.device)
        return evals.clamp_min(epsilon), evecs

    @staticmethod
    def _compute_covariance(data: torch.Tensor) -> torch.Tensor:
        batch = max(int(data.shape[0]), 1)
        return data.T @ data / batch

    def _extract_factors(
        self,
        module: nn.Module,
        last_input: torch.Tensor,
        last_grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(module, nn.Linear):
            a = last_input
            g = last_grad_output
            if a.dim() > 2:
                a = a.reshape(-1, a.shape[-1])
            if g.dim() > 2:
                g = g.reshape(-1, g.shape[-1])
            if module.bias is not None:
                ones = torch.ones(
                    (a.shape[0], 1),
                    device=a.device,
                    dtype=a.dtype,
                )
                a = torch.cat([a, ones], dim=1)
            return a.float(), g.float()

        if isinstance(module, nn.Conv2d):
            a = F.unfold(
                last_input,
                kernel_size=module.kernel_size,
                dilation=module.dilation,
                padding=module.padding,
                stride=module.stride,
            )
            a = a.transpose(1, 2).reshape(-1, a.shape[1])
            if module.bias is not None:
                ones = torch.ones(
                    (a.shape[0], 1),
                    device=a.device,
                    dtype=a.dtype,
                )
                a = torch.cat([a, ones], dim=1)

            g = last_grad_output.permute(0, 2, 3, 1).reshape(
                -1, last_grad_output.shape[1]
            )
            return a.float(), g.float()

        raise TypeError(f"Unsupported module type: {type(module)!r}")

    def _refresh_module_state(self, module: nn.Module, group: dict) -> None:
        state = self.module_states[module]
        last_input = state.get("last_input")
        last_grad_output = state.get("last_grad_output")
        if last_input is None or last_grad_output is None:
            return

        a_raw, g_raw = self._extract_factors(module, last_input, last_grad_output)
        state["last_input"] = None
        state["last_grad_output"] = None

        a_cov = self._compute_covariance(a_raw)
        g_cov = self._compute_covariance(g_raw)
        state["factor_a"] = self._ema_update(
            state["factor_a"], a_cov, group["factor_decay"]
        )
        state["factor_g"] = self._ema_update(
            state["factor_g"], g_cov, group["factor_decay"]
        )

        a_dim = int(state["factor_a"].shape[0])
        g_dim = int(state["factor_g"].shape[0])
        state["use_full"] = (
            a_dim <= group["max_full_factor_dim"]
            and g_dim <= group["max_full_factor_dim"]
        )
        if not state["use_full"]:
            state["eigvec_a"] = None
            state["eigvec_g"] = None
            state["kfe_diag"] = None
            return

        _, state["eigvec_a"] = self._safe_eigh(state["factor_a"], group["epsilon"])
        _, state["eigvec_g"] = self._safe_eigh(state["factor_g"], group["epsilon"])
        if state["kfe_diag"] is not None:
            expected_shape = (
                state["eigvec_g"].shape[0],
                state["eigvec_a"].shape[0],
            )
            if tuple(state["kfe_diag"].shape) != expected_shape:
                state["kfe_diag"] = None

    @staticmethod
    def _reshape_module_grad(module: nn.Module) -> tuple[torch.Tensor, tuple[int, ...]]:
        grad = module.weight.grad
        if isinstance(module, nn.Conv2d):
            return grad.reshape(grad.shape[0], -1), tuple(grad.shape)
        return grad, tuple(grad.shape)

    def _compute_module_preconditioned_grad(
        self,
        module: nn.Module,
        state: dict,
        group: dict,
    ) -> torch.Tensor | None:
        if module.weight.grad is None:
            return None
        if not state.get("use_full"):
            return None
        eigvec_a = state.get("eigvec_a")
        eigvec_g = state.get("eigvec_g")
        if eigvec_a is None or eigvec_g is None:
            return None

        grad_matrix, _ = self._reshape_module_grad(module)
        has_bias = module.bias is not None and module.bias.grad is not None
        if has_bias:
            grad_matrix = torch.cat(
                [grad_matrix, module.bias.grad.unsqueeze(1)],
                dim=1,
            )

        grad_kfe = eigvec_g.T @ grad_matrix.float() @ eigvec_a
        squared = grad_kfe.pow(2)
        kfe_diag = state.get("kfe_diag")
        if kfe_diag is None:
            kfe_diag = squared
        else:
            kfe_diag = kfe_diag.mul(group["diag_decay"]).add(
                squared,
                alpha=1.0 - group["diag_decay"],
            )
        state["kfe_diag"] = kfe_diag

        denom = kfe_diag.sqrt().add_(group["epsilon"])
        precond = eigvec_g @ (grad_kfe / denom) @ eigvec_a.T
        return precond.to(dtype=module.weight.grad.dtype)

    def _apply_update(self, param: torch.nn.Parameter, grad: torch.Tensor, group: dict) -> None:
        if grad.is_sparse:
            grad = grad.to_dense()

        update = grad
        if group["weight_decay"] != 0.0:
            update = update.add(param, alpha=group["weight_decay"])

        momentum = group["momentum"]
        if momentum != 0.0:
            state = self.state[param]
            buf = state.get("momentum_buffer")
            if buf is None:
                buf = state["momentum_buffer"] = update.clone().detach()
            else:
                buf.mul_(momentum).add_(update)
            update = buf

        param.add_(update.to(dtype=param.dtype), alpha=-group["lr"])

    def _diagonal_fallback(self, param: torch.nn.Parameter, grad: torch.Tensor, group: dict) -> None:
        state = self.state[param]
        acc = state.get("diag_accumulator")
        grad_float = grad.float()
        if acc is None:
            acc = state["diag_accumulator"] = torch.zeros_like(grad_float)
        acc.add_(grad_float.pow(2))
        precond = grad_float / (acc.sqrt() + group["epsilon"])
        self._apply_update(param, precond.to(dtype=grad.dtype), group)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.steps += 1
        updated_params: set[int] = set()

        for group in self.param_groups:
            if self.steps == 1 or self.steps % group["update_freq"] == 0:
                for module in self.modules:
                    self._refresh_module_state(module, group)

            for module in self.modules:
                state = self.module_states[module]
                precond = self._compute_module_preconditioned_grad(module, state, group)
                if precond is None:
                    continue

                weight_shape = tuple(module.weight.grad.shape)
                has_bias = module.bias is not None and module.bias.grad is not None
                if has_bias:
                    weight_update = precond[:, :-1]
                    bias_update = precond[:, -1]
                else:
                    weight_update = precond
                    bias_update = None

                if isinstance(module, nn.Conv2d):
                    weight_update = weight_update.reshape(weight_shape)

                self._apply_update(module.weight, weight_update, group)
                updated_params.add(id(module.weight))
                if has_bias:
                    self._apply_update(module.bias, bias_update, group)
                    updated_params.add(id(module.bias))

            for param in group["params"]:
                if param.grad is None or id(param) in updated_params:
                    continue
                self._diagonal_fallback(param, param.grad.detach(), group)
                updated_params.add(id(param))

        return loss
