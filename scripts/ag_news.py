"""
Comparative fine-tuning of Gemma-2-9b on AG News (sh0416/ag_news) using LoRA.
Compares: AdamW, SGD, Vanilla KFAC, SAHABOSE-KFAC, EKFAC, and Shampoo.
Metrics: Accuracy, Eval Loss, Train Loss.
Diagnostics (for KFAC/Sahabose): Max LogDet, Mean Condition Number, Mean Condensation (k*), Mean Effective Rank.
"""

import gc
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from utils import extract_loss_history, load_config, plot_loss_histories
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

# Add the project root to sys.path so the local `optims` package (under src/)
# is importable when this script is run from outside the src/ directory.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# ==============================================================================
# SAHABOSE-KFAC EMBEDDED IMPLEMENTATION
# (standalone copy kept here so ag_news.py can be run without the shared package)
# ==============================================================================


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
    def extract_factors(
        layer: nn.Module, input: torch.Tensor, grad_output: torch.Tensor
    ):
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

            x_hat_1d = x_hat.reshape(-1, 1)
            ones = torch.ones_like(x_hat_1d)
            a = torch.cat([x_hat_1d, ones], dim=1)

            return a, g_flat

        if layer_type == "embedding":
            indices = input[0] if isinstance(input, tuple) else input
            g = grad_output[0] if isinstance(grad_output, tuple) else grad_output

            idx_flat = indices.reshape(-1)
            g_flat = g.reshape(-1, g.shape[-1])

            counts = torch.bincount(idx_flat, minlength=layer.num_embeddings).to(
                g_flat.dtype
            )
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


def saha_operator(
    eigenvalues: torch.Tensor, alpha_t: float, epsilon: float = 1e-6
) -> torch.Tensor:
    return (eigenvalues + epsilon).pow(alpha_t)


def bose_operator(
    eigenvalues: torch.Tensor,
    lambda_tail: float,
    mass_target: float = 0.9,
    lambda_t: float = 0.0,
) -> torch.Tensor:
    sorted_vals, indices = torch.sort(eigenvalues, descending=True)
    total_mass = sorted_vals.sum()
    p_i = sorted_vals / (total_mass + 1e-10)
    cumulative_mass = torch.cumsum(p_i, dim=0)

    mask = cumulative_mass >= mass_target
    if mask.any():
        k_star = (mask.nonzero(as_tuple=True)[0][0]).item() + 1
    else:
        k_star = len(eigenvalues)

    head_vals = sorted_vals[:k_star]
    head_weights = 1.0 / (head_vals + lambda_t)

    tail_len = len(sorted_vals) - k_star
    tail_weights = torch.full((tail_len,), 1.0 / lambda_tail, device=eigenvalues.device)

    weights_sorted = torch.cat([head_weights, tail_weights])

    return weights_sorted, indices


class SahaScheduler:
    def __init__(
        self, alpha_min: float = 0.3, alpha_max: float = 1.0, warmup_steps: int = 1000
    ):
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.warmup_steps = warmup_steps

    def get_alpha(self, step: int) -> float:
        if step >= self.warmup_steps or self.warmup_steps == 0:
            return self.alpha_max

        phase = float(step) / float(self.warmup_steps) * math.pi
        progress = 0.5 * (1 - math.cos(phase))

        return self.alpha_min + (self.alpha_max - self.alpha_min) * progress


class SahaboseKFAC(optim.Optimizer):
    def __init__(
        self,
        model,
        lr=0.001,
        damping=0.001,
        # lp_tail > damping ensures 1/lp_tail (tail_weight) < 1/(eig+damping) (head_weight)
        # for typical head eigenvalues. With LLM activations ~O(1) and damping=0.001,
        # head_weight≈1/(1+0.001)≈1. lp_tail=10 → tail_weight=0.1 < 1 ✓
        # Old default lp_tail=1.0 → tail_weight=1 ≈ head_weight for eig~1 (no suppression).
        lp_tail=10.0,
        # 0.9 leaves ~10% as tail — nearly a no-op. 0.7 gives 30% meaningful tail.
        mass_target=0.7,
        alpha_min=0.3,
        alpha_max=1.0,
        warmup_steps=1000,
        update_freq=100,
        momentum=0.9,
        weight_decay=0,
        enable_bose=True,
        max_full_factor_dim=1024,
        enable_diagnostics=False,
        diagnostics_interval=None,
        diagnostics_print=False,
        max_diagnostics_history=1000,
        capture_spectral_gains=False,
        max_captured_spectral_gains=5,
        trainable_only=False,
    ):
        defaults = dict(
            lr=lr,
            damping=damping,
            lp_tail=lp_tail,
            mass_target=mass_target,
            momentum=momentum,
            weight_decay=weight_decay,
        )
        super(SahaboseKFAC, self).__init__(model.parameters(), defaults)

        self.model = model
        self.update_freq = update_freq
        self.enable_bose = enable_bose
        self.max_full_factor_dim = max_full_factor_dim
        self.steps = 0
        self.scheduler = SahaScheduler(alpha_min, alpha_max, warmup_steps)

        self.enable_diagnostics = enable_diagnostics
        self.diagnostics_interval = (
            diagnostics_interval
            if diagnostics_interval is not None
            else self.update_freq * 10
        )
        self.diagnostics_print = diagnostics_print
        self.max_diagnostics_history = max_diagnostics_history
        self.diagnostics_history = []
        self._prev_logdet = {}  # tracks previous logdet per (layer_idx, factor_type) for delta computation

        self.capture_spectral_gains = capture_spectral_gains
        self.max_captured_spectral_gains = max_captured_spectral_gains
        self.captured_spectral_gains = {}
        self.trainable_only = trainable_only

        self.modules = []
        self.module_states = {}
        self._register_hooks()

    def _module_has_trainable_params(self, module, layer_type):
        if layer_type == "mha":
            in_proj_weight = getattr(module, "in_proj_weight", None)
            in_proj_bias = getattr(module, "in_proj_bias", None)
            return (in_proj_weight is not None and in_proj_weight.requires_grad) or (
                in_proj_bias is not None and in_proj_bias.requires_grad
            )

        if layer_type == "rnn":
            params = [
                getattr(module, "weight_ih_l0", None),
                getattr(module, "weight_hh_l0", None),
                getattr(module, "bias_ih_l0", None),
                getattr(module, "bias_hh_l0", None),
            ]
            return any(p is not None and p.requires_grad for p in params)

        weight = getattr(module, "weight", None)
        bias = getattr(module, "bias", None)
        return (weight is not None and weight.requires_grad) or (
            bias is not None and bias.requires_grad
        )

    def _register_hooks(self):
        for _, module in self.model.named_modules():
            layer_type = KFACUtils.get_layer_type(module)
            if layer_type is None:
                continue
            if self.trainable_only and not self._module_has_trainable_params(
                module, layer_type
            ):
                continue

            self.modules.append(module)
            self.module_states[module] = {
                "layer_type": layer_type,
                "a_factor": None,
                "g_factor": None,
                "inv_a": None,
                "inv_g": None,
                "a_is_diag": False,
                "g_is_diag": False,
                "spatial_size": 1,
            }
            module.register_forward_hook(self._save_input)
            module.register_full_backward_hook(self._save_grad_output)

    def _save_input(self, module, input, output):
        if module in self.module_states:
            self.module_states[module]["last_input"] = (
                input[0].detach() if isinstance(input, tuple) else input.detach()
            )

    def _save_grad_output(self, module, grad_input, grad_output):
        if module in self.module_states:
            self.module_states[module]["last_grad_output"] = (
                grad_output[0].detach()
                if isinstance(grad_output, tuple)
                else grad_output.detach()
            )

    def _ema_update(self, old_factor, new_factor, decay=0.95):
        if new_factor is None:
            return old_factor
        if old_factor is None:
            return new_factor
        return old_factor * decay + new_factor * (1 - decay)

    def _update_factors(self, module):
        state = self.module_states[module]
        if "last_input" not in state or "last_grad_output" not in state:
            return

        layer_type = state["layer_type"]
        a_raw, g_raw = KFACUtils.extract_factors(
            module, state["last_input"], state["last_grad_output"]
        )

        state["a_is_diag"] = False
        state["g_is_diag"] = False

        if a_raw is None or g_raw is None:
            del state["last_input"]
            del state["last_grad_output"]
            return

        if isinstance(a_raw, torch.Tensor) and a_raw.is_floating_point():
            a_raw = a_raw.float()
        if isinstance(g_raw, torch.Tensor) and g_raw.is_floating_point():
            g_raw = g_raw.float()

        grad_out = state["last_grad_output"]
        if isinstance(grad_out, tuple):
            grad_out = grad_out[0]

        state["spatial_size"] = (
            grad_out.size(2) * grad_out.size(3)
            if isinstance(grad_out, torch.Tensor) and grad_out.dim() == 4
            else 1
        )

        if layer_type == "embedding":
            a_cov = a_raw
            g_cov = KFACUtils.compute_cov(g_raw)
            state["a_is_diag"] = True
        else:
            in_dim = a_raw.shape[1] if a_raw.dim() == 2 else None
            if in_dim is not None and in_dim >= self.max_full_factor_dim:
                a_cov = KFACUtils.compute_diag_cov(a_raw)
                state["a_is_diag"] = True
            else:
                a_cov = KFACUtils.compute_cov(a_raw)

            out_dim = g_raw.shape[1] if g_raw.dim() == 2 else None
            if out_dim is not None and out_dim >= self.max_full_factor_dim:
                g_cov = KFACUtils.compute_diag_cov(g_raw)
                state["g_is_diag"] = True
            else:
                g_cov = KFACUtils.compute_cov(g_raw)

        if a_cov is not None and a_cov.is_floating_point():
            a_cov = a_cov.float()
        if g_cov is not None and g_cov.is_floating_point():
            g_cov = g_cov.float()
        if state["a_factor"] is not None and state["a_factor"].is_floating_point():
            state["a_factor"] = state["a_factor"].float()
        if state["g_factor"] is not None and state["g_factor"].is_floating_point():
            state["g_factor"] = state["g_factor"].float()

        state["a_factor"] = self._ema_update(state["a_factor"], a_cov)
        state["g_factor"] = self._ema_update(state["g_factor"], g_cov)

        del state["last_input"]
        del state["last_grad_output"]

    def _should_collect_diagnostics(self):
        return (
            self.enable_diagnostics
            and self.diagnostics_interval is not None
            and self.diagnostics_interval > 0
            and self.steps % self.diagnostics_interval == 0
        )

    def _compute_diagnostics(
        self, evals, lambda_t, assume_sorted=False, layer_idx=None, factor_type=None
    ):
        if not self._should_collect_diagnostics():
            return None

        trace_t = evals.sum()
        shifted = evals + lambda_t
        log_det_t = torch.log(shifted).sum()

        if assume_sorted:
            kappa_t = shifted[-1] / shifted[0]
        else:
            kappa_t = shifted.max() / shifted.min()

        p = evals / (trace_t + 1e-10)
        entropy_t = -torch.sum(p * torch.log(p + 1e-10))
        reff_t = torch.exp(entropy_t)

        if assume_sorted:
            p_desc = p.flip(0)
        else:
            p_desc, _ = torch.sort(p, descending=True)
        cumulative = torch.cumsum(p_desc, dim=0)
        k_star = int((cumulative < 0.90).sum().item()) + 1

        prev_logdet = self._prev_logdet.get((layer_idx, factor_type), None)
        logdet_delta = (
            float(log_det_t.item()) - prev_logdet if prev_logdet is not None else 0.0
        )
        self._prev_logdet[(layer_idx, factor_type)] = float(log_det_t.item())

        diagnostics = {
            "step": int(self.steps),
            "layer_idx": layer_idx,
            "factor_type": factor_type,
            "trace": float(trace_t.item()),
            "log_det": float(log_det_t.item()),
            "log_det_delta": logdet_delta,
            "kappa": float(kappa_t.item()),
            "reff": float(reff_t.item()),
            "k_star": k_star,
            "dim": int(evals.shape[0]),
        }

        self.diagnostics_history.append(diagnostics)
        if len(self.diagnostics_history) > self.max_diagnostics_history:
            self.diagnostics_history.pop(0)

        try:
            import wandb

            if wandb.run is not None:
                prefix = f"sahabose_v3"
                if layer_idx is not None:
                    prefix += f"/layer_{layer_idx}"
                if factor_type is not None:
                    prefix += f"/{factor_type}"
                wandb.log(
                    {
                        f"{prefix}/kappa": diagnostics["kappa"],
                        f"{prefix}/log_det": diagnostics["log_det"],
                        f"{prefix}/log_det_delta": diagnostics["log_det_delta"],
                        f"{prefix}/reff": diagnostics["reff"],
                        f"{prefix}/k_star": diagnostics["k_star"],
                        f"{prefix}/trace": diagnostics["trace"],
                        "step": self.steps,
                    }
                )
        except ImportError:
            pass

        if self.diagnostics_print:
            print(
                f"[SAHABOSE Diag Step {self.steps} L{layer_idx} {factor_type}] "
                f"κ: {diagnostics['kappa']:.2f}, logdet: {diagnostics['log_det']:.2f}, "
                f"Δlogdet: {logdet_delta:.2f}, reff: {diagnostics['reff']:.2f}, "
                f"k*: {k_star}/{int(evals.shape[0])}"
            )

        return diagnostics

    def _invert_diagonal_factor(self, factor, group, layer_idx=None, factor_type=None):
        evals = factor.float().clamp(min=1e-8)

        self._compute_diagnostics(
            evals,
            group["damping"],
            assume_sorted=False,
            layer_idx=layer_idx,
            factor_type=f"{factor_type}_raw",
        )

        alpha_t = self.scheduler.get_alpha(self.steps)
        evals_annealed = saha_operator(evals, alpha_t)

        self._compute_diagnostics(
            evals_annealed,
            group["damping"],
            assume_sorted=False,
            layer_idx=layer_idx,
            factor_type=f"{factor_type}_annealed",
        )

        if self.enable_bose:
            weights_sorted, indices = bose_operator(
                evals_annealed,
                group["lp_tail"],
                group["mass_target"],
                group["damping"],
            )
            inv_diag = torch.zeros_like(weights_sorted)
            inv_diag[indices] = weights_sorted
        else:
            inv_diag = 1.0 / (evals_annealed + group["damping"])

        return inv_diag

    def _invert_factor(self, factor, group, layer_idx=None, factor_type=None):
        if factor is None:
            return None

        if factor.dim() == 1:
            return self._invert_diagonal_factor(factor, group, layer_idx, factor_type)

        try:
            factor_fp32 = factor.float() if factor.is_floating_point() else factor
            try:
                evals, evecs = torch.linalg.eigh(factor_fp32)
            except Exception as err:
                msg = str(err).lower()
                if (
                    ("not implemented" not in msg)
                    and ("linalg_eigh" not in msg)
                    and ("out of memory" not in msg)
                ):
                    raise
                evals_cpu, evecs_cpu = torch.linalg.eigh(factor_fp32.detach().cpu())
                evals = evals_cpu.to(factor_fp32.device)
                evecs = evecs_cpu.to(factor_fp32.device)

            evals = evals.clamp(min=1e-8)
            self._compute_diagnostics(
                evals,
                group["damping"],
                assume_sorted=True,
                layer_idx=layer_idx,
                factor_type=f"{factor_type}_raw",
            )

            if (
                self.capture_spectral_gains
                and factor.shape[0] > 64
                and len(self.captured_spectral_gains) < self.max_captured_spectral_gains
            ):
                gains = 1.0 / (evals + group["damping"])
                key = f"step_{self.steps}_dim_{factor.shape[0]}"
                if key not in self.captured_spectral_gains:
                    self.captured_spectral_gains[key] = gains.detach().cpu().numpy()

        except torch.linalg.LinAlgError:
            return torch.eye(factor.shape[0], device=factor.device)

        alpha_t = self.scheduler.get_alpha(self.steps)
        evals_annealed = saha_operator(evals, alpha_t)

        self._compute_diagnostics(
            evals_annealed,
            group["damping"],
            assume_sorted=True,
            layer_idx=layer_idx,
            factor_type=f"{factor_type}_annealed",
        )

        if self.enable_bose:
            weights_sorted, indices = bose_operator(
                evals_annealed,
                group["lp_tail"],
                group["mass_target"],
                group["damping"],
            )
            reconstructed_weights = torch.zeros_like(weights_sorted)
            reconstructed_weights[indices] = weights_sorted
        else:
            reconstructed_weights = 1.0 / (evals_annealed + group["damping"])

        return evecs @ torch.diag(reconstructed_weights) @ evecs.t()

    def _left_precondition(self, grad, inv_factor, is_diag):
        if inv_factor is None:
            return grad

        grad_dtype = grad.dtype
        grad_work = (
            grad if grad.dtype == inv_factor.dtype else grad.to(inv_factor.dtype)
        )
        if is_diag:
            out = inv_factor.unsqueeze(1) * grad_work
        else:
            out = inv_factor @ grad_work
        return out if out.dtype == grad_dtype else out.to(grad_dtype)

    def _right_precondition(self, grad, inv_factor, is_diag):
        if inv_factor is None:
            return grad

        grad_dtype = grad.dtype
        grad_work = (
            grad if grad.dtype == inv_factor.dtype else grad.to(inv_factor.dtype)
        )
        if is_diag:
            out = grad_work * inv_factor.unsqueeze(0)
        else:
            out = grad_work @ inv_factor
        return out if out.dtype == grad_dtype else out.to(grad_dtype)

    def _apply_update_once(self, param, grad, group, updated_params):
        if param is None or grad is None:
            return
        pid = id(param)
        if pid in updated_params:
            return
        self._apply_momentum_update(param, grad, group)
        updated_params.add(pid)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        group = self.param_groups[0]

        if self.steps % self.update_freq == 0:
            print(
                f"\n[SAHABOSE] Step {self.steps}: Updating KFAC inverses for {len(self.modules)} modules..."
            )
            for i, module in enumerate(self.modules):
                if i % 10 == 0 and i > 0:
                    print(f"  - Progress: {i}/{len(self.modules)}...")
                self._update_factors(module)
                state = self.module_states[module]
                state["inv_a"] = self._invert_factor(
                    state["a_factor"], group, layer_idx=i, factor_type="A"
                )
                state["inv_g"] = self._invert_factor(
                    state["g_factor"], group, layer_idx=i, factor_type="G"
                )
            print("  - KFAC Update Complete.")

        self.steps += 1
        updated_params = set()

        for module in self.modules:
            state = self.module_states[module]
            layer_type = state["layer_type"]
            inv_a = state.get("inv_a")
            inv_g = state.get("inv_g")
            a_is_diag = state.get("a_is_diag", False)
            g_is_diag = state.get("g_is_diag", False)
            spatial_size = state.get("spatial_size", 1)

            if layer_type == "embedding":
                if (
                    getattr(module, "weight", None) is None
                    or module.weight.grad is None
                ):
                    continue

                grad = module.weight.grad
                if grad.is_sparse:
                    grad = grad.to_dense()

                precon_grad = grad
                if inv_a is not None:
                    precon_grad = self._left_precondition(precon_grad, inv_a, True)
                if inv_g is not None:
                    precon_grad = self._right_precondition(
                        precon_grad, inv_g, g_is_diag
                    )

                self._apply_update_once(
                    module.weight, precon_grad, group, updated_params
                )
                continue

            if layer_type == "mha":
                w = getattr(module, "in_proj_weight", None)
                if w is not None and w.grad is not None:
                    embed_dim = w.shape[0] // 3
                    blocks = w.grad.chunk(3, dim=0)
                    precon_blocks = []
                    for block in blocks:
                        precon = block
                        try:
                            if inv_g is not None:
                                precon = self._left_precondition(
                                    precon, inv_g, g_is_diag
                                )
                            if inv_a is not None:
                                precon = self._right_precondition(
                                    precon, inv_a, a_is_diag
                                )
                        except RuntimeError:
                            precon = block
                        precon_blocks.append(precon)
                    self._apply_update_once(
                        w, torch.cat(precon_blocks, dim=0), group, updated_params
                    )
                continue

            if layer_type == "rnn":
                w_ih = getattr(module, "weight_ih_l0", None)
                if w_ih is not None and w_ih.grad is not None:
                    precon_grad = w_ih.grad
                    try:
                        if inv_g is not None:
                            precon_grad = self._left_precondition(
                                precon_grad, inv_g, g_is_diag
                            )
                        if inv_a is not None:
                            precon_grad = self._right_precondition(
                                precon_grad, inv_a, a_is_diag
                            )
                    except RuntimeError:
                        precon_grad = w_ih.grad
                    self._apply_update_once(w_ih, precon_grad, group, updated_params)
                continue

            if layer_type == "layernorm":
                if (
                    getattr(module, "weight", None) is None
                    or module.weight.grad is None
                ):
                    continue

                has_bias = module.bias is not None and module.bias.grad is not None
                grad_w = module.weight.grad.unsqueeze(1)
                grad_full = (
                    torch.cat([grad_w, module.bias.grad.unsqueeze(1)], dim=1)
                    if has_bias
                    else grad_w
                )

                precon_grad = grad_full
                try:
                    if inv_g is not None:
                        inv_g_eff = inv_g
                        if g_is_diag:
                            if (
                                inv_g.dim() == 1
                                and inv_g.shape[0] != precon_grad.shape[0]
                            ):
                                inv_g_eff = inv_g[: precon_grad.shape[0]]
                        else:
                            if (
                                inv_g.dim() == 2
                                and inv_g.shape[0] != precon_grad.shape[0]
                            ):
                                inv_g_eff = inv_g[
                                    : precon_grad.shape[0], : precon_grad.shape[0]
                                ]
                        precon_grad = self._left_precondition(
                            precon_grad, inv_g_eff, g_is_diag
                        )

                    if inv_a is not None:
                        inv_a_eff = inv_a
                        if a_is_diag:
                            if (
                                inv_a.dim() == 1
                                and inv_a.shape[0] != precon_grad.shape[1]
                            ):
                                inv_a_eff = inv_a[: precon_grad.shape[1]]
                        else:
                            if (
                                inv_a.dim() == 2
                                and inv_a.shape[0] != precon_grad.shape[1]
                            ):
                                inv_a_eff = inv_a[
                                    : precon_grad.shape[1], : precon_grad.shape[1]
                                ]
                        precon_grad = self._right_precondition(
                            precon_grad, inv_a_eff, a_is_diag
                        )
                except RuntimeError:
                    precon_grad = grad_full

                self._apply_update_once(
                    module.weight, precon_grad[:, 0], group, updated_params
                )
                if has_bias:
                    self._apply_update_once(
                        module.bias, precon_grad[:, 1], group, updated_params
                    )
                continue

            if getattr(module, "weight", None) is None or module.weight.grad is None:
                continue

            is_conv = isinstance(module, nn.Conv2d)
            orig_shape = module.weight.grad.shape
            grad_reshape = (
                module.weight.grad.view(module.weight.grad.shape[0], -1)
                if is_conv
                else module.weight.grad
            )

            has_bias = module.bias is not None and module.bias.grad is not None
            grad_full = (
                torch.cat([grad_reshape, module.bias.grad.unsqueeze(1)], dim=1)
                if has_bias
                else grad_reshape
            )

            precon_grad_full = grad_full
            try:
                if inv_g is not None:
                    precon_grad_full = self._left_precondition(
                        precon_grad_full, inv_g, g_is_diag
                    )
                if inv_a is not None:
                    precon_grad_full = self._right_precondition(
                        precon_grad_full, inv_a, a_is_diag
                    )
                precon_grad_full = precon_grad_full / spatial_size
            except RuntimeError:
                precon_grad_full = grad_full

            if has_bias:
                precon_w = precon_grad_full[:, :-1]
                precon_b = precon_grad_full[:, -1]
            else:
                precon_w = precon_grad_full
                precon_b = None

            precon_w = precon_w.view(orig_shape) if is_conv else precon_w
            self._apply_update_once(module.weight, precon_w, group, updated_params)
            if has_bias:
                self._apply_update_once(module.bias, precon_b, group, updated_params)

        for param in self.model.parameters():
            if param.grad is None:
                continue
            if id(param) in updated_params:
                continue
            self._apply_momentum_update(param, param.grad, group)
            updated_params.add(id(param))

        return loss

    def _apply_momentum_update(self, param, grad, group):
        if group["weight_decay"] != 0:
            grad = grad.add(param.data, alpha=group["weight_decay"])

        p_state = self.state[param]
        if "momentum_buffer" not in p_state:
            buf = p_state["momentum_buffer"] = grad.clone().detach()
        else:
            buf = p_state["momentum_buffer"]
            buf.mul_(group["momentum"]).add_(grad)

        param.data.add_(buf, alpha=-group["lr"])




class AdapterCheckpointCallback(TrainerCallback):
    """Saves LoRA adapter weights at the midpoint and end of training."""

    def __init__(self, model, output_dir: str):
        self.model = model
        self.output_dir = output_dir
        self._total_steps = None
        self._mid_saved = False

    def on_train_begin(self, args, state, control, **kwargs):
        self._total_steps = state.max_steps
        print(
            f"\n[Checkpoint] Training for {self._total_steps} steps. "
            f"Mid-checkpoint at step {self._total_steps // 2}."
        )
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if self._mid_saved or self._total_steps is None:
            return control
        if state.global_step >= self._total_steps // 2:
            save_path = os.path.join(self.output_dir, "checkpoint_mid")
            self.model.save_pretrained(save_path)
            print(
                f"\n[Checkpoint] Mid-training adapter saved "
                f"(step {state.global_step}/{self._total_steps}) -> {save_path}"
            )
            self._mid_saved = True
        return control

    def on_train_end(self, args, state, control, **kwargs):
        save_path = os.path.join(self.output_dir, "checkpoint_final")
        self.model.save_pretrained(save_path)
        print(
            f"\n[Checkpoint] Final adapter saved "
            f"(step {state.global_step}) -> {save_path}"
        )
        return control


class MetricsCallback(TrainerCallback):
    def __init__(self, tokenizer, label_token_ids):
        self.tokenizer = tokenizer
        self.label_token_ids = label_token_ids  # dict mapping label_index to token_id
        self.accuracies = []
        self.peak_memory = 0.0

    def on_step_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            mem = torch.cuda.max_memory_allocated() / (1024**2)
            if mem > self.peak_memory:
                self.peak_memory = mem

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        pass


class StreamingLogCallback(TrainerCallback):
    """Appends each log event to a JSONL file immediately — one line per step."""

    def __init__(self, path: str):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return control
        with open(self.path, "a") as f:
            f.write(json.dumps({"step": state.global_step, **logs}) + "\n")
        return control


def format_ag_news_for_clm(examples, tokenizer, max_length: int = 128):
    # Labels: 1: World, 2: Sports, 3: Business, 4: Sci/Tech
    label_names = ["World", "Sports", "Business", "Sci/Tech"]
    texts = []
    for title, desc, label in zip(
        examples["title"], examples["description"], examples["label"]
    ):
        # label is 1-4, map to 0-3
        idx = label - 1
        label_name = label_names[idx]
        text = f"Title: {title}\nDescription: {desc}\nCategory: {label_name}"
        texts.append(text)

    tokenized = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
    return tokenized


def get_label_token_ids(tokenizer, label_words):
    """
    Encode label words in-context (preceded by 'Category: ') so that BPE
    tokenization matches what actually appears in the sequence.
    Falls back to direct encoding if boundary merging occurs.
    """
    prefix = "Category: "
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    prefix_len = len(prefix_ids)

    label_token_ids = []
    for word in label_words:
        full_ids = tokenizer.encode(prefix + word, add_special_tokens=False)

        if prefix_len < len(full_ids):
            # Normal case: label token(s) follow the prefix
            label_token_ids.append(full_ids[prefix_len])
        else:
            # BPE merged across the boundary — fall back to encoding word alone
            # and take the last token (handles leading-space merge edge case)
            fallback_ids = tokenizer.encode(word, add_special_tokens=False)
            label_token_ids.append(fallback_ids[-1])
            print(
                f"[WARN] BPE boundary merge for '{word}', using fallback token: {fallback_ids[-1]}"
            )

    print(f"[INFO] Label token IDs: {list(zip(label_words, label_token_ids))}")
    return label_token_ids


def compute_accuracy(model, eval_dataloader, tokenizer, device, label_words):
    model.eval()
    correct = 0
    total = 0

    # Get in-context token IDs for label words (fixes BPE leading-space mismatch)
    label_token_ids = get_label_token_ids(tokenizer, label_words)

    with torch.no_grad():
        for batch in eval_dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits  # (batch, seq_len, vocab_size)

            for i in range(input_ids.shape[0]):
                mask = labels[i] != -100
                if not mask.any():
                    continue

                valid_indices = torch.where(mask)[0]

                # Scan valid label positions for the first token that matches
                # one of our label token IDs. This is robust to multi-token
                # labels like "Sci/Tech" where last_idx would point to "Tech".
                for idx in valid_indices:
                    idx = idx.item()
                    tok = labels[i, idx].item()

                    if tok in label_token_ids:
                        # Autoregressive: position idx-1 predicts token at idx
                        pred_logits = logits[i, idx - 1, :]

                        # Only compare logits over the 4 possible label tokens
                        relevant_logits = pred_logits[label_token_ids]
                        pred_label_idx = torch.argmax(relevant_logits).item()
                        target_label_idx = label_token_ids.index(tok)

                        if pred_label_idx == target_label_idx:
                            correct += 1
                        total += 1
                        break  # only count the first label token match per sample

    accuracy = correct / total if total > 0 else 0.0
    return accuracy


def get_optimizer(opt_name, model, args):
    # All second-order optimizers inherit args.learning_rate as their base LR.
    # Returning None tells HuggingFace Trainer to use its own built-in optimizer
    # (adamw_torch for AdamW, sgd for SGD) controlled via TrainingArguments.
    if opt_name.lower() == "adamw":
        return None
    elif opt_name.lower() == "sgd":
        return None
    elif opt_name.lower() == "shampoo":
        from optims.shampoo import Shampoo

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        return Shampoo(
            trainable_params,
            lr=args.learning_rate,
            momentum=0.9,
            update_freq=50,
            max_full_factor_dim=1024,
            enable_diagnostics=True,
            diagnostics_interval=1,
        )
    elif opt_name.lower() == "ekfac":
        from optims.ekfac import EKFAC

        return EKFAC(
            model,
            lr=args.learning_rate,
            momentum=0.9,
            update_freq=50,
            epsilon=1e-4,
            max_full_factor_dim=1024,
            trainable_only=True,
            enable_diagnostics=True,
            diagnostics_interval=1,
        )
    elif opt_name.lower() in ["vanilla", "vanilla_kfac"]:
        # Vanilla KFAC: standard inversion, no Saha annealing, no Bose condensation
        return SahaboseKFAC(
            model,
            lr=args.learning_rate,
            update_freq=10,
            damping=1e-4,
            lp_tail=10.0,
            mass_target=0.7,
            momentum=0.9,
            weight_decay=0.0,
            enable_diagnostics=True,
            diagnostics_interval=10,
            diagnostics_print=False,
            enable_bose=True,
            alpha_min=1.0,  # no annealing for vanilla
            alpha_max=1.0,
            warmup_steps=0,
            trainable_only=True,
        )
    elif opt_name.lower() in ["sahabose", "sahabose_kfac"]:
        # SAHABOSE-KFAC: full Saha annealing + Bose condensation pipeline.
        # lp_tail constraint: lp_tail >> damping so tail_weight=1/lp_tail < head_weight.
        # Gemma-2-9B LoRA post-LN activations have eigenvalues ~O(1); with damping=1e-4,
        # head_weight≈1/(eig+1e-4)≈1 for eig~1. lp_tail=10 → tail_weight=0.1 < 1 ✓
        # Old lp_tail=0.01 gave tail_weight=100 >> head_weight=1 (inverted BOSE).
        # mass_target=0.7: top 70% spectral mass is "head"; 30% tail gets 0.1 weight.
        # Old mass_target=0.9 left only ~10% as tail — BOSE was nearly a no-op.
        return SahaboseKFAC(
            model,
            lr=args.learning_rate,
            update_freq=10,
            damping=1e-4,
            lp_tail=10.0,  # tail_weight=0.1 < typical head_weight~1 ✓
            mass_target=0.7,  # 30% eigenvalues suppressed as tail
            momentum=0.9,
            weight_decay=0.0,
            enable_diagnostics=True,
            diagnostics_interval=10,
            diagnostics_print=False,
            enable_bose=True,
            alpha_min=0.3,
            alpha_max=1.0,
            warmup_steps=1000,
            trainable_only=True,
        )
    return None


def aggregate_diagnostics(opt):
    """
    Aggregate diagnostics from optimizer history.
    SAHABOSE stores entries with a factor_type field (_annealed preferred over _raw).
    EKFAC and Shampoo store plain entries with no factor_type; all entries are used.
    """
    diagnostics = {
        "max_logdet": 0.0,
        "mean_kappa": 0.0,
        "mean_kstar": 0.0,
        "mean_reff": 0.0,
    }

    if opt is None or not hasattr(opt, "diagnostics_history"):
        return diagnostics

    history = opt.diagnostics_history
    if not history:
        return diagnostics

    # SAHABOSE entries carry a factor_type key; EKFAC/Shampoo entries do not.
    if "factor_type" in history[0]:
        factors = [d for d in history if "_annealed" in (d.get("factor_type") or "")]
        if not factors:
            factors = [d for d in history if "_raw" in (d.get("factor_type") or "")]
    else:
        factors = history

    if not factors:
        return diagnostics

    diagnostics["max_logdet"] = max(d["log_det"] for d in factors)
    diagnostics["mean_kappa"] = sum(d["kappa"] for d in factors) / len(factors)
    diagnostics["mean_kstar"] = sum(d["k_star"] for d in factors) / len(factors)
    diagnostics["mean_reff"] = sum(d["reff"] for d in factors) / len(factors)

    return diagnostics


def run_training_for_optimizer(
    opt_name,
    model,
    args,
    tokenized_train,
    tokenized_eval,
    tokenizer,
    data_collator,
    device,
    bf16,
):
    print(f"\n{'=' * 60}")
    print(f"RUNNING OPTIMIZER: {opt_name}")
    print(f"{'=' * 60}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    opt = get_optimizer(opt_name, model, args)

    opt_out_dir = os.path.join(args.output_dir, opt_name.replace(" ", "_").lower())
    training_args = TrainingArguments(
        output_dir=opt_out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        logging_steps=10,
        eval_strategy="no",  # Manual eval for accuracy
        save_strategy="no",
        report_to="wandb" if getattr(args, "use_wandb", False) else "none",
        run_name=f"ag_news_{opt_name}",
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
        use_cpu=(device.type == "cpu"),
        bf16=False,
        fp16=False,
    )

    if opt_name.lower() == "adamw":
        training_args.optim = "adamw_torch"
    elif opt_name.lower() == "sgd":
        training_args.optim = "sgd"

    os.makedirs(opt_out_dir, exist_ok=True)
    mem_cb = MetricsCallback(tokenizer, {})
    ckpt_cb = AdapterCheckpointCallback(model, opt_out_dir)
    log_cb = StreamingLogCallback(os.path.join(opt_out_dir, "logs.jsonl"))
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=data_collator,
        callbacks=[mem_cb, ckpt_cb, log_cb],
        optimizers=(opt, None) if opt is not None else (None, None),
    )

    start_time = time.time()
    train_res = trainer.train()
    train_time = time.time() - start_time

    # Manual evaluation for accuracy (with fixed label token ID computation)
    eval_dataloader = trainer.get_eval_dataloader()
    label_words = ["World", "Sports", "Business", "Sci/Tech"]
    accuracy = compute_accuracy(model, eval_dataloader, tokenizer, device, label_words)

    # Eval loss via Trainer
    eval_res = trainer.evaluate()
    history = extract_loss_history(trainer.state.log_history)

    # Diagnostics (KFAC/Sahabose only)
    diagnostics = aggregate_diagnostics(opt)

    return {
        "time": train_time,
        "peak_mem": mem_cb.peak_memory,
        "train_loss": train_res.training_loss,
        "eval_loss": eval_res["eval_loss"],
        "accuracy": accuracy,
        "diagnostics": diagnostics,
        "history": history,
        "checkpoint_mid": os.path.join(opt_out_dir, "checkpoint_mid"),
        "checkpoint_final": os.path.join(opt_out_dir, "checkpoint_final"),
    }


def main():
    # ------------------------------------------------------------------
    # Config loading — all hyperparameters come from the YAML file.
    # Edit configs/ag_news.yaml to change model, dataset, LoRA, or
    # optimizer settings without touching this script.
    # ------------------------------------------------------------------
    import argparse
    parser = argparse.ArgumentParser(description="AG News LoRA optimizer benchmark")
    parser.add_argument("--config", required=True, metavar="PATH",
                        help="Path to YAML config file (e.g. configs/ag_news.yaml)")
    args = load_config(parser.parse_args().config)

    # args fields used throughout:
    #   args.model_name, args.dataset_size, args.eval_size, args.max_length
    #   args.epochs, args.batch_size, args.learning_rate (AdamW/SGD base LR)
    #   args.warmup_ratio, args.max_grad_norm, args.seed, args.output_dir
    #   args.optimizers (list), args.use_wandb, args.wandb_project
    #   args.lora_r, args.lora_alpha, args.lora_dropout
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    if getattr(args, "use_wandb", False):
        import wandb

        os.environ["WANDB_PROJECT"] = args.wandb_project

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        device = torch.device("cpu")

    bf16 = device.type == "cuda"

    # ------------------------------------------------------------------
    # Tokenizer — pad token must exist for DataCollatorForLanguageModeling
    # ------------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ------------------------------------------------------------------
    # Dataset — AG News has 4 classes: World, Sports, Business, Sci/Tech.
    # args.dataset_size / args.eval_size cap the splits for quick runs.
    # ------------------------------------------------------------------
    print("Loading AG News (sh0416/ag_news)...")
    dataset = load_dataset("sh0416/ag_news")
    dataset_train = dataset["train"]
    dataset_eval = dataset["test"]

    if args.dataset_size is not None:
        dataset_train = dataset_train.select(
            range(min(args.dataset_size, len(dataset_train)))
        )
    if args.eval_size is not None:
        dataset_eval = dataset_eval.select(
            range(min(args.eval_size, len(dataset_eval)))
        )

    print(f"Train size: {len(dataset_train)}, Eval size: {len(dataset_eval)}")

    # Tokenize: each example is formatted as a CLM prompt ending with the label word.
    # Accuracy is computed by comparing logits over the 4 label tokens at that position.
    tokenized_train = dataset_train.map(
        lambda ex: format_ag_news_for_clm(ex, tokenizer, max_length=args.max_length),
        batched=True,
        remove_columns=dataset_train.column_names,
    )
    tokenized_eval = dataset_eval.map(
        lambda ex: format_ag_news_for_clm(ex, tokenizer, max_length=args.max_length),
        batched=True,
        remove_columns=dataset_eval.column_names,
    )

    # mlm=False: causal LM (next-token prediction), not masked LM
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # ------------------------------------------------------------------
    # LoRA model factory — called fresh for each optimizer so weights
    # are never shared between runs (fair comparison).
    # LoRA rank/alpha/dropout come from args.lora_r/lora_alpha/lora_dropout.
    # ------------------------------------------------------------------
    def get_lora_model():
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, torch_dtype=torch.float32, attn_implementation="sdpa"
        )
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "v_proj"],
        )
        return get_peft_model(model, lora_config)

    # ------------------------------------------------------------------
    # Training loop — each optimizer runs independently on a fresh model.
    # Memory is explicitly freed between runs to avoid OOM on large models.
    # ------------------------------------------------------------------
    results = {}
    for opt_name in args.optimizers:
        model = get_lora_model()
        res = run_training_for_optimizer(
            opt_name,
            model,
            args,
            tokenized_train,
            tokenized_eval,
            tokenizer,
            data_collator,
            device,
            bf16,
        )
        results[opt_name] = res
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Final Report
    print("\n" + "=" * 110)
    print(
        f"{'Optimizer':<15} | {'Acc':<8} | {'Eval Loss':<10} | {'Train Loss':<10} | "
        f"{'Max LogDet':<10} | {'Mean Kappa':<10} | {'Mean k*':<8} | {'Mean r_eff':<10} | {'Time (s)':<10}"
    )
    print("-" * 110)
    for opt in args.optimizers:
        r = results[opt]
        d = r["diagnostics"]
        print(
            f"{opt:<15} | {r['accuracy']:<8.4f} | {r['eval_loss']:<10.4f} | {r['train_loss']:<10.4f} | "
            f"{d.get('max_logdet', 0):<10.2f} | {d.get('mean_kappa', 0):<10.2f} | "
            f"{d.get('mean_kstar', 0):<8.2f} | {d.get('mean_reff', 0):<10.2f} | "
            f"{r['time']:<10.1f}"
        )
    print("=" * 110)

    plot_path = plot_loss_histories(
        {opt: results[opt]["history"] for opt in args.optimizers},
        os.path.join(args.output_dir, "ag_news_loss_curves.png"),
        "AG News Training Dynamics",
    )
    print(f"Loss plot saved to: {plot_path}")

    print("\n--- Checkpoint Paths ---")
    for opt in args.optimizers:
        r = results[opt]
        print(
            f"  {opt:<15}  mid -> {r['checkpoint_mid']}"
            f"\n  {'':15}  end -> {r['checkpoint_final']}"
        )


if __name__ == "__main__":
    main()
