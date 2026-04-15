import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from layers import (
    precondition_embedding_grad,
    precondition_layernorm_grads,
    precondition_mha_in_proj_grad,
    precondition_positional_grad,
    precondition_rnn_weight_ih_grad,
    precondition_weight_bias_grad,
    row_count_for_param,
)
from operators import bose_operator, saha_operator
from utils import KFACUtils, SahaScheduler


class SaberKFAC(optim.Optimizer):
    """Run SABER-KFAC over the model's supported trainable modules.

    This optimizer tracks Kronecker factors, inverts them with damping and
    SABER shaping, and uses them to precondition parameter gradients.
    It returns the optional closure loss, like a standard PyTorch optimizer.
    It is wired to the hook registration, factor refresh, and per-layer
    preconditioning helpers below, which is what makes the update path work.
    """

    def __init__(
        self,
        model,
        lr=0.001,
        damping=0.001,
        lp_tail=1.0,
        mass_target=0.9,
        alpha_min=0.3,
        alpha_max=1.0,
        warmup_steps=1000,
        update_freq=100,
        momentum=0.9,
        weight_decay=0,
        enable_bose=True,
        max_full_factor_dim=2048,
        enable_diagnostics=False,
        diagnostics_interval=None,
        diagnostics_print=False,
        max_diagnostics_history=1000,
        capture_spectral_gains=False,
        max_captured_spectral_gains=5,
        trainable_only=False,
        lora_only=False,
        debug_registration=False,
    ):
        defaults = dict(
            lr=lr,
            damping=damping,
            lp_tail=lp_tail,
            mass_target=mass_target,
            momentum=momentum,
            weight_decay=weight_decay,
        )
        super(SaberKFAC, self).__init__(model.parameters(), defaults)

        self.model = model
        self.update_freq = update_freq
        self.enable_bose = enable_bose
        self.max_full_factor_dim = max_full_factor_dim
        self.steps = 0
        self.scheduler = SahaScheduler(alpha_min, alpha_max, warmup_steps)

        self.enable_diagnostics = enable_diagnostics
        self.diagnostics_interval = (
            diagnostics_interval if diagnostics_interval is not None else self.update_freq * 10
        )
        self.diagnostics_print = diagnostics_print
        self.max_diagnostics_history = max_diagnostics_history
        self.diagnostics_history = []

        self.capture_spectral_gains = capture_spectral_gains
        self.max_captured_spectral_gains = max_captured_spectral_gains
        self.captured_spectral_gains = {}
        self.trainable_only = trainable_only
        self.lora_only = lora_only
        self.debug_registration = debug_registration

        self.modules = []
        self.module_states = {}
        self._register_hooks()

    def _module_has_trainable_params(self, module, layer_type):
        if layer_type == "mha":
            in_proj_weight = getattr(module, "in_proj_weight", None)
            in_proj_bias = getattr(module, "in_proj_bias", None)
            return (
                (in_proj_weight is not None and in_proj_weight.requires_grad)
                or (in_proj_bias is not None and in_proj_bias.requires_grad)
            )

        if layer_type == "rnn":
            params = [
                getattr(module, "weight_ih_l0", None),
                getattr(module, "weight_hh_l0", None),
                getattr(module, "bias_ih_l0", None),
                getattr(module, "bias_hh_l0", None),
            ]
            return any(p is not None and p.requires_grad for p in params)

        if layer_type == "positional_embedding":
            class_embedding = getattr(module, "class_embedding", None)
            position_embedding = getattr(module, "position_embedding", None)
            return (
                (class_embedding is not None and class_embedding.requires_grad)
                or (position_embedding is not None and position_embedding.requires_grad)
            )

        weight = getattr(module, "weight", None)
        bias = getattr(module, "bias", None)
        return (
            (weight is not None and weight.requires_grad)
            or (bias is not None and bias.requires_grad)
        )

    def _register_hooks(self):
        """Attach forward and backward hooks to modules tracked by SABER.

        This function decides which modules participate in factor collection
        and records per-module state used later in the optimizer step.
        It returns nothing and instead populates ``self.modules`` and
        ``self.module_states`` in place.
        It is wired to initialization, so a bad registration pass means the
        optimizer never sees the layers it is supposed to precondition.
        """
        for name, module in self.model.named_modules():
            layer_type = KFACUtils.get_layer_type(module)
            if layer_type is None:
                continue
            if self.trainable_only and not self._module_has_trainable_params(module, layer_type):
                continue
            if self.trainable_only and self.lora_only and layer_type == "linear":
                if "lora" not in name.lower():
                    continue

            self.modules.append(module)
            # Each tracked module gets a small state bundle for factors,
            # their inverses, and shape metadata reused during step().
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
            if layer_type not in {"embedding", "positional_embedding"}:
                module.register_full_backward_hook(self._save_grad_output)

        if self.debug_registration:
            self._print_registration_summary()

    def _print_registration_summary(self):
        print(f"SABER: {len(self.modules)} modules registered")
        # Each helper owns one layer family so the step loop stays readable.
        for module in self.modules:
            # Dispatch into a layer-specific helper so the control flow here
            # stays about orchestration rather than matrix-shape details.
            state = self.module_states[module]
            weight = getattr(module, "weight", None)
            weight_shape = tuple(weight.shape) if isinstance(weight, torch.Tensor) else "N/A"
            print(f"  {state['layer_type']}: {module.__class__.__name__} weight={weight_shape}")

    def _save_input(self, module, input, output):
        """Capture the forward-side tensor needed to build the A factor.

        This function stores the latest module input and, for embedding-style
        layers, also installs a tensor hook to catch output gradients safely.
        It returns nothing and mutates the module's cached hook state.
        It is wired to the registered forward hooks, so this is the entry
        point that seeds factor extraction for every later update step.
        """
        if module in self.module_states and self.steps % self.update_freq == 0:
            a = input[0] if isinstance(input, tuple) else input
            if isinstance(a, torch.Tensor):
                a = a.detach()
            self.module_states[module]["last_input"] = (a,)

            # Avoid module backward hooks for embedding-style layers because
            # some models do in-place ops on their outputs (e.g., x += pos),
            # which conflicts with BackwardHookFunction views.
            layer_type = self.module_states[module]["layer_type"]
            if layer_type in {"embedding", "positional_embedding"}:
                out = output[0] if isinstance(output, tuple) else output
                if isinstance(out, torch.Tensor) and out.requires_grad:
                    def _capture_grad(grad, m=module, opt=self):
                        if m in opt.module_states and opt.steps % opt.update_freq == 0:
                            opt.module_states[m]["last_grad_output"] = (grad.detach(),)
                    out.register_hook(_capture_grad)

    def _save_grad_output(self, module, grad_input, grad_output):
        """Capture the backward-side tensor needed to build the G factor.

        This function stores the module output gradient from the current
        backward pass when the optimizer is due to refresh factors.
        It returns nothing and updates cached hook state in place.
        It is wired to the backward hooks, so it completes the pair of
        tensors that ``_update_factors`` needs in order to compute covariances.
        """
        if module in self.module_states and self.steps % self.update_freq == 0:
            g = grad_output[0] if isinstance(grad_output, tuple) else grad_output
            if isinstance(g, torch.Tensor):
                g = g.detach()
            self.module_states[module]["last_grad_output"] = (g,)

    def _ema_update(self, old_factor, new_factor, decay=0.95):
        if new_factor is None:
            return old_factor
        if old_factor is None:
            return new_factor
        return old_factor * decay + new_factor * (1 - decay)

    def _update_factors(self, module):
        """Turn cached hook tensors into fresh A and G covariance estimates.

        This function extracts raw factors, chooses full or diagonal covariance
        forms, and folds the result into the running EMA state.
        It returns nothing and updates ``a_factor``, ``g_factor``, and related
        metadata inside ``self.module_states``.
        It is wired to ``step()``, where these refreshed factors are inverted
        and used to drive the actual preconditioned optimizer update.
        """
        state = self.module_states[module]
        if "last_input" not in state or "last_grad_output" not in state:
            state.pop("last_input", None)
            state.pop("last_grad_output", None)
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

        if layer_type in {"embedding", "positional_embedding"}:
            a_cov = a_raw
            g_cov = KFACUtils.compute_cov(g_raw)
            state["a_is_diag"] = True
        else:
            in_dim = a_raw.shape[1] if a_raw.dim() == 2 else None
            if in_dim is not None and in_dim > self.max_full_factor_dim:
                a_cov = KFACUtils.compute_diag_cov(a_raw)
                state["a_is_diag"] = True
            else:
                a_cov = KFACUtils.compute_cov(a_raw)

            out_dim = g_raw.shape[1] if g_raw.dim() == 2 else None
            if out_dim is not None and out_dim > self.max_full_factor_dim:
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

    def _compute_k_star(self, eigenvalues, mass_target):
        sorted_vals, _ = torch.sort(eigenvalues, descending=True)
        total_mass = sorted_vals.sum()
        p = sorted_vals / (total_mass + 1e-10)
        cumulative_mass = torch.cumsum(p, dim=0)
        mask = cumulative_mass >= mass_target
        if mask.any():
            return int((mask.nonzero(as_tuple=True)[0][0]).item() + 1)
        return int(len(eigenvalues))

    def _compute_diagnostics(self, evals, lambda_t, assume_sorted=False, k_star=None):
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
        k_star_t = self._compute_k_star(evals, self.param_groups[0]["mass_target"]) if k_star is None else k_star

        diagnostics = {
            "step": int(self.steps),
            "trace": float(trace_t.item()),
            "log_det": float(log_det_t.item()),
            "kappa": float(kappa_t.item()),
            "k_star": int(k_star_t),
            "reff": float(reff_t.item()),
        }
        self.diagnostics_history.append(diagnostics)
        if len(self.diagnostics_history) > self.max_diagnostics_history:
            self.diagnostics_history.pop(0)

        if self.diagnostics_print:
            print(
                f"[SABER Diag Step {self.steps}] "
                f"Trace: {diagnostics['trace']:.2e}, LogDet: {diagnostics['log_det']:.2f}, "
                f"Kappa: {diagnostics['kappa']:.2f}, K*: {diagnostics['k_star']}, "
                f"Reff: {diagnostics['reff']:.2f}"
            )

        return diagnostics

    def _invert_diagonal_factor(self, factor, group):
        evals = factor.float().clamp(min=1e-8)

        if self.enable_bose:
            # SABER path: apply SAHA spectral shaping before BOSE head/tail split.
            # alpha warms from alpha_min (compressed spectrum, conservative early steps)
            # to alpha_max (full spectrum, aggressive later).  Diagnostics are reported
            # on the original unshifted eigenvalues so kappa/log_det stay interpretable.
            alpha = getattr(self, "_current_alpha", 1.0)
            shaped_evals = saha_operator(evals, alpha)
            weights_sorted, indices = bose_operator(
                shaped_evals,
                group["lp_tail"],
                group["mass_target"],
                group["damping"],
            )
            k_star = self._compute_k_star(shaped_evals, group["mass_target"])
            self._compute_diagnostics(evals, group["damping"], assume_sorted=False, k_star=k_star)
            inv_diag = torch.zeros_like(weights_sorted)
            inv_diag[indices] = weights_sorted
        else:
            self._compute_diagnostics(evals, group["damping"], assume_sorted=False)
            inv_diag = 1.0 / (evals + group["damping"])

        return inv_diag

    def _invert_factor(self, factor, group):
        """Invert one covariance factor with damping and SABER spectral shaping.

        This function handles both diagonal and full factors, runs the eigen
        decomposition when needed, and applies SABER or plain damped inverse.
        It returns an inverse factor tensor in the format expected by the
        layer preconditioning helpers.
        It is wired directly into ``step()``, so every preconditioned update
        depends on this function producing a numerically stable inverse.
        """
        if factor is None:
            return None

        if factor.dim() == 1:
            return self._invert_diagonal_factor(factor, group)

        try:
            factor_fp32 = factor.float() if factor.is_floating_point() else factor
            try:
                evals, evecs = torch.linalg.eigh(factor_fp32)
            except (NotImplementedError, RuntimeError) as err:
                msg = str(err).lower()
                if ("not implemented" not in msg) and ("linalg_eigh" not in msg):
                    raise
                evals_cpu, evecs_cpu = torch.linalg.eigh(factor_fp32.detach().cpu())
                evals = evals_cpu.to(factor_fp32.device)
                evecs = evecs_cpu.to(factor_fp32.device)

            evals = evals.clamp(min=1e-8)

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

        if self.enable_bose:
            # SABER path: SAHA spectral shaping + BOSE head/tail split.
            # eigh returns evals in ascending order; saha_operator applies (evals+eps)^alpha
            # to compress the spectrum during warmup, then BOSE splits the shaped spectrum
            # into signal (head) and noise (tail) components.  lp_tail >> damping ensures
            # the tail is properly suppressed rather than amplified.
            alpha = getattr(self, "_current_alpha", 1.0)
            shaped_evals = saha_operator(evals, alpha)
            weights_sorted, indices = bose_operator(
                shaped_evals,
                group["lp_tail"],
                group["mass_target"],
                group["damping"],
            )
            k_star = self._compute_k_star(shaped_evals, group["mass_target"])
            self._compute_diagnostics(evals, group["damping"], assume_sorted=True, k_star=k_star)
            reconstructed_weights = torch.zeros_like(weights_sorted)
            reconstructed_weights[indices] = weights_sorted
        else:
            self._compute_diagnostics(evals, group["damping"], assume_sorted=True)
            reconstructed_weights = 1.0 / (evals + group["damping"])

        return (evecs * reconstructed_weights.unsqueeze(0)) @ evecs.t()

    def _apply_update_once(self, param, grad, group, updated_params):
        if param is None or grad is None:
            return
        pid = id(param)
        if pid in updated_params:
            return
        self._apply_momentum_update(param, grad, group)
        updated_params.add(pid)


    def summarize_diagnostics(self):
        """Summarize the collected spectral diagnostics across the run.

        This function reduces the stored per-step diagnostic snapshots into
        one compact dictionary of mean values for reporting.
        It returns a dict with count, mean trace, mean log_det, mean kappa,
        mean k_star, and mean effective rank when history is available.
        It is wired to end-of-run reporting, so training scripts can print
        one final optimizer summary without re-implementing the aggregation.
        """
        if not self.diagnostics_history:
            return {
                "diagnostics_count": 0,
                "mean_trace": None,
                "mean_log_det": None,
                "mean_kappa": None,
                "mean_k_star": None,
                "mean_reff": None,
            }

        def _mean(key):
            vals = [float(d[key]) for d in self.diagnostics_history if d.get(key) is not None]
            return sum(vals) / len(vals) if vals else None

        return {
            "diagnostics_count": len(self.diagnostics_history),
            "mean_trace": _mean("trace"),
            "mean_log_det": _mean("log_det"),
            "mean_kappa": _mean("kappa"),
            "mean_k_star": _mean("k_star"),
            "mean_reff": _mean("reff"),
        }

    def print_diagnostics_summary(self):
        """Print a compact end-of-run summary of spectral diagnostics.

        This function formats the optimizer's aggregated diagnostic means into
        a short human-readable line for terminal output.
        It returns the same summary dict produced by ``summarize_diagnostics``.
        It is wired for training scripts to call after ``trainer.train()`` so
        spectral health can be inspected without opening saved JSON by hand.
        """
        summary = self.summarize_diagnostics()
        if summary["diagnostics_count"] == 0:
            print("[SABER Diag Summary] No diagnostics collected.")
            return summary

        def _fmt(value, spec):
            return format(value, spec) if value is not None else "n/a"

        print(
            "[SABER Diag Summary] "
            f"count={summary['diagnostics_count']} | "
            f"trace={_fmt(summary['mean_trace'], '.3e')} | "
            f"log_det={_fmt(summary['mean_log_det'], '.3f')} | "
            f"kappa={_fmt(summary['mean_kappa'], '.3g')} | "
            f"k*={_fmt(summary['mean_k_star'], '.2f')} | "
            f"r_eff={_fmt(summary['mean_reff'], '.3f')}"
        )
        return summary

    def step(self, closure=None):
        """Apply one SABER-KFAC optimizer step over all tracked modules.

        This function refreshes factors when scheduled, builds inverse factors,
        dispatches per-layer preconditioning, and applies momentum updates.
        It returns the optional closure loss, matching the Optimizer API.
        It is wired to every training iteration, so this is the main control
        flow that turns cached statistics into real parameter updates.
        """
        loss = None
        if closure is not None:
            loss = closure()

        group = self.param_groups[0]

        # Compute current SAHA alpha once per step so _invert_factor can use it.
        # The scheduler warms alpha from alpha_min to alpha_max over warmup_steps,
        # which controls the spectral compression applied before BOSE splitting.
        self._current_alpha = self.scheduler.get_alpha(self.steps)

        if self.steps % self.update_freq == 0:
            for module in self.modules:
                # Refresh the running factors first, then build the inverse
                # factors that the layer helpers consume below.
                self._update_factors(module)
                state = self.module_states[module]
                state["inv_a"] = self._invert_factor(state["a_factor"], group)
                state["inv_g"] = self._invert_factor(state["g_factor"], group)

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
                if getattr(module, "weight", None) is None or module.weight.grad is None:
                    continue

                grad = module.weight.grad
                precon_grad = precondition_embedding_grad(grad, inv_a, inv_g, g_is_diag)
                self._apply_update_once(module.weight, precon_grad, group, updated_params)
                continue


            if layer_type == "positional_embedding":
                row_offset = 0
                params = [
                    getattr(module, "class_embedding", None),
                    getattr(module, "position_embedding", None),
                ]

                for param in params:
                    expected_rows = row_count_for_param(param)
                    if param is None:
                        continue
                    if param.grad is None:
                        row_offset += expected_rows
                        continue

                    grad_row_count = row_count_for_param(param)
                    if grad_row_count == 0:
                        row_offset += expected_rows
                        continue

                    try:
                        precon_grad = precondition_positional_grad(
                            param.grad,
                            inv_a,
                            inv_g,
                            a_is_diag,
                            g_is_diag,
                            row_offset,
                        )
                    except RuntimeError:
                        precon_grad = param.grad

                    self._apply_update_once(param, precon_grad, group, updated_params)
                    row_offset += expected_rows if expected_rows > 0 else grad_row_count
                continue
            if layer_type == "mha":
                w = getattr(module, "in_proj_weight", None)
                if w is not None and w.grad is not None:
                    try:
                        precon_grad = precondition_mha_in_proj_grad(
                            w.grad,
                            inv_a,
                            inv_g,
                            a_is_diag,
                            g_is_diag,
                        )
                    except RuntimeError:
                        precon_grad = w.grad
                    self._apply_update_once(w, precon_grad, group, updated_params)
                continue

            if layer_type == "rnn":
                w_ih = getattr(module, "weight_ih_l0", None)
                if w_ih is not None and w_ih.grad is not None:
                    try:
                        precon_grad = precondition_rnn_weight_ih_grad(
                            w_ih.grad,
                            inv_a,
                            inv_g,
                            a_is_diag,
                            g_is_diag,
                        )
                    except RuntimeError:
                        precon_grad = w_ih.grad
                    self._apply_update_once(w_ih, precon_grad, group, updated_params)
                continue

            if layer_type == "layernorm":
                if getattr(module, "weight", None) is None or module.weight.grad is None:
                    continue

                has_bias = module.bias is not None and module.bias.grad is not None
                try:
                    precon_w, precon_b = precondition_layernorm_grads(
                        module.weight.grad,
                        module.bias.grad if has_bias else None,
                        inv_a,
                        inv_g,
                        a_is_diag,
                        g_is_diag,
                    )
                except RuntimeError:
                    precon_w = module.weight.grad
                    precon_b = module.bias.grad if has_bias else None

                self._apply_update_once(module.weight, precon_w, group, updated_params)
                if has_bias:
                    self._apply_update_once(module.bias, precon_b, group, updated_params)
                continue

            if getattr(module, "weight", None) is None or module.weight.grad is None:
                continue

            is_conv = isinstance(module, nn.Conv2d)
            has_bias = module.bias is not None and module.bias.grad is not None
            try:
                precon_w, precon_b = precondition_weight_bias_grad(
                    module.weight.grad,
                    module.bias.grad if has_bias else None,
                    inv_a,
                    inv_g,
                    a_is_diag,
                    g_is_diag,
                    spatial_size,
                    is_conv,
                )
            except RuntimeError:
                precon_w = module.weight.grad
                precon_b = module.bias.grad if has_bias else None
            self._apply_update_once(module.weight, precon_w, group, updated_params)
            if has_bias:
                self._apply_update_once(module.bias, precon_b, group, updated_params)

        for param in self.model.parameters():
            # Any trainable parameter not claimed by a structured layer update
            # falls back to the plain momentum path here.
            if param.grad is None:
                continue
            if id(param) in updated_params:
                continue
            self._apply_momentum_update(param, param.grad, group)
            updated_params.add(id(param))

        return loss

    def _apply_momentum_update(self, param, grad, group):
        """Apply the final SGD-with-momentum style update to one parameter.

        This function handles weight decay, momentum-buffer maintenance, and
        the actual in-place parameter update once a gradient is finalized.
        It returns nothing and mutates both optimizer state and parameter data.
        It is wired to all paths in ``step()``, including both preconditioned
        and fallback raw-gradient updates, so it is the final update sink.
        """
        if group["weight_decay"] != 0:
            grad = grad.add(param.data, alpha=group["weight_decay"])

        p_state = self.state[param]
        if "momentum_buffer" not in p_state:
            buf = p_state["momentum_buffer"] = grad.clone().detach()
        else:
            buf = p_state["momentum_buffer"]
            buf.mul_(group["momentum"]).add_(grad)

        param.data.add_(buf, alpha=-group["lr"])

