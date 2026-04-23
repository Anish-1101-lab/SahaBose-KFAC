import torch
import torch.nn as nn
import torch.optim as optim

from .kfac_utils import KFACUtils
from .operators import bose_operator, saha_operator
from .scheduler import SahaScheduler


class SaberKFAC(optim.Optimizer):
    def __init__(
        self,
        model,
        lr=0.001,
        damping=1e-4,
        lp_tail=0.01,
        mass_target=0.9,
        alpha_min=0.3,
        alpha_max=1.0,
        warmup_steps=1000,
        update_freq=10,
        factor_update_freq=1,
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
        """
        SABER-KFAC optimizer with scalable approximations for large layers.

        Args:
            model: The model to optimize.
            lr: Learning rate.
            damping: Base Tikhonov damping.
            lp_tail: Tail clipping plateau.
            mass_target: Mass target for Bose operator.
            alpha_min: Starting alpha for Saha annealing.
            alpha_max: Final alpha for Saha annealing.
            warmup_steps: Steps to warm up alpha.
            update_freq: Frequency of inverse updates.
            momentum: Momentum factor.
            weight_decay: L2 regularization.
            enable_bose: Whether to apply Bose curvature condensation.
            max_full_factor_dim: Dimension threshold beyond which diagonal factor approximation is used.
            enable_diagnostics: Enables spectral diagnostics collection in inversion path.
            diagnostics_interval: Step interval for diagnostics; defaults to update_freq * 10.
            diagnostics_print: Prints diagnostics when collected.
            max_diagnostics_history: Max number of diagnostics snapshots kept in memory.
            capture_spectral_gains: Captures sampled spectral gains for offline analysis.
            max_captured_spectral_gains: Maximum number of sampled spectral gain tensors to store.
            trainable_only: Register KFAC hooks only on modules with trainable parameters.
        """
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
        self.factor_update_freq = factor_update_freq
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
        self._prev_logdet = {}  # tracks previous logdet per (layer_idx, factor_type) for delta computation

        self.capture_spectral_gains = capture_spectral_gains
        self.max_captured_spectral_gains = max_captured_spectral_gains
        self.captured_spectral_gains = {}
        self.trainable_only = trainable_only

        self.modules = []
        self.module_states = {}
        self._register_hooks()


    # Does this optimizer's register hooks function even work?
    # It seems to be returning None for one of his models
    # Ans: Yes, the function works

    # But for some reason it doesn't have BatchNorm yet. So might be a worthy addition. 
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

        weight = getattr(module, "weight", None)
        bias = getattr(module, "bias", None)
        return (
            (weight is not None and weight.requires_grad)
            or (bias is not None and bias.requires_grad)
        )

    def _register_hooks(self):
        """Registers forward/backward hooks on supported layers."""
        for _, module in self.model.named_modules():
            layer_type = KFACUtils.get_layer_type(module)
            if layer_type is None:
                continue
            if self.trainable_only and not self._module_has_trainable_params(module, layer_type):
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
            # Detach to avoid holding the computation graph
            self.module_states[module]["last_input"] = (
                input[0].detach() if isinstance(input, tuple) else input.detach()
            )

    def _save_grad_output(self, module, grad_input, grad_output):
        if module in self.module_states:
            # Detach to avoid holding the computation graph
            self.module_states[module]["last_grad_output"] = (
                grad_output[0].detach() if isinstance(grad_output, tuple) else grad_output.detach()
            )

    def _ema_update(self, old_factor, new_factor, decay=0.95):
        if new_factor is None:
            return old_factor
        if old_factor is None:
            return new_factor
        return old_factor * decay + new_factor * (1 - decay)

    def _update_factors(self, module):
        """Computes and updates Kronecker factors A and G via EMA."""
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

        # Keep factor statistics in fp32 so eigendecomposition is supported/stable
        # under AMP (fp16/bf16) training.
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

        # Keep EMA-running factors in fp32 for numerical stability and eigh compatibility.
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

    def _compute_diagnostics(self, evals, lambda_t, assume_sorted=False, layer_idx=None, factor_type=None):

        trace_t = evals.sum()
        shifted = evals + lambda_t
        log_det_t = torch.log(shifted).sum()

        if assume_sorted:
            # eigh returns ascending, so evals[0] is smallest
            kappa_t = shifted[-1] / shifted[0]
        else:
            kappa_t = shifted.max() / shifted.min()

        p = evals / (trace_t + 1e-10)
        entropy_t = -torch.sum(p * torch.log(p + 1e-10))
        reff_t = torch.exp(entropy_t)

        # k_star: smallest k capturing mass_target fraction of spectral mass
        if assume_sorted:
            # ascending order from eigh, reverse for descending
            p_desc = p.flip(0)
        else:
            p_desc, _ = torch.sort(p, descending=True)
        cumulative = torch.cumsum(p_desc, dim=0)
        k_star = int((cumulative < 0.90).sum().item()) + 1

        # step-to-step logdet difference (spike detection)
        prev_logdet = self._prev_logdet.get((layer_idx, factor_type), None)
        logdet_delta = float(log_det_t.item()) - prev_logdet if prev_logdet is not None else 0.0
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

        if not self._should_collect_diagnostics():
            return diagnostics

        # Log to wandb if available
        try:
            import wandb
            if wandb.run is not None:
                prefix = f"saber"
                if layer_idx is not None:
                    prefix += f"/layer_{layer_idx}"
                if factor_type is not None:
                    prefix += f"/{factor_type}"
                wandb.log({
                    f"{prefix}/kappa": diagnostics["kappa"],
                    f"{prefix}/log_det": diagnostics["log_det"],
                    f"{prefix}/log_det_delta": diagnostics["log_det_delta"],
                    f"{prefix}/reff": diagnostics["reff"],
                    f"{prefix}/k_star": diagnostics["k_star"],
                    f"{prefix}/trace": diagnostics["trace"],
                    "step": self.steps,
                })
        except ImportError:
            pass

        if self.diagnostics_print:
            print(
                f"[SABER Diag Step {self.steps} L{layer_idx} {factor_type}] "
                f"κ: {diagnostics['kappa']:.2f}, logdet: {diagnostics['log_det']:.2f}, "
                f"Δlogdet: {logdet_delta:.2f}, reff: {diagnostics['reff']:.2f}, "
                f"k*: {k_star}/{int(evals.shape[0])}"
            )

        return diagnostics

    def _invert_diagonal_factor(self, factor, group, layer_idx=None, factor_type=None):
        """Applies SABER spectral pipeline to diagonal covariance entries."""
        evals = factor.float().clamp(min=0)

        # Diagnostics BEFORE Saha (raw curvature)
        self._compute_diagnostics(
            evals, group["damping"], 
            assume_sorted=False,
            layer_idx=layer_idx,
            factor_type=f"{factor_type}_raw"
        )

        alpha_t = self.scheduler.get_alpha(self.steps)
        evals_annealed = saha_operator(evals, alpha_t)

        # Diagnostics AFTER Saha (annealed curvature)
        self._compute_diagnostics(
            evals_annealed, group["damping"],
            assume_sorted=False,
            layer_idx=layer_idx,
            factor_type=f"{factor_type}_annealed"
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
        """Inverts either full covariance factors or diagonal approximations."""
        if factor is None:
            return None

        if factor.dim() == 1:
            return self._invert_diagonal_factor(factor, group, layer_idx, factor_type)

        try:
            factor_fp32 = factor.float() if factor.is_floating_point() else factor
            # Symmetrize for numerical safety (spec requirement)
            factor_sym = 0.5 * (factor_fp32 + factor_fp32.t())
            try:
                evals, evecs = torch.linalg.eigh(factor_sym)
            except (NotImplementedError, RuntimeError) as err:
                # Some environments can miss CUDA eigh kernels for specific dtypes.
                # Fallback to CPU fp32 eigendecomposition and copy results back.
                msg = str(err).lower()
                if ("not implemented" not in msg) and ("linalg_eigh" not in msg):
                    raise
                evals_cpu, evecs_cpu = torch.linalg.eigh(factor_sym.detach().cpu())
                evals = evals_cpu.to(factor_fp32.device)
                evecs = evecs_cpu.to(factor_fp32.device)

            evals = evals.clamp(min=0)
            # Diagnostics BEFORE Saha (raw curvature)
            self._compute_diagnostics(
                evals, group["damping"], 
                assume_sorted=True, 
                layer_idx=layer_idx, 
                factor_type=f"{factor_type}_raw"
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

        # Diagnostics AFTER Saha (annealed curvature)
        self._compute_diagnostics(
            evals_annealed, group["damping"],
            assume_sorted=True,
            layer_idx=layer_idx,
            factor_type=f"{factor_type}_annealed"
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
            # Weight capping guarantee: no weight exceeds 1/lambda_tail
            max_weight = 1.0 / group["lp_tail"]
            reconstructed_weights = reconstructed_weights.clamp(max=max_weight)
        else:
            reconstructed_weights = 1.0 / (evals_annealed + group["damping"])

        return evecs @ torch.diag(reconstructed_weights) @ evecs.t()

    def _left_precondition(self, grad, inv_factor, is_diag):
        if inv_factor is None:
            return grad

        grad_dtype = grad.dtype
        grad_work = grad if grad.dtype == inv_factor.dtype else grad.to(inv_factor.dtype)
        if is_diag:
            out = inv_factor.unsqueeze(1) * grad_work
        else:
            out = inv_factor @ grad_work
        return out if out.dtype == grad_dtype else out.to(grad_dtype)

    def _right_precondition(self, grad, inv_factor, is_diag):
        if inv_factor is None:
            return grad

        grad_dtype = grad.dtype
        grad_work = grad if grad.dtype == inv_factor.dtype else grad.to(inv_factor.dtype)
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
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            loss = closure()

        group = self.param_groups[0]

        # Factor update (N_f frequency — spec says every step)
        if self.steps % self.factor_update_freq == 0:
            for module in self.modules:
                self._update_factors(module)

        # Inverse refresh (N_i frequency — spec says every update_freq steps)
        if self.steps % self.update_freq == 0:
            for i, module in enumerate(self.modules):
                state = self.module_states[module]
                state["inv_a"] = self._invert_factor(
                    state["a_factor"], group, 
                    layer_idx=i, factor_type="A"
                )
                state["inv_g"] = self._invert_factor(
                    state["g_factor"], group, 
                    layer_idx=i, factor_type="G"
                )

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
                if grad.is_sparse:
                    grad = grad.to_dense()

                precon_grad = grad
                if inv_a is not None:
                    precon_grad = self._left_precondition(precon_grad, inv_a, True)
                if inv_g is not None:
                    precon_grad = self._right_precondition(precon_grad, inv_g, g_is_diag)

                self._apply_update_once(module.weight, precon_grad, group, updated_params)
                continue

            if layer_type == "mha":
                # in_proj_weight shape: (3*embed_dim, embed_dim) - fused Q, K, V.
                # A and G factors are both (embed_dim, embed_dim), so apply KFAC to
                # each Q/K/V block independently (block-diagonal approximation).
                # out_proj is an nn.Linear sub-module handled by the linear case.
                w = getattr(module, "in_proj_weight", None)
                if w is not None and w.grad is not None:
                    embed_dim = w.shape[0] // 3
                    blocks = w.grad.chunk(3, dim=0)  # Q, K, V each (embed_dim, embed_dim)
                    precon_blocks = []
                    for block in blocks:
                        precon = block
                        try:
                            if inv_g is not None:
                                precon = self._left_precondition(precon, inv_g, g_is_diag)
                            if inv_a is not None:
                                precon = self._right_precondition(precon, inv_a, a_is_diag)
                        except RuntimeError:
                            precon = block
                        precon_blocks.append(precon)
                    self._apply_update_once(w, torch.cat(precon_blocks, dim=0), group, updated_params)
                continue

            if layer_type == "rnn":
                # Apply KFAC to weight_ih_l0 only - A factor is (embed_size, embed_size)
                # and G factor is (hidden_size, hidden_size), which match weight_ih_l0's dims.
                # All other RNN params (weight_hh, higher-layer weight_ih, biases) fall to
                # the SGD safety fallback at the bottom of step().
                w_ih = getattr(module, "weight_ih_l0", None)
                if w_ih is not None and w_ih.grad is not None:
                    precon_grad = w_ih.grad
                    try:
                        if inv_g is not None:
                            precon_grad = self._left_precondition(precon_grad, inv_g, g_is_diag)
                        if inv_a is not None:
                            precon_grad = self._right_precondition(precon_grad, inv_a, a_is_diag)
                    except RuntimeError:
                        precon_grad = w_ih.grad
                    self._apply_update_once(w_ih, precon_grad, group, updated_params)
                continue

            if layer_type == "layernorm":
                if getattr(module, "weight", None) is None or module.weight.grad is None:
                    continue

                has_bias = module.bias is not None and module.bias.grad is not None
                grad_w = module.weight.grad.unsqueeze(1)
                grad_full = torch.cat([grad_w, module.bias.grad.unsqueeze(1)], dim=1) if has_bias else grad_w

                precon_grad = grad_full
                try:
                    if inv_g is not None:
                        inv_g_eff = inv_g
                        if g_is_diag:
                            if inv_g.dim() == 1 and inv_g.shape[0] != precon_grad.shape[0]:
                                inv_g_eff = inv_g[: precon_grad.shape[0]]
                        else:
                            if inv_g.dim() == 2 and inv_g.shape[0] != precon_grad.shape[0]:
                                inv_g_eff = inv_g[: precon_grad.shape[0], : precon_grad.shape[0]]
                        precon_grad = self._left_precondition(precon_grad, inv_g_eff, g_is_diag)

                    if inv_a is not None:
                        inv_a_eff = inv_a
                        if a_is_diag:
                            if inv_a.dim() == 1 and inv_a.shape[0] != precon_grad.shape[1]:
                                inv_a_eff = inv_a[: precon_grad.shape[1]]
                        else:
                            if inv_a.dim() == 2 and inv_a.shape[0] != precon_grad.shape[1]:
                                inv_a_eff = inv_a[: precon_grad.shape[1], : precon_grad.shape[1]]
                        precon_grad = self._right_precondition(precon_grad, inv_a_eff, a_is_diag)
                except RuntimeError:
                    precon_grad = grad_full

                self._apply_update_once(module.weight, precon_grad[:, 0], group, updated_params)
                if has_bias:
                    self._apply_update_once(module.bias, precon_grad[:, 1], group, updated_params)
                continue

            if getattr(module, "weight", None) is None or module.weight.grad is None:
                continue

            is_conv = isinstance(module, nn.Conv2d)
            orig_shape = module.weight.grad.shape
            grad_reshape = module.weight.grad.view(module.weight.grad.shape[0], -1) if is_conv else module.weight.grad

            has_bias = module.bias is not None and module.bias.grad is not None
            grad_full = (
                torch.cat([grad_reshape, module.bias.grad.unsqueeze(1)], dim=1)
                if has_bias
                else grad_reshape
            )

            precon_grad_full = grad_full
            try:
                if inv_g is not None:
                    precon_grad_full = self._left_precondition(precon_grad_full, inv_g, g_is_diag)
                if inv_a is not None:
                    precon_grad_full = self._right_precondition(precon_grad_full, inv_a, a_is_diag)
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

        # Safety fallback: any parameter not handled through a supported module
        # still receives a momentum-SGD style update under this optimizer.
        for param in self.model.parameters():
            if param.grad is None:
                continue
            if id(param) in updated_params:
                continue
            self._apply_momentum_update(param, param.grad, group)
            updated_params.add(id(param))

        return loss

    def _apply_momentum_update(self, param, grad, group):
        """Applies momentum update with optional decoupled weight decay term."""
        if group["weight_decay"] != 0:
            grad = grad.add(param.data, alpha=group["weight_decay"])

        p_state = self.state[param]
        if "momentum_buffer" not in p_state:
            buf = p_state["momentum_buffer"] = grad.clone().detach()
        else:
            buf = p_state["momentum_buffer"]
            buf.mul_(group["momentum"]).add_(grad)

        param.data.add_(buf, alpha=-group["lr"])

    def get_final_metrics(self):
        if not self.diagnostics_history:
            return {"max_logdet": 0.0, "mean_kappa": 0.0, "mean_kstar": 0.0, "mean_reff": 0.0}
        
        h = self.diagnostics_history
        return {
            "max_logdet": max(d['log_det'] for d in h),
            "mean_kappa": sum(d['kappa'] for d in h) / len(h),
            "mean_kstar": sum(d['k_star'] for d in h) / len(h),
            "mean_reff": sum(d['reff'] for d in h) / len(h),
        }



