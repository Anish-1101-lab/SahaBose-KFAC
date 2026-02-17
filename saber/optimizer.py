import torch
import torch.optim as optim
import torch.nn as nn
from .kfac_utils import KFACUtils
from .operators import saha_operator, bose_operator
from .scheduler import SahaScheduler

class SaberKFAC(optim.Optimizer):
    def __init__(self, model, lr=0.001, damping=0.001, lp_tail=1.0, 
                 mass_target=0.9, alpha_min=0.3, alpha_max=1.0, warmup_steps=1000, 
                 update_freq=100, momentum=0.9, weight_decay=0, enable_bose=True):
        """
        SABER-KFAC Optimizer.
        
        Args:
            model: The model to optimize.
            lr: Learning rate.
            damping: Base Tikhonov damping (lambda_t).
            lp_tail: Tail clipping plateau (lambda_tail).
            mass_target: Mass target for Bose operator (m).
            alpha_min: Starting alpha for Saha operator.
            alpha_max: Final alpha for Saha operator.
            warmup_steps: Steps to warm up alpha.
            update_freq: Frequency of inverse updates (N_e).
            momentum: Momentum factor.
            weight_decay: L2 regularization.
            enable_bose: Whether to apply Bose curvature condensation.
        """
        defaults = dict(lr=lr, damping=damping, lp_tail=lp_tail, 
                        mass_target=mass_target, momentum=momentum, weight_decay=weight_decay)
        super(SaberKFAC, self).__init__(model.parameters(), defaults)
        
        self.model = model
        self.update_freq = update_freq
        self.enable_bose = enable_bose
        self.steps = 0
        self.scheduler = SahaScheduler(alpha_min, alpha_max, warmup_steps)
        
        self.modules = []
        self.module_states = {}
        
        self._register_hooks()

    def _register_hooks(self):
        """Registers forward/backward hooks on supported layers."""
        for name, module in self.model.named_modules():
            if KFACUtils.get_layer_type(module):
                self.modules.append(module)
                self.module_states[module] = {
                    'a_factor': None,
                    'g_factor': None,
                    'inv_a': None,
                    'inv_g': None
                }
                module.register_forward_hook(self._save_input)
                module.register_full_backward_hook(self._save_grad_output)

    def _save_input(self, module, input, output):
        """Stores the layer input for factor computation."""
        if module in self.module_states:
             self.module_states[module]['last_input'] = input

    def _save_grad_output(self, module, grad_input, grad_output):
        """Stores the output gradient for factor computation."""
        if module in self.module_states:
            self.module_states[module]['last_grad_output'] = grad_output

    def _update_factors(self, module):
        """Computes and updates Kronecker factors A and G via EMA."""
        state = self.module_states[module]
        if 'last_input' not in state or 'last_grad_output' not in state:
            return

        a, g = KFACUtils.extract_factors(module, state['last_input'], state['last_grad_output'])
        
        # Determine spatial size for conv scaling
        spatial_size = 1
        grad_out = state['last_grad_output']
        if isinstance(grad_out, tuple):
             grad_out = grad_out[0]
        if grad_out.dim() == 4:
             spatial_size = grad_out.size(2) * grad_out.size(3)
        state['spatial_size'] = spatial_size
        
        # Compute covariances
        a_cov = KFACUtils.compute_cov(a)
        g_cov = KFACUtils.compute_cov(g)
        
        # EMA update
        ema_decay = 0.95
        
        if state['a_factor'] is None:
            state['a_factor'] = a_cov
        else:
            state['a_factor'] = state['a_factor'] * ema_decay + a_cov * (1 - ema_decay)
            
        if state['g_factor'] is None:
            state['g_factor'] = g_cov
        else:
            state['g_factor'] = state['g_factor'] * ema_decay + g_cov * (1 - ema_decay)
            
        del state['last_input']
        del state['last_grad_output']

    def _compute_diagnostics(self, evals, lambda_t):
        """Computes spectral diagnostics: Trace, LogDet, Kappa, Reff."""
        trace = evals.sum().item()
        log_det = torch.log(evals + lambda_t).sum().item()
        kappa = (evals[-1] + lambda_t) / (evals[0] + lambda_t)
        p = evals / (trace + 1e-10)
        entropy = -torch.sum(p * torch.log(p + 1e-10))
        reff = torch.exp(entropy).item()
        
        if self.steps % (self.update_freq * 10) == 0:
             print(f"[SABER Diag Step {self.steps}] Trace: {trace:.2e}, LogDet: {log_det:.2f}, Kappa: {kappa:.2f}, Reff: {reff:.2f}")

    def _invert_factor(self, factor, group):
        """
        Applies the SABER spectral pipeline:
        Eigendecomposition -> Saha Annealing -> Bose Condensation -> Reconstruct inverse.
        """
        if factor is None:
            return None
            
        try:
             evals, evecs = torch.linalg.eigh(factor)
             evals = evals.clamp(min=1e-8)
             
             self._compute_diagnostics(evals, group['damping'])

             # Capture inverse eigen-gains for spectral analysis plots
             if not hasattr(self, 'captured_spectral_gains'):
                 self.captured_spectral_gains = {}
             
             if factor.shape[0] > 64 and len(self.captured_spectral_gains) < 5:
                  gains = 1.0 / (evals + group['damping'])
                  key = f"step_{self.steps}_dim_{factor.shape[0]}"
                  if key not in self.captured_spectral_gains:
                      self.captured_spectral_gains[key] = gains.detach().cpu().numpy()

        except torch.linalg.LinAlgError:
             return torch.eye(factor.shape[0], device=factor.device)

        # Saha operator (spectral annealing)
        alpha_t = self.scheduler.get_alpha(self.steps)
        evals_annealed = saha_operator(evals, alpha_t)
        
        if self.enable_bose:
            # Bose operator (curvature condensation)
            weights_sorted, indices = bose_operator(
                evals_annealed, 
                group['lp_tail'], 
                group['mass_target'], 
                group['damping']
            )
            
            # Map weights back to original eigenvalue order
            reconstructed_weights = torch.zeros_like(weights_sorted)
            reconstructed_weights[indices] = weights_sorted
        else:
            # Vanilla K-FAC: simple inverse with damping
            reconstructed_weights = 1.0 / (evals_annealed + group['damping'])
        
        # Reconstruct: C^{-1} = U diag(w) U^T
        return evecs @ torch.diag(reconstructed_weights) @ evecs.t()

    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            loss = closure()
            
        group = self.param_groups[0]
        
        # Update factors and inverses at scheduled frequency
        if self.steps % self.update_freq == 0:
            for module in self.modules:
                self._update_factors(module)
                state = self.module_states[module]
                state['inv_a'] = self._invert_factor(state['a_factor'], group)
                state['inv_g'] = self._invert_factor(state['g_factor'], group)
        
        self.steps += 1
        
        # Apply preconditioned updates
        for module in self.modules:
             if hasattr(module, 'weight') and module.weight.grad is not None:
                 state = self.module_states[module]
                 inv_a = state.get('inv_a')
                 inv_g = state.get('inv_g')
                 spatial_size = state.get('spatial_size', 1)
                 
                 grad = module.weight.grad
                 
                 if inv_a is not None and inv_g is not None:
                     is_conv = isinstance(module, nn.Conv2d)
                     orig_shape = grad.shape
                     
                     # Reshape conv weight grad to 2D: (C_out, C_in*k*k)
                     grad_reshape = grad.view(grad.shape[0], -1) if is_conv else grad
                         
                     # Concatenate bias gradient if needed
                     if module.bias is not None and module.bias.grad is not None and inv_a.shape[0] != grad_reshape.shape[1]:
                         grad_b = module.bias.grad.unsqueeze(1)
                         grad_full = torch.cat([grad_reshape, grad_b], dim=1)
                     else:
                         grad_full = grad_reshape
                         
                     # Preconditioned gradient: G^{-1} @ grad @ A^{-1}
                     if inv_g.shape[0] != grad_full.shape[0] or inv_a.shape[0] != grad_full.shape[1]:
                         pass  # Shape mismatch fallback
                         
                     precon_grad_full = (inv_g @ grad_full @ inv_a) / spatial_size
                     
                     # Split weight and bias updates
                     if module.bias is not None and module.bias.grad is not None and inv_a.shape[0] != grad_reshape.shape[1]:
                         precon_w_flat = precon_grad_full[:, :-1]
                         precon_b = precon_grad_full[:, -1]
                         
                         precon_w = precon_w_flat.view(orig_shape) if is_conv else precon_w_flat
                         
                         # Update weight with momentum
                         self._apply_momentum_update(module.weight, precon_w, group)
                         # Update bias with momentum
                         self._apply_momentum_update(module.bias, precon_b, group)
                         
                     else:
                         precon_w = precon_grad_full.view(orig_shape) if is_conv else precon_grad_full
                         
                         self._apply_momentum_update(module.weight, precon_w, group)
                         
                         # Fallback: apply standard SGD to bias if not included in K-FAC
                         if module.bias is not None and module.bias.grad is not None:
                             self._apply_momentum_update(module.bias, module.bias.grad, group)

        return loss

    def _apply_momentum_update(self, param, grad, group):
        """Applies momentum SGD update to a parameter."""
        p_state = self.state[param]
        if 'momentum_buffer' not in p_state:
            buf = p_state['momentum_buffer'] = grad.clone().detach()
        else:
            buf = p_state['momentum_buffer']
            buf.mul_(group['momentum']).add_(grad)
        param.data.add_(buf, alpha=-group['lr'])
