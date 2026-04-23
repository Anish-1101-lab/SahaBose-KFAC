import torch
import torch.nn as nn
import torch.optim as optim
from .kfac_utils import KFACUtils

class CASPR(optim.Optimizer):
    """
    Simulated CASPR-like optimizer using Kronecker-Sum preconditioning.
    
    Reference: Combining AxeS PReconditioners (CASPR).
    
    Instead of the Kronecker product (KFAC/Shampoo), it uses the Kronecker sum
    of preconditioners for each axis.
    """

    def __init__(
        self,
        model,
        lr=0.001,
        momentum=0.9,
        damping=1e-3,
        weight_decay=0,
        update_freq=50,
        factor_update_freq=1,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            damping=damping,
            weight_decay=weight_decay,
        )
        super().__init__(model.parameters(), defaults)
        self.model = model
        self.update_freq = update_freq
        self.factor_update_freq = factor_update_freq
        self.steps = 0

        self.modules = []
        self.module_states = {}
        self._register_hooks()

    def _register_hooks(self):
        for _, module in self.model.named_modules():
            layer_type = KFACUtils.get_layer_type(module)
            if layer_type is None:
                continue
            self.modules.append(module)
            self.module_states[module] = {
                "layer_type": layer_type,
                "a_factor": None,
                "g_factor": None,
                "Q_a": None,
                "Q_g": None,
                "evals_a": None,
                "evals_g": None,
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
                grad_output[0].detach() if isinstance(grad_output, tuple) else grad_output.detach()
            )

    def _update_factors(self, module):
        state = self.module_states[module]
        if "last_input" not in state or "last_grad_output" not in state:
            return
        
        a, g = KFACUtils.extract_factors(module, state["last_input"], state["last_grad_output"])
        if a is None or g is None:
            return

        a_cov = KFACUtils.compute_cov(a.float())
        g_cov = KFACUtils.compute_cov(g.float())

        if state["a_factor"] is None:
            state["a_factor"] = a_cov
            state["g_factor"] = g_cov
        else:
            state["a_factor"].mul_(0.95).add_(a_cov, alpha=0.05)
            state["g_factor"].mul_(0.95).add_(g_cov, alpha=0.05)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        group = self.param_groups[0]

        if self.steps % self.factor_update_freq == 0:
            for module in self.modules:
                self._update_factors(module)

        if self.steps % self.update_freq == 0:
            for module in self.modules:
                state = self.module_states[module]
                if state["a_factor"] is None: continue
                
                # Eigendecomposition for Kronecker Sum
                evals_a, Q_a = torch.linalg.eigh(state["a_factor"])
                evals_g, Q_g = torch.linalg.eigh(state["g_factor"])
                
                state["Q_a"] = Q_a
                state["Q_g"] = Q_g
                state["evals_a"] = evals_a
                state["evals_g"] = evals_g

        self.steps += 1

        for module in self.modules:
            state = self.module_states[module]
            if state["Q_a"] is None: continue
            
            p = module.weight
            if p.grad is None: continue
            
            grad = p.grad.data.float()
            is_conv = isinstance(module, nn.Conv2d)
            if is_conv:
                grad_reshape = grad.view(grad.shape[0], -1)
            else:
                grad_reshape = grad

            # Rotate to eigenbasis
            # grad_proj = Q_g^T * grad * Q_a
            grad_proj = state["Q_g"].t() @ grad_reshape @ state["Q_a"]
            
            # Precondition with Kronecker Sum: 
            # (Lambda_G (+) Lambda_A + damping)^-1
            # Lambda_G is (out_dim,), Lambda_A is (in_dim,)
            # Sum using broadcasting: (out_dim, 1) + (1, in_dim)
            evals_g = state["evals_g"].unsqueeze(1)
            evals_a = state["evals_a"].unsqueeze(0)
            
            precon_proj = grad_proj / (evals_g + evals_a + group["damping"])
            
            # Rotate back
            grad_precon = state["Q_g"] @ precon_proj @ state["Q_a"].t()
            
            if is_conv:
                grad_precon = grad_precon.view(p.grad.shape)

            # Apply momentum
            p_state = self.state[p]
            if "momentum_buffer" not in p_state:
                p_state["momentum_buffer"] = torch.zeros_like(p.data)
            
            buf = p_state["momentum_buffer"]
            buf.mul_(group["momentum"]).add_(grad_precon)
            
            p.data.add_(buf, alpha=-group["lr"])
            
            if group["weight_decay"] > 0:
                p.data.add_(p.data, alpha=-group["lr"] * group["weight_decay"])

        return loss
