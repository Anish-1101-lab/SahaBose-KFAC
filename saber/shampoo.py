import torch
from torch.optim.optimizer import Optimizer

def _matrix_power(matrix: torch.Tensor, power: float, spy_dict: dict = None, step: int = 0) -> torch.Tensor:
    """Computes matrix^power via eigendecomposition. Uses CPU for numerical stability."""
    device = matrix.device
    matrix = matrix.cpu()
    matrix.add_(torch.eye(matrix.size(0)) * 1e-6)  # numerical stability
    try:
        evals, evecs = torch.linalg.eigh(matrix)
        evals = evals.clamp(min=1e-8)
        
        # Capture inverse eigen-gains for spectral analysis
        if spy_dict is not None and matrix.shape[0] > 64 and len(spy_dict) < 5:
             gains = evals.pow(power)
             key = f"step_{step}_dim_{matrix.shape[0]}"
             if key not in spy_dict:
                  spy_dict[key] = gains.detach().cpu().numpy()

        return (evecs @ evals.pow_(power).diag() @ evecs.t()).to(device)
    except RuntimeError:
        return torch.eye(matrix.size(0), device=device)

class Shampoo(Optimizer):
    """
    Shampoo Preconditioned Stochastic Tensor Optimization.
    
    Reference: https://arxiv.org/abs/1802.09568
    
    Args:
        params: Iterable of parameters to optimize.
        lr: Learning rate (default: 1e-1).
        momentum: Momentum factor (default: 0).
        weight_decay: L2 penalty (default: 0).
        epsilon: Numerical stability term for preconditioner init (default: 1e-4).
        update_freq: Frequency of inverse preconditioner updates (default: 1).
    """

    def __init__(
        self,
        params,
        lr: float = 1e-1,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        epsilon: float = 1e-4,
        update_freq: int = 1,
        max_full_factor_dim: int = 1024,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if epsilon < 0.0:
            raise ValueError(f"Invalid epsilon value: {epsilon}")
        if update_freq < 1:
            raise ValueError(f"Invalid update_freq value: {update_freq}")

        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            epsilon=epsilon,
            update_freq=update_freq,
            max_full_factor_dim=max_full_factor_dim,
        )
        super(Shampoo, self).__init__(params, defaults)

    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                order = grad.ndimension()
                original_size = grad.size()
                state = self.state[p]
                momentum = group["momentum"]
                weight_decay = group["weight_decay"]

                if len(state) == 0:
                    state["step"] = 0
                    if momentum > 0:
                        state["momentum_buffer"] = grad.clone()
                    for dim_id, dim in enumerate(grad.size()):
                        state[f"precond_{dim_id}"] = group["epsilon"] * torch.eye(dim, out=grad.new(dim, dim))
                        state[f"inv_precond_{dim_id}"] = grad.new(dim, dim).zero_()

                if momentum > 0:
                    grad.mul_(1 - momentum).add_(state["momentum_buffer"], alpha=momentum)

                if weight_decay > 0:
                    grad.add_(p.data, alpha=group["weight_decay"])

                # Init spectral gains capture
                if not hasattr(self, 'captured_spectral_gains'):
                    self.captured_spectral_gains = {}

                # Precondition each tensor dimension
                for dim_id, dim in enumerate(grad.size()):
                    precond = state[f"precond_{dim_id}"]
                    inv_precond = state[f"inv_precond_{dim_id}"]

                    grad = grad.transpose_(0, dim_id).contiguous()
                    transposed_size = grad.size()
                    grad = grad.view(dim, -1)

                    grad_t = grad.t()
                    precond.add_(grad @ grad_t)

                    if state["step"] % group["update_freq"] == 0:
                        if dim >= group["max_full_factor_dim"]:
                            # Diagonal approximation for large dimensions
                            inv_precond.copy_(precond.diag().pow(-1 / order).diag())
                        else:
                            if state["step"] == 0 or (dim_id == 0 and state["step"] % (group["update_freq"] * 10) == 0):
                                 print(f"[SHAMPOO] Step {state['step']}: Updating Preconditioner for dim {dim_id} (size {dim})...")
                            
                            inv_precond.copy_(_matrix_power(
                                precond, -1 / order, 
                                spy_dict=self.captured_spectral_gains, 
                                step=state["step"]
                            ))

                    if dim_id == order - 1:
                        grad = grad_t @ inv_precond
                        grad = grad.view(original_size)
                    else:
                        grad = inv_precond @ grad
                        grad = grad.view(transposed_size)

                state["step"] += 1
                state["momentum_buffer"] = grad
                p.data.add_(grad, alpha=-group["lr"])

        return loss
