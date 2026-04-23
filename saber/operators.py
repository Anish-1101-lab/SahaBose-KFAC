import torch

def saha_operator(
    eigenvalues: torch.Tensor, 
    alpha_t: float, 
    epsilon: float = 1e-8
) -> torch.Tensor:
    """
    Applies the Saha operator (Spectral Annealing) to eigenvalues.
    
    Args:
        eigenvalues: Tensor of eigenvalues.
        alpha_t: Temperature parameter in (0, 1].
        epsilon: Small constant for numerical stability.
        
    Returns:
        Annealed eigenvalues: (sigma + epsilon)^alpha_t
    """
    annealed = (eigenvalues + epsilon).pow(alpha_t)
    # Trace normalization (spec Step 3): preserve the total spectral mass
    # so preconditioned gradient magnitude stays consistent across alpha_t values.
    gamma = eigenvalues.sum() / (annealed.sum() + 1e-10)
    return gamma * annealed

def bose_operator(eigenvalues: torch.Tensor, 
                 lambda_tail: float, 
                 mass_target: float = 0.9, 
                 lambda_t: float = 0.0) -> torch.Tensor:
    """
    Applies the Bose operator (Curvature Condensation) to eigenvalues.
    
    Splits eigenvalues into head (top-k by mass) and tail, applying
    damped inversion to head modes and a hard cap to tail modes.
    
    Args:
        eigenvalues: Tensor of eigenvalues (assumed annealed).
        lambda_tail: Inverse weight for tail modes (hard cap).
        mass_target: Fraction of total mass to preserve in the head.
        lambda_t: Base damping for head modes.
        
    Returns:
        weights_sorted: Inverse weights in descending eigenvalue order.
        indices: Indices to map back to the original order.
    """
    # Sort eigenvalues descending to identify head vs tail
    sorted_vals, indices = torch.sort(eigenvalues, descending=True)
    
    # Determine condensation rank k* via mass targeting
    total_mass = sorted_vals.sum()
    p_i = sorted_vals / (total_mass + 1e-10) 
    cumulative_mass = torch.cumsum(p_i, dim=0)
    
    mask = cumulative_mass >= mass_target
    if mask.any():
        k_star = (mask.nonzero(as_tuple=True)[0][0]).item() + 1
    else:
        k_star = len(eigenvalues)

    # Head: damped inverse weights
    head_vals = sorted_vals[:k_star]
    head_weights = 1.0 / (head_vals + lambda_t)
    
    # Tail: hard-capped inverse weights
    tail_len = len(sorted_vals) - k_star
    tail_weights = torch.full((tail_len,), 1.0 / lambda_tail, device=eigenvalues.device)
    
    weights_sorted = torch.cat([head_weights, tail_weights])
    
    return weights_sorted, indices
