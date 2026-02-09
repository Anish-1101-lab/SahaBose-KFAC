import torch

def saha_operator(eigenvalues: torch.Tensor, alpha_t: float, epsilon: float = 1e-6) -> torch.Tensor:
    """
    Applies the Saha operator (Spectral Annealing) to eigenvalues.
    
    Args:
        eigenvalues: Tensor of eigenvalues.
        alpha_t: Temperature parameter in (0, 1].
        epsilon: Small constant for numerical stability.
        
    Returns:
        Annealed eigenvalues: (sigma + epsilon)^alpha_t
    """
    return (eigenvalues + epsilon).pow(alpha_t)

def bose_operator(eigenvalues: torch.Tensor, 
                 lambda_tail: float, 
                 mass_target: float = 0.9, 
                 lambda_t: float = 0.0) -> torch.Tensor:
    """
    Applies the Bose operator (Curvature Condensation) to eigenvalues.
    
    Ref: "Curvature Condensation: SABER uses... Mass Targeting... Tail Capping"
    
    Args:
        eigenvalues: Tensor of eigenvalues (assumed annealed).
        lambda_tail: Inverse weight for tail modes (the hard cap).
        mass_target: Fraction of total mass to preserve in the head.
        lambda_t: Base damping for head modes.
        
    Returns:
        weights_sorted: Weights for the inverse reconstruction, corresponding to
                        the DESCENDING order of input eigenvalues.
        indices: Indices to map back to the original order.
    """
    # 1. Sort eigenvalues descending to identify "Head" vs "Tail"
    sorted_vals, indices = torch.sort(eigenvalues, descending=True)
    
    # 2. Determine Condensation Rank k* (Mass Targeting)
    total_mass = sorted_vals.sum()
    p_i = sorted_vals / (total_mass + 1e-10) 
    cumulative_mass = torch.cumsum(p_i, dim=0)
    
    mask = cumulative_mass >= mass_target
    if mask.any():
        # k* is the number of modes kept. Index is 0-based.
        # If mask[i] is True, we have reached target at index i.
        # We include index i, so count is i+1.
        k_star = (mask.nonzero(as_tuple=True)[0][0]).item() + 1
    else:
        k_star = len(eigenvalues)

    # 3. Apply Weights (Head vs Tail)
    # Head: damp with lambda_t. Weight = 1 / (sigma + lambda_t)
    head_vals = sorted_vals[:k_star]
    head_weights = 1.0 / (head_vals + lambda_t)
    
    # Tail: Hard cap. Weight = 1 / lambda_tail. 
    # Paper: "imposes a hard cap on the tail... preventing them from dominating"
    # The tail eigenvalues are effectively replaced by 'lambda_tail' in the denominator?
    # Or implies the update is scaled?
    # Spec says: "Tail Capping... imposes a hard cap on the tail". 
    # Usually this means the inverse eigenvalue is clamped to 1/lambda_tail.
    
    tail_len = len(sorted_vals) - k_star
    tail_weights = torch.full((tail_len,), 1.0 / lambda_tail, device=eigenvalues.device)
    
    # Combine
    weights_sorted = torch.cat([head_weights, tail_weights])
    
    return weights_sorted, indices
