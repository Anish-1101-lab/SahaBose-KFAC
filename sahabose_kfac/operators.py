"""
Spectral operators for the SAHABOSE-KFAC optimizer.

saha_operator  : raises eigenvalues to a warmup-annealed power, compressing the
                 curvature spectrum during early training steps.
bose_operator  : splits the shaped spectrum into a signal head (individually
                 inverted) and a noise tail (collapsed to a single damped weight).
get_lambdas    : standalone cosine warmup schedule helper used by diagnostics.
"""

import math

import torch


def get_lambdas(step: int, alpha_min: float = 0.3, alpha_max: float = 1.0, warmup_steps: int = 1000):
    if step >= warmup_steps or warmup_steps == 0:
        return alpha_max

    phase = float(step) / float(warmup_steps) * math.pi
    progress = 0.5 * (1 - math.cos(phase))
    return alpha_min + (alpha_max - alpha_min) * progress


def saha_operator(eigen_values: torch.Tensor, lambda_reg: float, epsilon: float = 1e-6):
    # lambda_reg is the annealed alpha from SahaScheduler; values < 1 compress the
    # spectrum during warmup so early-step curvature estimates are not over-trusted.
    return (eigen_values + epsilon).pow(lambda_reg)


def bose_operator(
    eigen_values: torch.Tensor,
    lambda_tail: float,
    mass_target: float,
    lambda_t: float,
    epsilon: float = 1e-10,
) -> torch.Tensor:
    sorted_eigenvals, indices = torch.sort(eigen_values, descending=True)

    total_mass = sorted_eigenvals.sum()
    # Normalize so k_star is a fraction-of-energy threshold, not an absolute scale.
    pi = sorted_eigenvals / (total_mass + epsilon)
    cumulative_mass = torch.cumsum(pi, dim=0)

    # k_star: smallest head that captures mass_target fraction of total spectral energy.
    target_mask = cumulative_mass >= mass_target
    if target_mask.any():
        k_star = (target_mask.nonzero(as_tuple=True)[0][0]).item() + 1
    else:
        k_star = len(eigen_values)

    head_eigenvalues = sorted_eigenvals[:k_star]
    head_weights = 1.0 / (head_eigenvalues + lambda_t)

    tail_len = len(sorted_eigenvals) - k_star
    # lp_tail >> damping so tail components are suppressed rather than amplified by inversion.
    tail_weights = torch.full((tail_len,), 1.0 / lambda_tail, device=eigen_values.device)

    weights_sorted = torch.cat([head_weights, tail_weights])
    return weights_sorted, indices


__all__ = [
    "saha_operator",
    "bose_operator",
    "get_lambdas",
]
