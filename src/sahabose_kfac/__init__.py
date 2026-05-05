"""Public API for the SahaBose-KFAC optimizer package."""

from __future__ import annotations

from .layers import (
    left_multiply,
    match_left_factor,
    match_right_factor,
    precondition_embedding_grad,
    precondition_layernorm_grads,
    precondition_mha_in_proj_grad,
    precondition_positional_grad,
    precondition_rnn_weight_ih_grad,
    precondition_weight_bias_grad,
    right_multiply,
    row_count_for_param,
    slice_factor_rows,
)
from .operators import bose_operator, get_lambdas, saha_operator
from .optimizer import SahaboseKFAC
from .sahabose_coverage import (
    audit_sahabose_coverage,
    format_sahabose_coverage,
    validate_sahabose_coverage,
)
from .utils import KFACUtils, SahaScheduler


def load_sahabose_kfac():
    """Return the optimizer class for compatibility with loader-style callers."""
    return SahaboseKFAC


__all__ = [
    "SahaboseKFAC",
    "KFACUtils",
    "SahaScheduler",
    "audit_sahabose_coverage",
    "bose_operator",
    "format_sahabose_coverage",
    "get_lambdas",
    "left_multiply",
    "load_sahabose_kfac",
    "match_left_factor",
    "match_right_factor",
    "precondition_embedding_grad",
    "precondition_layernorm_grads",
    "precondition_mha_in_proj_grad",
    "precondition_positional_grad",
    "precondition_rnn_weight_ih_grad",
    "precondition_weight_bias_grad",
    "right_multiply",
    "row_count_for_param",
    "saha_operator",
    "slice_factor_rows",
    "validate_sahabose_coverage",
]
