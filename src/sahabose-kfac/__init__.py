"""
SahaBose-KFAC optimizer package.

This package lives in a hyphenated on-disk directory, so callers should import
it through the top-level ``sahabose_kfac`` shim module.
"""

from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    _SRC_DIR = Path(__file__).resolve().parent.parent
    if str(_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(_SRC_DIR))

    import sahabose_kfac as _public_api

    for _name in getattr(_public_api, "__all__", ()):
        globals()[_name] = getattr(_public_api, _name)

    __all__ = list(getattr(_public_api, "__all__", ()))
else:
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
    from .loader import load_sahabose_kfac
    from .operators import bose_operator, get_lambdas, saha_operator
    from .sahabose_coverage import (
        audit_sahabose_coverage,
        format_sahabose_coverage,
        validate_sahabose_coverage,
    )
    from .utils import KFACUtils, SahaScheduler

    SahaboseKFAC = load_sahabose_kfac()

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
