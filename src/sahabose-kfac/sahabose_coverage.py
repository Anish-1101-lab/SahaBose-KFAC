"""
Layer-coverage audit for the SAHABOSE-KFAC optimizer.

Provides three public helpers that report how many of a model's trainable
parameters will receive full Kronecker preconditioning vs. the momentum fallback:

audit_sahabose_coverage    : returns a detailed coverage breakdown dict.
validate_sahabose_coverage : like audit, but raises ValueError if any parameters
                          are neither preconditioned nor explicitly allowlisted.
format_sahabose_coverage   : formats a coverage dict as a human-readable one-liner.
"""

from __future__ import annotations

from typing import Iterable

import torch.nn as nn


def _preview_names(names: list[str], limit: int = 8) -> list[str]:
    return names[:limit]


def _supported_param_ids(model: nn.Module, *, include_mha: bool) -> set[int]:
    supported = set()
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv2d, nn.LayerNorm, nn.Embedding)):
            for attr in ("weight", "bias"):
                param = getattr(module, attr, None)
                if param is not None and getattr(param, "requires_grad", False):
                    supported.add(id(param))

        if include_mha and isinstance(module, nn.MultiheadAttention):
            for attr in ("in_proj_weight", "in_proj_bias"):
                param = getattr(module, attr, None)
                if param is not None and getattr(param, "requires_grad", False):
                    supported.add(id(param))

    return supported


def audit_sahabose_coverage(
    model: nn.Module,
    *,
    fallback_name_tokens: Iterable[str] = (),
    include_mha: bool = False,
) -> dict:
    fallback_tokens = tuple(sorted(set(fallback_name_tokens)))
    supported_ids = _supported_param_ids(model, include_mha=include_mha)

    total_params = 0
    supported_params = 0
    fallback_params = 0
    unsupported_params = 0

    total_tensors = 0
    supported_tensors = 0
    fallback_tensors = 0
    unsupported_tensors = 0

    fallback_names: list[str] = []
    unsupported_names: list[str] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        count = param.numel()
        total_params += count
        total_tensors += 1

        if id(param) in supported_ids:
            supported_params += count
            supported_tensors += 1
            continue

        if any(token in name for token in fallback_tokens):
            fallback_params += count
            fallback_tensors += 1
            fallback_names.append(name)
            continue

        unsupported_params += count
        unsupported_tensors += 1
        unsupported_names.append(name)

    def pct(n: int) -> float:
        if total_params == 0:
            return 0.0
        return 100.0 * n / total_params

    return {
        "total_trainable_params": total_params,
        "total_trainable_tensors": total_tensors,
        "supported_trainable_params": supported_params,
        "supported_trainable_tensors": supported_tensors,
        "fallback_trainable_params": fallback_params,
        "fallback_trainable_tensors": fallback_tensors,
        "unsupported_trainable_params": unsupported_params,
        "unsupported_trainable_tensors": unsupported_tensors,
        "supported_ratio_pct": pct(supported_params),
        "fallback_ratio_pct": pct(fallback_params),
        "unsupported_ratio_pct": pct(unsupported_params),
        "fallback_name_tokens": list(fallback_tokens),
        "fallback_param_names_preview": _preview_names(fallback_names),
        "unsupported_param_names_preview": _preview_names(unsupported_names),
    }


def validate_sahabose_coverage(
    model: nn.Module,
    *,
    fallback_name_tokens: Iterable[str] = (),
    include_mha: bool = False,
    label: str = "SAHABOSE-KFAC/KFAC comparison",
) -> dict:
    summary = audit_sahabose_coverage(
        model,
        fallback_name_tokens=fallback_name_tokens,
        include_mha=include_mha,
    )
    if summary["unsupported_trainable_tensors"] > 0:
        preview = ", ".join(summary["unsupported_param_names_preview"])
        extra = (
            summary["unsupported_trainable_tensors"]
            - len(summary["unsupported_param_names_preview"])
        )
        if extra > 0:
            preview = f"{preview}, ... (+{extra} more)"
        raise ValueError(
            f"{label} requires every trainable parameter to be either "
            "preconditioned directly or explicitly allowlisted as momentum "
            f"fallback. Unsupported parameters: {preview}"
        )
    return summary


def format_sahabose_coverage(summary: dict) -> str:
    return (
        "Coverage: "
        f"supported {summary['supported_ratio_pct']:.4f}% "
        f"({summary['supported_trainable_params']:,} params) | "
        f"fallback {summary['fallback_ratio_pct']:.4f}% "
        f"({summary['fallback_trainable_params']:,} params) | "
        f"unsupported {summary['unsupported_ratio_pct']:.4f}% "
        f"({summary['unsupported_trainable_params']:,} params)"
    )
