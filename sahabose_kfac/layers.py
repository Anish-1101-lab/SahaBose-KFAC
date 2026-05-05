"""
Per-layer gradient preconditioning helpers for the SAHABOSE-KFAC optimizer.

Each public function takes a raw parameter gradient and one or both inverse
Kronecker factors (full matrix or diagonal) and returns the preconditioned
gradient in the same shape.  The helpers cover all layer types supported by
SahaboseKFAC: dense linear/conv, embedding, positional embedding, LayerNorm,
multi-head attention (packed in_proj), and RNN input-hidden weights.
"""

import torch


def left_multiply(grad: torch.Tensor, inv_factor: torch.Tensor, is_diag: bool) -> torch.Tensor:
    """Apply the output-side inverse factor to a gradient matrix."""
    grad_dtype = grad.dtype
    grad_work = grad if grad.dtype == inv_factor.dtype else grad.to(inv_factor.dtype)
    if is_diag:
        out = inv_factor.unsqueeze(1) * grad_work
    else:
        out = inv_factor @ grad_work
    return out if out.dtype == grad_dtype else out.to(grad_dtype)


def right_multiply(grad: torch.Tensor, inv_factor: torch.Tensor, is_diag: bool) -> torch.Tensor:
    """Apply the input-side inverse factor to a gradient matrix."""
    grad_dtype = grad.dtype
    grad_work = grad if grad.dtype == inv_factor.dtype else grad.to(inv_factor.dtype)
    if is_diag:
        out = grad_work * inv_factor.unsqueeze(0)
    else:
        out = grad_work @ inv_factor
    return out if out.dtype == grad_dtype else out.to(grad_dtype)


def match_left_factor(inv_factor: torch.Tensor, target_rows: int, is_diag: bool) -> torch.Tensor:
    """Trim a left factor when the parameter view uses fewer rows."""
    if is_diag and inv_factor.dim() == 1 and inv_factor.shape[0] != target_rows:
        return inv_factor[:target_rows]
    if (not is_diag) and inv_factor.dim() == 2 and inv_factor.shape[0] != target_rows:
        return inv_factor[:target_rows, :target_rows]
    return inv_factor


def match_right_factor(inv_factor: torch.Tensor, target_cols: int, is_diag: bool) -> torch.Tensor:
    """Trim a right factor when the parameter view uses fewer columns."""
    if is_diag and inv_factor.dim() == 1 and inv_factor.shape[0] != target_cols:
        return inv_factor[:target_cols]
    if (not is_diag) and inv_factor.dim() == 2 and inv_factor.shape[0] != target_cols:
        return inv_factor[:target_cols, :target_cols]
    return inv_factor


def row_count_for_param(param: torch.Tensor | None) -> int:
    """Return the row count used by the positional-embedding parameter view."""
    if param is None:
        return 0
    if param.dim() <= 1:
        return 1
    if param.shape[-1] == 0:
        return 0
    return int(param.numel() // param.shape[-1])


def grad_to_rows(grad: torch.Tensor | None):
    """Flatten a parameter gradient into a 2D row-major view."""
    if grad is None:
        return None, 0, None
    if grad.dim() == 0:
        return grad.reshape(1, 1), 1, grad.shape
    if grad.dim() == 1:
        return grad.unsqueeze(0), 1, grad.shape

    rows = int(grad.numel() // grad.shape[-1])
    return grad.reshape(rows, grad.shape[-1]), rows, grad.shape


def slice_factor_rows(
    factor: torch.Tensor | None, start: int, length: int, is_diag: bool
) -> torch.Tensor | None:
    """Slice the positional-embedding factor for one parameter block."""
    if factor is None:
        return None

    if is_diag:
        if factor.dim() != 1:
            return factor
        if factor.shape[0] >= start + length:
            return factor[start:start + length]
        return factor[:length]

    if factor.dim() != 2:
        return factor
    if factor.shape[0] >= start + length:
        return factor[start:start + length, start:start + length]
    return factor[:length, :length]


def precondition_embedding_grad(
    grad: torch.Tensor,
    inv_a: torch.Tensor | None,
    inv_g: torch.Tensor | None,
    g_is_diag: bool,
) -> torch.Tensor:
    """Precondition an embedding weight gradient with its cached factors.

    This function densifies sparse embedding grads when needed, then applies
    the token-frequency factor on the left and the output factor on the right.
    It returns a dense preconditioned gradient tensor for the embedding table.
    It is wired to the embedding branch in ``SahaboseKFAC.step()``, which is why
    its sparse-handling behavior matters for language-model training.
    """
    # Embedding layers often expose sparse gradients, but the factor math
    # below expects a dense matrix view.
    precon_grad = grad.to_dense() if grad.is_sparse else grad
    if inv_a is not None:
        precon_grad = left_multiply(precon_grad, inv_a, True)
    if inv_g is not None:
        precon_grad = right_multiply(precon_grad, inv_g, g_is_diag)
    return precon_grad


def precondition_positional_grad(
    grad: torch.Tensor,
    inv_a: torch.Tensor | None,
    inv_g: torch.Tensor | None,
    a_is_diag: bool,
    g_is_diag: bool,
    row_offset: int,
) -> torch.Tensor:
    """Precondition one positional-embedding parameter block in row view.

    This function flattens the parameter gradient, slices the matching rows
    from the positional factor, and applies both inverse factors.
    It returns a tensor reshaped back to the original parameter layout.
    It is wired to the positional-embedding branch in ``SahaboseKFAC.step()``,
    where separate class and position embeddings share one combined factor.
    """
    grad_rows, grad_row_count, orig_shape = grad_to_rows(grad)
    if grad_rows is None or grad_row_count == 0 or orig_shape is None:
        return grad

    # The row-offset keeps class and position embeddings aligned with the
    # shared positional factor built during factor extraction.
    precon_rows = grad_rows
    if inv_a is not None:
        inv_a_eff = slice_factor_rows(inv_a, row_offset, grad_row_count, a_is_diag)
        precon_rows = left_multiply(precon_rows, inv_a_eff, a_is_diag)
    if inv_g is not None:
        precon_rows = right_multiply(precon_rows, inv_g, g_is_diag)
    return precon_rows.reshape(orig_shape)


def precondition_mha_in_proj_grad(
    grad: torch.Tensor,
    inv_a: torch.Tensor | None,
    inv_g: torch.Tensor | None,
    a_is_diag: bool,
    g_is_diag: bool,
) -> torch.Tensor:
    """Precondition the packed QKV input-projection weight for MHA.

    This function splits the packed projection into Q, K, and V row blocks
    and applies the same inverse factors to each block independently.
    It returns the concatenated preconditioned weight gradient.
    It is wired to the MHA branch in ``SahaboseKFAC.step()``, which is why it
    preserves the packed in-proj layout used by PyTorch attention modules.
    """
    # PyTorch packs Q, K, and V into one parameter, so we preserve that
    # layout while still preconditioning each block explicitly.
    precon_blocks = []
    for block in grad.chunk(3, dim=0):
        precon = block
        if inv_g is not None:
            precon = left_multiply(precon, inv_g, g_is_diag)
        if inv_a is not None:
            precon = right_multiply(precon, inv_a, a_is_diag)
        precon_blocks.append(precon)
    return torch.cat(precon_blocks, dim=0)


def precondition_rnn_weight_ih_grad(
    grad: torch.Tensor,
    inv_a: torch.Tensor | None,
    inv_g: torch.Tensor | None,
    a_is_diag: bool,
    g_is_diag: bool,
) -> torch.Tensor:
    """Precondition the input-hidden weight block for an RNN."""
    precon_grad = grad
    if inv_g is not None:
        precon_grad = left_multiply(precon_grad, inv_g, g_is_diag)
    if inv_a is not None:
        precon_grad = right_multiply(precon_grad, inv_a, a_is_diag)
    return precon_grad


def precondition_layernorm_grads(
    weight_grad: torch.Tensor,
    bias_grad: torch.Tensor | None,
    inv_a: torch.Tensor | None,
    inv_g: torch.Tensor | None,
    a_is_diag: bool,
    g_is_diag: bool,
):
    """Precondition LayerNorm weight and bias as one small parameter block.

    This function packs the affine gradients together, trims inverse factors
    when needed, and applies the left and right preconditioning passes.
    It returns a tuple of preconditioned weight and optional bias gradients.
    It is wired to the LayerNorm branch in ``SahaboseKFAC.step()``, so it keeps
    the affine parameter update consistent with the factor geometry in use.
    """
    # LayerNorm affine parameters are tiny, so it is simplest to treat
    # them as one joint block before unpacking them again.
    grad_w = weight_grad.unsqueeze(1)
    grad_full = torch.cat([grad_w, bias_grad.unsqueeze(1)], dim=1) if bias_grad is not None else grad_w

    if inv_g is not None:
        inv_g_eff = match_left_factor(inv_g, grad_full.shape[0], g_is_diag)
        grad_full = left_multiply(grad_full, inv_g_eff, g_is_diag)
    if inv_a is not None:
        inv_a_eff = match_right_factor(inv_a, grad_full.shape[1], a_is_diag)
        grad_full = right_multiply(grad_full, inv_a_eff, a_is_diag)

    if bias_grad is None:
        return grad_full[:, 0], None
    return grad_full[:, 0], grad_full[:, 1]


def precondition_weight_bias_grad(
    weight_grad: torch.Tensor,
    bias_grad: torch.Tensor | None,
    inv_a: torch.Tensor | None,
    inv_g: torch.Tensor | None,
    a_is_diag: bool,
    g_is_diag: bool,
    spatial_size: int,
    is_conv: bool,
):
    """Precondition a linear or conv weight gradient together with bias.

    This function builds the 2D gradient view expected by K-FAC, applies both
    inverse factors, and restores the original weight shape afterward.
    It returns a tuple of preconditioned weight and optional bias gradients.
    It is wired to the default dense and conv branch in ``SahaboseKFAC.step()``,
    which makes it the main helper for standard trainable layers.
    """
    # Dense and conv layers share the same matrix math once the conv
    # kernel is flattened into an output-by-input view.
    orig_shape = weight_grad.shape
    grad_reshape = weight_grad.view(weight_grad.shape[0], -1) if is_conv else weight_grad

    grad_full = (
        torch.cat([grad_reshape, bias_grad.unsqueeze(1)], dim=1)
        if bias_grad is not None
        else grad_reshape
    )

    if inv_g is not None:
        grad_full = left_multiply(grad_full, inv_g, g_is_diag)
    if inv_a is not None:
        grad_full = right_multiply(grad_full, inv_a, a_is_diag)
    grad_full = grad_full / spatial_size

    if bias_grad is not None:
        precon_w = grad_full[:, :-1]
        precon_b = grad_full[:, -1]
    else:
        precon_w = grad_full
        precon_b = None

    precon_w = precon_w.view(orig_shape) if is_conv else precon_w
    return precon_w, precon_b
