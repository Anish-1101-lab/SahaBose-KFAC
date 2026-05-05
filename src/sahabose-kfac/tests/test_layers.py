import torch

from sahabose_kfac import (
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


def test_left_and_right_multiply_shapes():
    grad = torch.randn(4, 3)
    left = left_multiply(grad, torch.eye(4), is_diag=False)
    right = right_multiply(grad, torch.eye(3), is_diag=False)
    assert left.shape == grad.shape
    assert right.shape == grad.shape


def test_embedding_precondition_dense_and_sparse():
    dense_grad = torch.randn(11, 4)
    sparse_grad = dense_grad.to_sparse()
    inv_a = torch.ones(11)
    inv_g = torch.eye(4)

    out_dense = precondition_embedding_grad(dense_grad, inv_a, inv_g, g_is_diag=False)
    out_sparse = precondition_embedding_grad(sparse_grad, inv_a, inv_g, g_is_diag=False)

    assert out_dense.shape == dense_grad.shape
    assert torch.allclose(out_dense, out_sparse)


def test_positional_helpers_slice_rows_correctly():
    grad = torch.randn(1, 4, 8)
    inv_a = torch.arange(5, dtype=torch.float32) + 1
    inv_g = torch.eye(8)

    out = precondition_positional_grad(
        grad,
        inv_a,
        inv_g,
        a_is_diag=True,
        g_is_diag=False,
        row_offset=1,
    )

    assert out.shape == grad.shape
    assert row_count_for_param(grad) == 4
    assert torch.equal(slice_factor_rows(inv_a, 1, 4, True), inv_a[1:5])


def test_mha_and_rnn_precondition_shapes():
    mha_grad = torch.randn(12, 4)
    rnn_grad = torch.randn(12, 4)
    mha_inv_a = torch.eye(4)
    mha_inv_g = torch.eye(4)
    rnn_inv_a = torch.eye(4)
    rnn_inv_g = torch.eye(12)

    mha_out = precondition_mha_in_proj_grad(mha_grad, mha_inv_a, mha_inv_g, False, False)
    rnn_out = precondition_rnn_weight_ih_grad(rnn_grad, rnn_inv_a, rnn_inv_g, False, False)

    assert mha_out.shape == mha_grad.shape
    assert rnn_out.shape == rnn_grad.shape


def test_layernorm_helpers_trim_factors():
    weight_grad = torch.randn(8)
    bias_grad = torch.randn(8)
    inv_g = torch.eye(12)
    inv_a = torch.eye(3)

    out_w, out_b = precondition_layernorm_grads(
        weight_grad,
        bias_grad,
        inv_a,
        inv_g,
        a_is_diag=False,
        g_is_diag=False,
    )

    assert out_w.shape == weight_grad.shape
    assert out_b.shape == bias_grad.shape
    assert match_left_factor(inv_g, 8, False).shape == (8, 8)
    assert match_right_factor(inv_a, 2, False).shape == (2, 2)


def test_weight_bias_precondition_for_linear_and_conv():
    linear_w = torch.randn(3, 5)
    linear_b = torch.randn(3)
    linear_out = precondition_weight_bias_grad(
        linear_w,
        linear_b,
        torch.eye(6),
        torch.eye(3),
        a_is_diag=False,
        g_is_diag=False,
        spatial_size=1,
        is_conv=False,
    )

    conv_w = torch.randn(6, 3, 3, 3)
    conv_b = torch.randn(6)
    conv_out = precondition_weight_bias_grad(
        conv_w,
        conv_b,
        torch.eye(28),
        torch.eye(6),
        a_is_diag=False,
        g_is_diag=False,
        spatial_size=9,
        is_conv=True,
    )

    assert linear_out[0].shape == linear_w.shape
    assert linear_out[1].shape == linear_b.shape
    assert conv_out[0].shape == conv_w.shape
    assert conv_out[1].shape == conv_b.shape
