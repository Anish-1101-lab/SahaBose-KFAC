import torch
import torch.nn as nn

from layers import (
    Conv2dLayerUpdater,
    EmbeddingLayerUpdater,
    LayerNormUpdater,
    LinearLayerUpdater,
    PositionalEmbeddingLayerUpdater,
)


def test_linear_layer_updater_extract_and_precondition_shape():
    layer = nn.Linear(5, 3, bias=True)
    updater = LinearLayerUpdater(layer)

    x = torch.randn(4, 5)
    g = torch.randn(4, 3)
    a_raw, g_raw = updater.extract_factors((x,), (g,))

    inv_a = torch.eye(a_raw.shape[1])
    inv_g = torch.eye(g_raw.shape[1])

    grad = torch.randn(3, 6)
    precon = updater.precondition(grad, inv_a, inv_g, a_is_diag=False, g_is_diag=False)
    assert precon.shape == grad.shape


def test_embedding_layer_updater_extract_and_precondition_shape():
    layer = nn.Embedding(11, 4)
    updater = EmbeddingLayerUpdater(layer)

    indices = torch.randint(0, 11, (2, 3))
    grad_out = torch.randn(2, 3, 4)
    a_raw, g_raw = updater.extract_factors((indices,), (grad_out,))

    assert a_raw.shape == (11,)
    assert g_raw.shape[-1] == 4

    grad = torch.randn(11, 4)
    inv_a = torch.ones(11)
    inv_g = torch.eye(4)
    precon = updater.precondition(grad, inv_a, inv_g, a_is_diag=True, g_is_diag=False)
    assert precon.shape == grad.shape


def test_conv2d_layer_updater_precondition_shape():
    layer = nn.Conv2d(3, 6, kernel_size=3, padding=1, bias=False)
    updater = Conv2dLayerUpdater(layer)

    x = torch.randn(2, 3, 8, 8)
    g = torch.randn(2, 6, 8, 8)
    a_raw, g_raw = updater.extract_factors((x,), (g,))

    inv_a = torch.eye(a_raw.shape[1])
    inv_g = torch.eye(g_raw.shape[1])

    grad = torch.randn_like(layer.weight)
    precon = updater.precondition(grad, inv_a, inv_g, a_is_diag=False, g_is_diag=False, spatial_size=64)
    assert precon.shape == grad.shape


def test_layernorm_updater_precondition_shape():
    layer = nn.LayerNorm(8)
    updater = LayerNormUpdater(layer)

    x = torch.randn(3, 5, 8)
    g = torch.randn(3, 5, 8)
    a_raw, g_raw = updater.extract_factors((x,), (g,))

    inv_a = torch.eye(a_raw.shape[1])
    inv_g = torch.eye(g_raw.shape[1])

    grad = torch.randn(8, 2)
    precon = updater.precondition(grad, inv_a, inv_g, a_is_diag=False, g_is_diag=False)
    assert precon.shape == grad.shape


def test_positional_embedding_layer_updater_precondition_shape():
    class TinyPositionalEmbeddings(nn.Module):
        def __init__(self):
            super().__init__()
            self.class_embedding = nn.Parameter(torch.randn(1, 1, 8))
            self.position_embedding = nn.Parameter(torch.randn(1, 4, 8))

    layer = TinyPositionalEmbeddings()
    updater = PositionalEmbeddingLayerUpdater(layer)

    grad = torch.randn(5, 8)
    inv_a = torch.ones(5)
    inv_g = torch.eye(8)
    precon = updater.precondition(grad, inv_a, inv_g, a_is_diag=True, g_is_diag=False)
    assert precon.shape == grad.shape
