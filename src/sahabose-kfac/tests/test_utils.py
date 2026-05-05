import torch
import torch.nn as nn

from sahabose_kfac import KFACUtils, SahaScheduler


def test_scheduler_monotonic_warmup_bounds():
    scheduler = SahaScheduler(alpha_min=0.2, alpha_max=1.0, warmup_steps=10)
    values = [scheduler.get_alpha(step) for step in range(0, 11)]

    assert values[0] == 0.2
    assert values[-1] == 1.0
    assert all(values[i] <= values[i + 1] for i in range(len(values) - 1))


def test_get_layer_type_supported_modules():
    assert KFACUtils.get_layer_type(nn.Linear(4, 3)) == "linear"
    assert KFACUtils.get_layer_type(nn.Conv2d(3, 8, kernel_size=3)) == "conv2d"
    assert KFACUtils.get_layer_type(nn.LayerNorm(8)) == "layernorm"
    assert KFACUtils.get_layer_type(nn.Embedding(10, 6)) == "embedding"
    assert KFACUtils.get_layer_type(nn.RNN(5, 7, batch_first=True)) == "rnn"
    assert KFACUtils.get_layer_type(nn.MultiheadAttention(16, 4, batch_first=True)) == "mha"


def test_linear_factor_extraction_and_covariance_shapes():
    layer = nn.Linear(5, 3, bias=True)
    x = torch.randn(4, 5)
    g = torch.randn(4, 3)

    a_raw, g_raw = KFACUtils.extract_factors(layer, (x,), (g,))
    assert a_raw.shape == (4, 6)
    assert g_raw.shape == (4, 3)

    a_cov = KFACUtils.compute_cov(a_raw)
    g_cov = KFACUtils.compute_cov(g_raw)
    g_diag = KFACUtils.compute_diag_cov(g_raw)

    assert a_cov.shape == (6, 6)
    assert g_cov.shape == (3, 3)
    assert g_diag.shape == (3,)


def test_positional_embedding_layer_type_and_factors():
    class TinyPositionalEmbeddings(nn.Module):
        def __init__(self):
            super().__init__()
            self.class_embedding = nn.Parameter(torch.randn(1, 1, 8))
            self.position_embedding = nn.Parameter(torch.randn(1, 4, 8))

        def forward(self, x):
            return x + self.position_embedding

    layer = TinyPositionalEmbeddings()
    assert KFACUtils.get_layer_type(layer) == "positional_embedding"

    g = torch.randn(2, 5, 8)
    a_raw, g_raw = KFACUtils.extract_factors(layer, (torch.randn(2, 5, 8),), (g,))

    assert a_raw.shape == (5,)
    assert g_raw.shape == (10, 8)
    assert torch.isclose(a_raw.sum(), torch.tensor(1.0, dtype=a_raw.dtype, device=a_raw.device))
