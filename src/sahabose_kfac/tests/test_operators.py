import torch

from sahabose_kfac import bose_operator, saha_operator


def test_saha_operator_power_transform():
    eigenvalues = torch.tensor([1.0, 4.0, 9.0])
    alpha_t = 0.5
    expected = torch.tensor([1.0, 2.0, 3.0])
    result = saha_operator(eigenvalues, alpha_t, epsilon=0.0)
    assert torch.allclose(result, expected)


def test_bose_operator_head_tail_split():
    vals = torch.tensor([0.1, 100.0, 1.0, 10.0])
    lambda_t = 0.0
    lambda_tail = 1000.0
    mass_target = 0.95

    weights, indices = bose_operator(vals, lambda_tail, mass_target, lambda_t)

    expected_weights = torch.tensor([0.01, 0.1, 0.001, 0.001])
    expected_indices = torch.tensor([1, 3, 2, 0])

    assert torch.allclose(weights, expected_weights)
    assert torch.equal(indices, expected_indices)
