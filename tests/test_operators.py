import torch
import pytest
from saber.operators import saha_operator, bose_operator

def test_saha_operator():
    eigenvalues = torch.tensor([1.0, 4.0, 9.0])
    alpha_t = 0.5
    epsilon = 0.0
    
    # (1)^0.5 = 1, (4)^0.5 = 2, (9)^0.5 = 3
    expected = torch.tensor([1.0, 2.0, 3.0])
    result = saha_operator(eigenvalues, alpha_t, epsilon)
    
    assert torch.allclose(result, expected)

def test_bose_operator():
    # Example: [100, 10, 1, 0.1]
    # Total mass = 111.1
    # p = [0.900, 0.090, 0.009, 0.001] (approx)
    # Target m = 0.95
    # k=1 (0.90) < 0.95
    # k=2 (0.99) >= 0.95 -> k*=2
    
    # Weights should be:
    # Head (k<=2): 1/(val + lambda_t)
    # Tail (k>2): 1/lambda_tail
    
    vals = torch.tensor([0.1, 100.0, 1.0, 10.0]) # Unsorted
    lambda_t = 0.0
    lambda_tail = 1000.0
    mass_target = 0.95
    
    weights, indices = bose_operator(vals, lambda_tail, mass_target, lambda_t)
    
    # Sorted descending: [100, 10, 1, 0.1]
    # k* should be 2
    
    # Head weights: 1/100, 1/10
    # Tail weights: 1/1000, 1/1000
    
    expected_weights = torch.tensor([0.01, 0.1, 0.001, 0.001])
    
    assert torch.allclose(weights, expected_weights)
    
    # Check indices sort
    # Original: [0.1, 100, 1, 10] (indices 0, 1, 2, 3)
    # Sorted: [100, 10, 1, 0.1] (indices 1, 3, 2, 0)
    expected_indices = torch.tensor([1, 3, 2, 0])
    assert torch.equal(indices, expected_indices)
