# SABER-KFAC

A PyTorch implementation of the SABER-KFAC optimizer, which enhances K-FAC with spectral stability mechanisms.

## Features

- **SABER-KFAC Optimizer**: K-FAC with Bose operator and Saha annealing for improved stability
- **Shampoo Optimizer**: Reference implementation for comparison
- **Spectral Analysis**: Tools for visualizing eigenvalue distributions

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from saber import SaberKFAC

model = YourModel()
optimizer = SaberKFAC(model, lr=0.01)

for data, target in dataloader:
    optimizer.zero_grad()
    loss = criterion(model(data), target)
    loss.backward()
    optimizer.step()
```

## Benchmarks

- `train_mnist.py` - Basic training example on MNIST
- `train_cifar.py` - Training on CIFAR-10
- `benchmark_time_to_target.py` - Efficiency comparison
- `benchmark_lr_sweep.py` - Stability analysis across learning rates
- `compare_optimizers.py` - Head-to-head optimizer comparison

## Project Structure

```
saber/
├── optimizer.py      # SABER-KFAC implementation
├── operators.py      # Bose and Saha spectral operators
├── kfac_utils.py     # K-FAC utilities
├── shampoo.py        # Shampoo optimizer
└── scheduler.py      # Learning rate scheduling
```

## License

MIT
