# SABER-KFAC

A PyTorch implementation of the SABER-KFAC optimizer, which enhances K-FAC with spectral stability mechanisms.

## Features

- **SABER-KFAC Optimizer**: K-FAC with Bose operator and Saha annealing for improved stability
- **Shampoo Optimizer**: Kronecker-product preconditioned tensor optimization
- **SOAP Optimizer**: ShampoO with Adam in the Preconditioner's eigenbasis
- **EKFAC Optimizer**: Empirical K-FAC with diagonal correction in eigenbasis
- **CASPR Optimizer**: Kronecker-sum-based structured preconditioning
- **Spectral Analysis**: Tools for visualizing eigenvalue distributions and logdet dynamics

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

- `train_snli_llama.py` - Large-scale benchmark on SNLI with Gemma-2-9b (LoRA)
- `benchmark_time_to_target.py` - Efficiency comparison
- `benchmark_lr_sweep.py` - Stability analysis across learning rates
- `compare_optimizers.py` - Head-to-head optimizer comparison

## Project Structure

```
saber/
├── optimizer.py      # SABER-KFAC implementation
├── shampoo.py        # Shampoo optimizer
├── soap.py           # SOAP implementation
├── ekfac.py          # EKFAC implementation
├── caspr.py          # CASPR (Kronecker-sum) implementation
├── operators.py      # Bose and Saha spectral operators
├── kfac_utils.py     # K-FAC utilities
└── scheduler.py      # Learning rate scheduling
```

## License

MIT
