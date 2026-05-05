# SahaBose-KFAC: Quick Start Guide

This guide gets you from a fresh checkout to a running optimizer example or
experiment.

---

## 1. Install

```bash
git clone https://github.com/Rishik00/SAHABOSE-KFAC.git
cd SAHABOSE-KFAC

python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\Activate.ps1    # Windows PowerShell

pip install -r requirements.txt
```

Run examples and tests from the repository root so Python can import the local
`sahabose_kfac` package.

---

## 2. Use the Optimizer

The optimizer is exported directly from the package initializer at
`sahabose_kfac/__init__.py`:

```python
import torch
import torch.nn as nn
from sahabose_kfac import SahaboseKFAC

model = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
dataloader = ...   # your DataLoader
criterion = nn.CrossEntropyLoss()

optimizer = SahaboseKFAC(
    model,
    lr=1e-3,
    damping=1e-3,
    mass_target=0.9,
    alpha_min=0.3,
    warmup_steps=1000,
    update_freq=100,
)

for batch_x, batch_y in dataloader:
    optimizer.zero_grad()
    loss = criterion(model(batch_x), batch_y)
    loss.backward()
    optimizer.step()
```

For LoRA fine-tuning, pass `lora_only=True` to restrict preconditioning to
adapter parameters:

```python
optimizer = SahaboseKFAC(model, lr=1e-3, lora_only=True, update_freq=50)
```

To inspect which layers are covered:

```python
from sahabose_kfac import audit_sahabose_coverage, format_sahabose_coverage

report = audit_sahabose_coverage(model)
print(format_sahabose_coverage(report))
```

### Key Hyperparameters

| Parameter | Default | What it controls |
|-----------|---------|------------------|
| `lr` | `0.001` | Learning rate |
| `damping` | `0.001` | Tikhonov damping applied to head modes |
| `lp_tail` | `1.0` | Bose tail floor used to cap inverse gain for tail modes |
| `mass_target` | `0.9` | Bose mass fraction retained in the head subspace |
| `alpha_min` | `0.3` | Starting Saha exponent for spectral compression |
| `alpha_max` | `1.0` | Final Saha exponent |
| `warmup_steps` | `1000` | Steps used to anneal `alpha_min` to `alpha_max` |
| `update_freq` | `100` | Steps between Kronecker factor refreshes |
| `momentum` | `0.9` | Momentum applied to parameter updates |
| `weight_decay` | `0` | Weight decay |
| `max_full_factor_dim` | `2048` | Factors larger than this use diagonal handling |

---

## 3. Run a Supported Experiment

Experiment settings live in YAML files under `configs/`. Edit the relevant
config file, then pass it to the matching script.

### Flickr30k Image Captioning

```bash
# BLIP
python scripts/image_captioning_blip.py --config configs/image_captioning_blip.yaml

# Qwen2-VL
python scripts/image_captioning.py --config configs/image_captioning.yaml
```

### Flickr30k Image-Text Retrieval

```bash
python scripts/text_retrieval.py --config configs/text_retrieval.yaml
```

### LLM Benchmarks

```bash
# AG News text classification
python scripts/ag_news.py --config configs/ag_news.yaml

# SNLI natural language inference
python scripts/snli.py --config configs/snli.yaml

# SQuAD question answering
python scripts/squad.py --config configs/squad.yaml
```

### VQA

```bash
python scripts/vqa.py --config configs/vqa.yaml
```

---

## 4. Run Tests

```bash
pytest sahabose_kfac/tests -v
```

For full documentation, see [README.md](README.md).
