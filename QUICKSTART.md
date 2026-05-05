# SahaBose-KFAC: Quick Start Guide

This guide gets you from zero to a running experiment or optimizer integration in under five minutes.

---

## 1. Install

```bash
git clone https://github.com/<RepoThing>/SAHABOSE-KFAC.git
cd SAHABOSE-KFAC

python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\Activate.ps1    # Windows PowerShell

pip install -r requirements.txt
```

---

## 2. Use the Optimizer

The optimizer is exported directly from the package initializer at `src/sahabose_kfac/__init__.py`:

```python
from sahabose_kfac import SahaboseKFAC

optimizer = SahaboseKFAC(model, lr=1e-3, update_freq=10)
```

Drop it into a standard training loop:

```python
for epoch in range(num_epochs):
    for batch in dataloader:
        optimizer.zero_grad()
        loss = model(batch)
        loss.backward()
        optimizer.step()
```

### Key hyperparameters

| Parameter | Default | What it controls |
|-----------|---------|-----------------|
| `lr` | `1e-3` | Learning rate |
| `update_freq` | `10` | Steps between Kronecker factor refreshes |
| `max_full_factor_dim` | `512` | Layers with factors larger than this fall back to diagonal |
| `alpha_t` | annealed | Saha exponent — controls how aggressively to flatten the spectrum early in training |
| `mass_target` | `0.95` | Bose mass fraction — fraction of spectral mass to keep in the "head" subspace |
| `lambda_tail` | `1e-2` | Bose tail floor — inverse gain cap for tail eigenmodes |
| `damping` | `1e-4` | Tikhonov damping applied to the head modes |

---

## 3. Run a Supported Experiment

All scripts read their configuration from constants defined near the top of the file. Edit those before running.

### Flickr30k Image Captioning

```bash
# BLIP
python src/image_captioning_blip.py

# Qwen2-VL
python src/image_captioning_qwen.py
```

### COCO Image Captioning (PaliGemma + LoRA)

```bash
python src/coco_image_captioning.py
```

### Flickr30k Image-Text Retrieval (SigLIP)

```bash
python src/train_text_retrieval_siglip.py
```

### LLM Benchmarks (Experimental)

```bash
# AG News text classification
python src/anish/ag_news.py

# SNLI natural language inference
python src/anish/snli.py

# SQuAD question answering
python src/anish/squad.py
```

---
For full documentation, see [README.md](README.md).
