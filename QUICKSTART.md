# SahaBose-KFAC: Quick Start Guide

This guide gets you from zero to a running experiment or optimizer integration in under five minutes.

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

Optional extras:

```bash
pip install sacrebleu       # needed for captioning BLEU scores
pip install qwen-vl-utils   # needed for Qwen2-VL experiments
```

---

## 2. Use the Optimizer

The public import surface lives at `src/sahabose_kfac.py`, which loads the canonical implementation from `src/sahabose-kfac/sahabose-kfac.py`:

```python
import sys
sys.path.insert(0, "path/to/SAHABOSE-KFAC/src")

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

## 4. Run the Test Suite

```bash
# Full optimizer test suite
pytest src/sahabose-kfac/tests -v

# A single test file
pytest src/sahabose-kfac/tests/test_sahabose_kfac.py -v
```

---

## 5. Layer Coverage Audit

To check which layers of a model will be preconditioned by SahaBose-KFAC versus falling back to a first-order update:

```python
import sys
sys.path.insert(0, "path/to/SAHABOSE-KFAC/src")

from sahabose_kfac import audit_sahabose_coverage

audit_sahabose_coverage(model)
```

---

## Troubleshooting

**OOM on large models**: reduce `max_full_factor_dim` to shrink the set of layers that maintain full Kronecker factors.

**Divergence early in training**: increase `damping` or lower `alpha_t` (flatter early spectrum). The Saha annealing schedule should handle this automatically, but very aggressive learning rates may still require a warmer damping.

**Factor refresh is slow**: increase `update_freq`. Factor refreshes dominate wall-clock overhead; updating every 20–50 steps instead of every step is usually lossless in final accuracy.

**Import error on `sahabose-kfac`**: always import through `sahabose_kfac` — never try to import `sahabose-kfac` directly.

---

For full documentation, see [README.md](README.md).
