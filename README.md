# SahaBose-KFAC

<p align="center">
  <img src="assets/demo.png" width="720" alt="SahaBose-KFAC optimization trajectories">
</p>

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Code repository for:** SahaBose-KFAC: Making KFAC Stable via Spectral Annealing and Curvature Condensation.

[Quick Start](QUICKSTART.md) | [Website](https://pragyaai.github.io/sahabosekfac/)

---

## What It Does

**SahaBose-KFAC** extends KFAC with two spectral operators that decouple stability from efficiency:

- **Saha spectral annealing** — replaces uniform damping with time-annealed, mode-wise weights that suppress brittle high-curvature directions early in training, relaxing as estimates stabilize.
- **Bose curvature condensation** — concentrates inversion work on the smallest eigensubspace capturing target curvature mass, routing the noisy tail through a bounded fallback.

Result: matched KFAC task performance with **~34% fewer active eigenvectors** (k* ≈ 436 vs. 663 on Flickr30k captioning).

---

## Results

### Flickr30k Image Captioning — BLIP

| Optimizer | BLEU-1 | BLEU-4 | Train Loss | Mean k* |
|-----------|-------:|-------:|-----------:|---------:|
| AdamW | 67.9 | 27.2 | 8.59 | -- |
| KFAC | 76.4 | 32.2 | 6.36 | 663 |
| **SahaboseKFAC** | **76.4** | **32.2** | **6.36** | **436** |

### Flickr30k Image-Text Retrieval — SigLIP

| Optimizer | I2T R@1 | I2T R@5 | I2T R@10 | T2I R@1 | T2I R@5 | T2I R@10 |
|-----------|--------:|--------:|---------:|--------:|--------:|---------:|
| AdamW | 96.5 | 100.0 | 100.0 | 89.6 | 98.0 | 99.3 |
| KFAC | 95.0 | 100.0 | 100.0 | 89.7 | 99.2 | 99.6 |
| **SahaboseKFAC** | **95.0** | **100.0** | **100.0** | **89.6** | **99.2** | **99.6** |

---

## How It Works

The preconditioner keeps the standard KFAC structure — only the spectral inversion routine changes:

```text
C (raw factor) → Saha → C̃_t (annealed spectrum) → Bose → Ĉ_t⁻¹ (tail-capped inverse) → P_ℓ^SB
```

**Saha** applies a power map before inversion: `σ̃_i(t) = (σ_i + ε)^α_t`, with `α_t` annealing from `α_min` toward 1. This compresses the condition number early in training and relaxes as curvature estimates mature.

**Bose** finds the smallest rank `k*` capturing target mass `m` of the stabilized spectrum, then assigns per-mode weights — full damped inverse for the head, a bounded fallback for the tail.

For full theory with diagrams: [inline layout](README_inline_theory.md) · [side-by-side layout](README_side_by_side_theory.md)

---

## Installation

```bash
git clone https://github.com/Rishik00/SAHABOSE-KFAC.git
cd SAHABOSE-KFAC
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Quick Start

```python
from sahabose_kfac import SahaboseKFAC

optimizer = SahaboseKFAC(
    model,
    lr=1e-3,
    damping=1e-3,
    mass_target=0.9,    # Bose: retain 90% of curvature mass
    alpha_min=0.3,      # Saha: start with strong spectral compression
    warmup_steps=1000,  # Saha: steps to anneal alpha to 1.0
    update_freq=100,
)
```

For LoRA fine-tuning: pass `lora_only=True`. See [QUICKSTART.md](QUICKSTART.md) for full configuration details.

---

## Supported Experiments

| Task | Model | Script |
|------|-------|--------|
| Image captioning | BLIP | `scripts/image_captioning_blip.py` |
| Image captioning | Qwen2-VL | `scripts/image_captioning.py` |
| Image-text retrieval | SigLIP | `scripts/text_retrieval.py` |
| Text classification | Gemma-2-9b + LoRA | `scripts/ag_news.py` |
| NLI | Gemma-2-9b + LoRA | `scripts/snli.py` |
| Reading comprehension | LLaMA-3.2-1B + LoRA | `scripts/squad.py` |
| VQA | PaliGemma + LoRA | `scripts/vqa.py` |

Each script takes `--config configs/<name>.yaml`.

---

## Layer Support

| Layer | Notes |
|-------|-------|
| `nn.Linear` | Full Kronecker factor support |
| `nn.Conv2d` | Spatial factor handling |
| `nn.LayerNorm` | Diagonal approximation |
| `nn.Embedding` | Embedding-specific factors |
| `nn.MultiheadAttention` | Attention projection layers |
| `nn.RNN` | Recurrent layer support |

---

## License

MIT — see [LICENSE](LICENSE).
