# SahaBose-KFAC

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Code repository for the paper:** SahaBose-KFAC: Making KFAC Stable via Spectral Annealing and Curvature Condensation.

> *SahaBose-KFAC decouples stability from efficiency in second-order optimization: Saha controls spectral brittleness while Bose reduces curvature overhead and limits tail-noise amplification.*

[Quick Start](QUICKSTART.md) | [Website](https://pragyaai.github.io/sahabosekfac/)

---

## Table of Contents

- [Abstract](#abstract)
- [Results](#results)
- [Methodology](#methodology-sahabose-kfac-operators)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Supported Experiments](#supported-experiments)
- [Layer Support](#layer-support)
- [Repository Layout](#repository-layout)
- [License](#license)

---

## Abstract

Kronecker-Factored Approximate Curvature (KFAC) is a principled approximation to natural-gradient descent, yet its practical adoption in modern deep networks remains limited by two persistent barriers: instability and brittle tuning induced by scalar, globally chosen damping, and high curvature-management overhead from maintaining and inverting full-rank Kronecker factors. We introduce **SahaBose-KFAC**, a principled extension of KFAC that improves the stability of second-order preconditioning through two complementary spectral operators inspired by principles drawn from the work of physicists Meghnad Saha and Satyendranath Bose.

Specifically, **Saha spectral annealing** replaces uniform damping with temperature-annealed, mode-wise damping in the Kronecker eigenbasis, selectively suppressing high-curvature and poorly estimated directions during early, unstable phases of training and relaxing this control as curvature estimates stabilize. **Bose curvature condensation** ranks eigenmodes by stabilized Fisher contribution and concentrates computation onto the smallest adaptive eigensubspace capturing most of the useful curvature signal, while routing the residual spectral tail through a lightweight fallback with bounded inverse gain.

Together, these operators decouple stability from efficiency: Saha controls spectral brittleness, while Bose reduces overhead and limits tail-noise amplification. We validate SahaBose-KFAC on VLM tasks -- Flickr30k image captioning and image-text retrieval -- against AdamW and KFAC baselines, demonstrating matched task performance with a substantially reduced active eigensubspace (Bose condensation rank k* ~= 436 vs. 663 for vanilla KFAC). Scripts for LLM tasks (SQuAD, SNLI, AG News) and VQA are also provided.

---

## Results

Higher is better except where noted.

### Flickr30k Image Captioning -- BLIP

| Optimizer | BLEU-1 | BLEU-4 | Train Loss | Mean k\* |
|-----------|-------:|-------:|-----------:|---------:|
| AdamW | 67.9 | 27.2 | 8.59 | -- |
| KFAC | 76.4 | 32.2 | 6.36 | 663 |
| **SahaboseKFAC** | **76.4** | **32.2** | **6.36** | **436** |

SahaboseKFAC matches KFAC quality while using ~34% fewer active eigenvectors per factor refresh.

### Flickr30k Image-Text Retrieval -- SigLIP

| Optimizer | I2T R@1 | I2T R@5 | I2T R@10 | T2I R@1 | T2I R@5 | T2I R@10 |
|-----------|--------:|--------:|---------:|--------:|--------:|---------:|
| AdamW | 96.5 | 100.0 | 100.0 | 89.6 | 98.0 | 99.3 |
| KFAC | 95.0 | 100.0 | 100.0 | 89.7 | 99.2 | 99.6 |
| **SahaboseKFAC** | **95.0** | **100.0** | **100.0** | **89.6** | **99.2** | **99.6** |

---

## Methodology: SahaBose-KFAC Operators

SahaBose-KFAC does not change the KFAC factorization, the objective, or the outer optimizer. It modifies only the spectral behavior of the factor inverses at refresh time. The layer preconditioner retains the standard Kronecker form

$$P_{\ell,t}^{\text{SB}} = \hat{A}_{\ell,t}^{-1} \otimes \hat{G}_{\ell,t}^{-1}, \quad \Delta W_\ell = -\hat{G}_{\ell,t}^{-1}(\nabla_{W_\ell} \mathcal{L})\hat{A}_{\ell,t}^{-1},$$

but the inverses $\hat{A}^{-1}$ and $\hat{G}^{-1}$ are produced by the two operators below rather than by naive Tikhonov damping.

```text
C (raw factor) -> Saha -> C_tilde_t (anneal/flatten) -> Bose -> C_hat_t^-1 (tail cap + invert) -> P_l^SB
```

### The Failure Mode: Inverse-Spectrum Tail Amplification

For a KFAC factor $C \in \{A_\ell, G_\ell\}$ with eigendecomposition $C = U\,\text{diag}(\sigma)\,U^\top$, standard Tikhonov damping gives $(C + \lambda I)^{-1} = U\,\text{diag}((\sigma_i + \lambda)^{-1})\,U^\top$. Each eigendirection is scaled by inverse gain $g_i(\lambda) = (\sigma_i + \lambda)^{-1}$.

The over-damping paradox: small $\sigma_i$ (tail modes) induce large inverse gain exactly where stochastic estimation noise is largest. Increasing $\lambda$ suppresses these modes but when $\lambda \gg \sigma_1$ the inversion collapses to a scaled first-order update. Inverse error scales quadratically with tail gain, motivating two distinct repairs: gain should depend on mode reliability, not a global scalar; and full-rank inversion should not be wasted uniformly on long noisy tails.

### 1. Saha Spectral Annealing

The Saha operator is a time-dependent annealing map applied to factor eigenvalues before inversion. Given $C = U\,\text{diag}(\sigma)\,U^\top$ with $\sigma_1 \geq \cdots \geq \sigma_d \geq 0$, define annealed eigenvalues

$$\tilde{\sigma}_i(t) = (\sigma_i + \varepsilon)^{\alpha_t}, \quad 0 < \alpha_t \leq 1,$$

with $\alpha_t$ increasing toward 1 over the course of training.

**Condition-number compression.** Saha compresses the condition number:

$$\kappa(\tilde{C}_t) = \frac{\tilde{\sigma}_1(t)}{\tilde{\sigma}_d(t)} \leq \left(\frac{\sigma_1 + \varepsilon}{\sigma_d + \varepsilon}\right)^{\alpha_t}.$$

A raw spectrum with $\kappa \approx 4.3 \times 10^4$ can be reduced to $\kappa \approx 25$ with $\alpha_t = 0.30$. Crucially, Saha does not discard directions -- it only changes how aggressively their curvature is trusted at a given step. As training proceeds and factor estimates stabilize, $\alpha_t \to 1$ recovers the native KFAC geometry.

### 2. Bose Curvature Condensation

Even after early instability subsides, KFAC factors remain structurally heavy-tailed: a small head captures most curvature mass while a long tail contains weak or noisy modes.

**Condensation rank.** Define normalized spectral mass $p_i = \tilde{\sigma}_i(t) / \sum_j \tilde{\sigma}_j(t)$ and cumulative sum $C_k = \sum_{i=1}^k p_i$. Given a target mass fraction $m \in (0, 1]$, the condensation rank is $k^* = \min\{k : C_k \geq m\}$.

**Head-and-tail inverse weights.**

$$w_i(t) = \begin{cases} (\tilde{\sigma}_i(t) + \lambda_t)^{-1} & i \leq k^*, \\ \lambda_{\text{tail}}^{-1} & i > k^*, \end{cases}$$

yielding $\hat{C}_t^{-1} = U\,\text{diag}(w(t))\,U^\top$ with the hard guarantee $w_i(t) \leq \lambda_{\text{tail}}^{-1}$ for all tail modes.

Bose is not truncated SVD -- tail directions are not discarded. It is also not global over-damping -- the head inverse is unchanged. It is a selective cap: full-rank spectral effort is concentrated where it carries reliable curvature signal, while the noisy tail is routed through a safe, bounded fallback.

### Full Algorithm

**Algorithm: SahaBose-KFAC -- Per-Factor Inverse (at each eigensolve refresh)**

```text
Input: factor C, annealing exponent alpha_t, mass target m, damping lambda_t, tail floor lambda_tail, stabilizer epsilon > 0

1. Eigendecompose:   C = U diag(sigma) U^T   with sigma_1 >= ... >= sigma_d >= 0
2. Saha annealing:   sigma_tilde_i(t) <- (sigma_i + epsilon)^(alpha_t)
3. Bose rank:        normalize p_i = sigma_tilde_i(t) / sum_j sigma_tilde_j(t),
                     k* = min{k : sum_{i=1}^k p_i >= m}
4. Bose weights:     w_i(t) = (sigma_tilde_i(t) + lambda_t)^-1   for i <= k*
                     w_i(t) = lambda_tail^-1                    for i > k*
5. Return:           C_hat_t^-1 = U diag(w(t)) U^T
```

**Complexity note.** Relative to standard KFAC, only the spectral inversion routine changes. With a partial eigensolve (top-$k^*$ head plus a constant-cost tail rule), the dominant cost becomes the head solve -- substantially cheaper when $k^* \ll d$.

---

## Installation

### Requirements

| Package | Version | Purpose |
|---------|---------|---------|
| `torch` | >= 2.0 | Deep learning framework |
| `numpy` | >= 1.24 | Numerical operations |
| `matplotlib` | >= 3.7 | Plotting |
| `transformers` | >= 4.38 | Model APIs (BLIP, SigLIP, Qwen2-VL, PaliGemma) |
| `datasets` | >= 2.14 | HuggingFace dataset loading |
| `peft` | >= 0.9 | LoRA adapter integration |
| `accelerate` | >= 0.27 | Distributed training utilities |
| `sentencepiece` | >= 0.1.99 | Tokenizer backend |
| `pyyaml` | >= 6.0 | Config file parsing |
| `tensorboard` | >= 2.14 | Profiling trace viewer |
| `sacrebleu` | -- | BLEU evaluation |
| `pytest` | >= 7.4 | Test runner |

### Install

```bash
git clone https://github.com/Rishik00/SAHABOSE-KFAC.git
cd SAHABOSE-KFAC

python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\Activate.ps1    # Windows PowerShell

pip install -r requirements.txt
```

Run examples and tests from the repository root so Python can import the local `sahabose_kfac` package.

---

## Quick Start

### 1. Use the optimizer in your code

```python
import torch
import torch.nn as nn
from sahabose_kfac import SahaboseKFAC, SahaScheduler

model = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
dataloader = ...   # your DataLoader
criterion = nn.CrossEntropyLoss()

optimizer = SahaboseKFAC(
    model,
    lr=1e-3,
    damping=1e-3,
    mass_target=0.9,    # Bose: retain 90% of curvature mass in the head subspace
    alpha_min=0.3,      # Saha: start with strong spectral compression
    warmup_steps=1000,  # Saha: steps to anneal alpha from alpha_min to 1.0
    update_freq=100,    # refresh Kronecker factors every 100 steps
)

for batch_x, batch_y in dataloader:
    loss = criterion(model(batch_x), batch_y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

For LoRA fine-tuning, pass `lora_only=True` to restrict preconditioning to adapter parameters:

```python
from peft import get_peft_model, LoraConfig
model = get_peft_model(base_model, LoraConfig(...))

optimizer = SahaboseKFAC(model, lr=1e-3, lora_only=True, update_freq=50)
```

To confirm which layers are being preconditioned:

```python
from sahabose_kfac import audit_sahabose_coverage, format_sahabose_coverage
report = audit_sahabose_coverage(model)
print(format_sahabose_coverage(report))
```

### 2. Run a supported experiment

```bash
# Flickr30k captioning with BLIP
python scripts/image_captioning_blip.py --config configs/image_captioning_blip.yaml

# Flickr30k image-text retrieval with SigLIP
python scripts/text_retrieval.py --config configs/text_retrieval.yaml

# AG News text classification with Gemma-2-9b + LoRA
python scripts/ag_news.py --config configs/ag_news.yaml

# SNLI with Gemma-2-9b + LoRA
python scripts/snli.py --config configs/snli.yaml

# SQuAD with LLaMA-3.2-1B + LoRA
python scripts/squad.py --config configs/squad.yaml

# VQAv2 with PaliGemma + LoRA
python scripts/vqa.py --config configs/vqa.yaml
```

### 3. Run the optimizer test suite

```bash
pytest sahabose_kfac/tests -v
```

See [QUICKSTART.md](QUICKSTART.md) for a detailed walkthrough including key hyperparameters and experiment configuration.

---

## Supported Experiments

| Task | Model | Dataset | Script | Config |
|------|-------|---------|--------|--------|
| Image captioning | BLIP | Flickr30k | `scripts/image_captioning_blip.py` | `configs/image_captioning_blip.yaml` |
| Image captioning | Qwen2-VL | Flickr30k | `scripts/image_captioning.py` | `configs/image_captioning.yaml` |
| Image-text retrieval | SigLIP | Flickr30k | `scripts/text_retrieval.py` | `configs/text_retrieval.yaml` |
| Text classification | Gemma-2-9b + LoRA | AG News | `scripts/ag_news.py` | `configs/ag_news.yaml` |
| Natural language inference | Gemma-2-9b + LoRA | SNLI | `scripts/snli.py` | `configs/snli.yaml` |
| Reading comprehension | LLaMA-3.2-1B + LoRA | SQuAD | `scripts/squad.py` | `configs/squad.yaml` |
| Visual question answering | PaliGemma + LoRA | VQAv2 | `scripts/vqa.py` | `configs/vqa.yaml` |

---

## Layer Support

The optimizer supports preconditioning for:

| Layer type | Notes |
|-----------|-------|
| `nn.Linear` | Full Kronecker factor support |
| `nn.Conv2d` | Spatial factor handling |
| `nn.LayerNorm` | Diagonal approximation |
| `nn.Embedding` | Embedding-specific factors |
| `nn.MultiheadAttention` | Attention projection layers |
| `nn.RNN` | Recurrent layer support |

---

## Repository Layout

```text
sahabosekfac/
  README.md
  QUICKSTART.md
  requirements.txt
  sahabose_kfac/            # Optimizer package, importable from the repo root
    __init__.py             # Public exports: SahaboseKFAC, KFAC, SahaScheduler, ...
    optimizer.py            # Main SahaBose-KFAC optimizer
    kfac.py                 # Vanilla KFAC baseline
    operators.py            # Saha and Bose spectral operators
    layers.py               # Per-layer preconditioning logic
    utils.py                # SahaScheduler and factor utilities
    sahabose_coverage.py    # Layer coverage audit helper
    tests/                  # Optimizer unit tests
  scripts/                  # Training scripts, one per task
    image_captioning_blip.py
    image_captioning.py
    text_retrieval.py
    ag_news.py
    snli.py
    squad.py
    vqa.py
    utils.py                # Shared plotting, logging, and JSON helpers
  configs/                  # Per-experiment YAML configs
    image_captioning_blip.yaml
    image_captioning.yaml
    text_retrieval.yaml
    ag_news.yaml
    snli.yaml
    squad.yaml
    vqa.yaml
  optims/
    shampoo.py              # Baseline Shampoo implementation
```

---

## License

MIT -- see [LICENSE](LICENSE) for details.
