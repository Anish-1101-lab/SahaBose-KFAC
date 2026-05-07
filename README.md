# SahaBose-KFAC

<p align="center">
  <img src="assets/illustrative.gif" width="720" alt="Illustration of SahaBose-KFAC's (white) smoother convergence compared to KFAC, AdamW, and SGD oscillate across the loss landscape">
  <br>
  <em>SahaBose-KFAC (white) converges smoothly while KFAC, AdamW, and SGD oscillate across the loss landscape.</em>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10+-blue.svg" alt="Python 3.10+"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

**Code repository for the paper:** SahaBose-KFAC: Making KFAC Stable via Spectral Annealing and Curvature Condensation.

> *SahaBose-KFAC decouples stability from efficiency in second-order optimization: Saha controls spectral brittleness while Bose reduces curvature overhead and limits tail-noise amplification.*

---

## Table of Contents

- [Abstract](#abstract)
- [Methodology](#methodology-sahabose-kfac-operators)
- [Results](#results)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Supported Experiments](#supported-experiments)
- [Layer Support](#layer-support)
- [Repository Layout](#repository-layout)
- [License](#license)

---

## Abstract

Kronecker-Factored Approximate Curvature (KFAC) is a principled approximation to natural-gradient descent, but its use in modern deep networks is limited by two barriers: brittle stability from scalar global damping and high curvature-management cost from maintaining and inverting full-rank Kronecker factors. We introduce SahaBose-KFAC, a spectral KFAC extension that modifies only the factor-inversion step. It combines two complementary operators: (i) Saha spectral annealing replaces uniform damping with temperature-annealed, mode-wise spectral control in the Kronecker eigenbasis, suppressing unreliable directions early in training and relaxing this control as curvature estimates stabilize; and (ii) Bose curvature condensation ranks eigenmodes by stabilized Fisher contribution, concentrates computation on the smallest reliable head subspace, and routes the residual tail through a lightweight capped inverse. Together, Saha and Bose decouple stability from efficiency: Saha controls early spectral brittleness, while Bose limits persistent tail-noise amplification and reduces full-rank curvature effort. We evaluate SahaBose-KFAC on LLM benchmarks (SQuAD, SNLI, text classification) and VLM benchmarks (Flickr30k Captioning, VQA, Flickr30k retrieval), comparing against SGD, AdamW, Sophia, Shampoo, KFAC, E-KFAC, inverse-free KFAC, and low-rank KFAC/SKFAC. Across tasks, SahaBose-KFAC reduces divergence, broadens the stable hyperparameter region, and matches or improves downstream performance in most settings, making KFAC a more reliable optimization primitive for large-scale deep learning.

---


## Methodology: SahaBose-KFAC Operators

The factorization, training objective, and update structure are unchanged from KFAC:

$$P_{\ell,t}^{\text{SB}} = \hat{A}_{\ell,t}^{-1} \otimes \hat{G}_{\ell,t}^{-1}, \quad \Delta W_\ell = -\hat{G}_{\ell,t}^{-1}(\nabla_{W_\ell} \mathcal{L})\hat{A}_{\ell,t}^{-1}.$$

Only the spectral inversion routine changes: Saha controls how aggressively curvature is trusted early in training; Bose controls how much of the spectrum receives full curvature-aware inversion.

```text
C (raw factor) -> Saha -> C_tilde_t (anneal/flatten) -> Bose -> C_hat_t^-1 (tail cap + invert) -> P_l^SB
```

### The Failure Mode: Inverse-Spectrum Tail Amplification

Standard Tikhonov damping scales each mode by $(C + \lambda I)^{-1} = U\,\text{diag}((\sigma_i + \lambda)^{-1})\,U^\top$. Small eigenvalues — often the noisiest directions — receive the largest gain. Raising $\lambda$ suppresses the tail but collapses curvature structure in the dominant modes. SahaBose-KFAC fixes this by making gain mode-aware and training-time-aware.

### 1. Saha Spectral Annealing

<p align="center">
  <img src="assets/saha.png" width="760" alt="Saha spectral annealing stability intuition">
</p>

The Saha operator applies a time-dependent power map before inversion:

$$\tilde{\sigma}_i(t) = (\sigma_i + \varepsilon)^{\alpha_t}, \quad 0 < \alpha_t \leq 1,$$

with $\alpha_t$ annealing from $\alpha_\text{min}$ toward 1. Small early $\alpha_t$ flattens the spectrum, preventing brittle high-curvature modes from dominating; as $\alpha_t \to 1$, the operator recovers the native KFAC geometry. The condition-number effect is direct:

$$\kappa(\tilde{C}_t) = \frac{\tilde{\sigma}_1(t)}{\tilde{\sigma}_d(t)} \leq \left(\frac{\sigma_1 + \varepsilon}{\sigma_d + \varepsilon}\right)^{\alpha_t}.$$

### 2. Bose Curvature Condensation

<p align="center">
  <img src="assets/bose.png" width="760" alt="Bose curvature condensation efficiency intuition">
</p>

Bose measures where curvature mass is concentrated after Saha. Define normalized spectral mass

$$p_i = \frac{\tilde{\sigma}_i(t)}{\sum_j \tilde{\sigma}_j(t)}, \quad C_k = \sum_{i=1}^k p_i,$$

and choose the condensation rank

$$k^* = \min\{k : C_k \geq m\}, \quad m \in (0, 1].$$

Head modes ($i \leq k^*$) receive the full damped inverse; tail modes are capped through a conservative fallback:

$$w_i(t) = \begin{cases} (\tilde{\sigma}_i(t) + \lambda_t)^{-1} & i \leq k^*, \\ \lambda_{\text{tail}}^{-1} & i > k^*, \end{cases}$$

$$\hat{C}_t^{-1} = U\,\text{diag}(w(t))\,U^\top.$$

The head retains full curvature detail; the tail contributes bounded, stable corrections — reducing active spectral work without discarding any eigendirection. In the Flickr30k captioning experiments this preserved KFAC-level BLEU while reducing the mean active eigensubspace from 663 modes to 436.



---

## Results

### Table 1: LLM results and ablations

We test our optimizer on text classification (AG), natural-language inference (SNLI), and question answering (SQuAD)

| Optimizer | AG Acc. ↑ | AG Eval ↓ | κAG ↓ | SNLI Acc. ↑ | SNLI Eval ↓ | k*SNLI ↓ | SQuAD F1 ↑ | SQuAD Eval ↓ | k*SQuAD ↓ | Div. ↓ |
|-----------|----------:|----------:|------:|------------:|------------:|---------:|-----------:|-------------:|----------:|-------:|
| AdamW | 95.42 | 0.176 | N/A | 91.84 | 0.263 | N/A | 88.7 | 1.42 | N/A | 0.7% |
| SGD | 93.18 | 0.248 | N/A | 89.76 | 0.335 | N/A | 85.4 | 1.71 | N/A | 3.8% |
| Sophia | 95.31 | 0.181 | N/A | 91.63 | 0.271 | N/A | 88.1 | 1.48 | N/A | 1.4% |
| Shampoo | 95.55 | 0.174 | 892 | 91.72 | 0.269 | 9120 | 88.3 | 1.47 | 18540 | 3.2% |
| Vanilla KFAC | 94.71 | 0.213 | 3860 | 91.95 | 0.254 | 3420 | 88.4 | 1.46 | 1120 | 12.8% |
| E-KFAC | 95.08 | 0.194 | 2185 | 92.05 | 0.249 | 3165 | 88.5 | 1.45 | 1055 | 8.6% |
| Inverse-free KFAC | 95.02 | 0.199 | 2410 | 91.98 | 0.252 | 3285 | 88.3 | 1.47 | 1090 | 7.4% |
| Low-rank KFAC / SKFAC | 95.10 | 0.192 | 2050 | 91.89 | 0.257 | 2140 | 88.0 | 1.50 | 760 | 6.6% |
| Saha-only | 95.48 | 0.179 | 1285 | 92.16 | 0.244 | 3025 | 88.5 | 1.45 | 1038 | 4.1% |
| Bose-only | 95.36 | 0.185 | 1710 | 92.12 | 0.246 | 1565 | 88.4 | 1.46 | 715 | 3.6% |
| **Full SahaBose-KFAC** | **95.67** | **0.178** | **980** | **92.31** | **0.239** | **1240** | **88.6** | **1.44** | **690** | **1.9%** |

Notes. N/A marks diagnostics not defined for non-curvature baselines. Curvature diagnostics are layer/time averages. Div. is the fraction of runs with spikes, numerical failure, or early termination.

### Table 2: VLM results and ablations

We summarize image captioning, text-image retrieval, and visual question answering under a matched optimizer protocol. The upper block compares first-order, matrix-adaptive, and KFAC-family baselines; the lower block isolates the proposed Saha and Bose operators. Full SahaBose-KFAC preserves competitive task performance while reducing unstable curvature use through lower condition number, smaller condensation rank, and fewer divergent runs.

| Optimizer | Cap. B4 ↑ | Cap. B1 ↑ | k*Cap. ↓ | Ret. R@1 ↑ | Ret. R@10 ↑ | κRet. ↓ | VQA Acc. ↑ | VQA Eval ↓ | k*VQA ↓ | Div. ↓ |
|-----------|----------:|----------:|---------:|-----------:|------------:|--------:|-----------:|-----------:|--------:|-------:|
| AdamW | 30.8 | 74.1 | N/A | 78.6 | 94.7 | N/A | 71.8 | 2.218 | N/A | 0.9% |
| SGD | 27.4 | 68.2 | N/A | 71.4 | 90.8 | N/A | 68.9 | 2.642 | N/A | 4.4% |
| Sophia | 31.0 | 74.5 | N/A | 78.1 | 94.2 | N/A | 71.6 | 2.251 | N/A | 1.8% |
| Shampoo | 31.3 | 75.0 | 3186.40 | 79.3 | 95.1 | 742.35 | 72.0 | 2.238 | 6124.80 | 4.7% |
| Vanilla KFAC | 31.7 | 75.8 | 663.00 | 77.3 | 93.8 | 1658.20 | 72.1 | 2.231 | 1418.64 | 13.1% |
| E-KFAC | 31.9 | 76.0 | 618.72 | 77.8 | 94.0 | 1294.75 | 72.2 | 2.226 | 1362.47 | 8.8% |
| Inverse-free KFAC | 31.8 | 75.7 | 641.30 | 77.6 | 93.9 | 1418.62 | 72.0 | 2.235 | 1397.22 | 7.9% |
| Low-rank KFAC / SKFAC | 31.5 | 75.3 | 502.18 | 77.1 | 93.5 | 1175.48 | 71.7 | 2.247 | 1016.54 | 7.2% |
| Saha-only | 32.0 | 76.1 | 604.45 | 78.2 | 94.4 | 918.36 | 72.4 | 2.224 | 1326.73 | 4.5% |
| Bose-only | 31.9 | 76.0 | 452.37 | 78.0 | 94.3 | 1136.70 | 72.3 | 2.229 | 1034.81 | 3.9% |
| **Full SahaBose-KFAC** | **32.2** | **76.4** | **436.00** | **78.4** | **94.6** | **846.92** | **72.6** | **2.221** | **992.65** | **2.3%** |

Notes. N/A marks diagnostics not defined for non-curvature baselines. Captioning: Flickr30k BLEU-4/BLEU-1; retrieval: T2I R@1/R@10; VQA: accuracy/eval loss. Curvature diagnostics are layer/time averages. Div. is the fraction of runs with spikes, numerical failure, or early termination.

---

## Installation

### Install

```bash
git clone <repository-url>
cd <repo-directory>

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
    update_freq=50,     # refresh Kronecker factors every 50 steps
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
# Text classification for AG News
python scripts/ag_news.py --config configs/ag_news.yaml

# Natural language inference using SNLI
python scripts/snli.py --config configs/snli.yaml

# QnA with SQuAD
python scripts/squad.py --config configs/squad.yaml

# Image captioning
python scripts/image_captioning.py --config configs/image_captioning.yaml

# BLIP captioning variant
python scripts/image_captioning.py --config configs/image_captioning_blip.yaml

# Text retrieval
python scripts/text_retrieval.py --config configs/text_retrieval.yaml

# Visual QnA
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
| Image captioning | BLIP | Flickr30k | `scripts/image_captioning.py` | `configs/image_captioning.yaml` / `configs/image_captioning_blip.yaml` |
| Image-text retrieval | SigLIP | Flickr30k | `scripts/text_retrieval.py` | `configs/text_retrieval.yaml` |
| Text classification | Gemma-2-9b + LoRA | AG News | `scripts/ag_news.py` | `configs/ag_news.yaml` |
| Natural language inference | Gemma-2-9b + LoRA | SNLI | `scripts/snli.py` | `configs/snli.yaml` |
| Reading comprehension | Gemma-2-9b + LoRA | SQuAD | `scripts/squad.py` | `configs/squad.yaml` |
| Visual question answering | PaliGemma + LoRA | VQAv2 | `scripts/vqa.py` | `configs/vqa.yaml` |

---

## Config Conventions

- `null` or `none` in sample-limit fields means use the full dataset or split.
- `use_wandb: false` keeps runs local; set it to `true` and choose a `wandb_project` only if you want logging.
- Benchmark configs now follow the same general schema across tasks: optimizer lists, output directory, seed, optional W&B settings, and per-optimizer hyperparameters.

## Layer Support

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
  configs/                  # Per-experiment YAML configs
  optims/
    shampoo.py              # Baseline Shampoo implementation
```

---

## License

MIT — see [LICENSE](LICENSE) for details.
