# SahaBose-KFAC

[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Spectral Stabilization and Curvature Condensation for Kronecker-Factored Approximate Curvature**

> *SahaBose-KFAC decouples stability from efficiency in second-order optimization: Saha controls spectral brittleness while Bose reduces curvature overhead and limits tail-noise amplification.*

[Paper](#citation) | [Quick Start](QUICKSTART.md) | [Optimizer](src/saber-optim/)

---

## Table of Contents

- [Abstract](#abstract)
- [Methodology](#methodology-sahabose-kfac-operators)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Supported Experiments](#supported-experiments)
- [Layer Support](#layer-support)
- [Repository Layout](#repository-layout)
- [Reproducibility](#reproducibility)
- [Citation](#citation)
- [License](#license)

---

## Abstract

Kronecker-Factored Approximate Curvature (KFAC) is a principled approximation to natural-gradient descent, yet its practical adoption in modern deep networks remains limited by two persistent barriers: instability and brittle tuning induced by scalar, globally chosen damping, and high curvature-management overhead from maintaining and inverting full-rank Kronecker factors. We introduce **SahaBose-KFAC**, a principled extension of KFAC that improves the stability of second-order preconditioning through two complementary spectral operators inspired by principles drawn from the work of physicists Meghnad Saha and Satyendranath Bose.

Specifically, **(i) Saha spectral annealing** replaces uniform damping with temperature-annealed, mode-wise damping in the Kronecker eigenbasis, selectively suppressing high-curvature and poorly estimated directions during early, unstable phases of training and relaxing this control as curvature estimates stabilize. **(ii) Bose curvature condensation** ranks eigenmodes by stabilized Fisher contribution and concentrates computation onto the smallest adaptive eigensubspace capturing most of the useful curvature signal, while routing the residual spectral tail through a lightweight fallback with bounded inverse gain.

Together, these operators decouple stability from efficiency: Saha controls spectral brittleness, while Bose reduces overhead and limits tail-noise amplification. We evaluate SahaBose-KFAC across benchmarks spanning LLMs (SQuAD, SNLI, and text classification), VLMs (Flickr30k Captioning, VQA, and Flickr30k retrieval), and VLAs (RTX, SayCan, and Habitat Rearrangement). Across these diverse settings, SahaBose-KFAC consistently outperforms a representative set of strong baselines — SGD, AdamW, Shampoo, and KFAC — delivering lower divergence, a broader stable hyperparameter region, and stronger downstream performance, making KFAC substantially more reliable and practical for large-scale deep learning.

---

## Methodology: SahaBose-KFAC Operators

SahaBose-KFAC does not change the KFAC factorization, the objective, or the outer optimizer. It modifies only the spectral behavior of the factor inverses at refresh time. The layer preconditioner retains the standard Kronecker form

$$P_{\ell,t}^{\text{SB}} = \hat{A}_{\ell,t}^{-1} \otimes \hat{G}_{\ell,t}^{-1}, \quad \Delta W_\ell = -\hat{G}_{\ell,t}^{-1}(\nabla_{W_\ell} \mathcal{L})\hat{A}_{\ell,t}^{-1},$$

but the inverses $\hat{A}^{-1}$ and $\hat{G}^{-1}$ are produced by the two operators below rather than by naive Tikhonov damping.

```
C (raw factor) → Saha → C̃_t (anneal/flatten) → Bose → Ĉ_t⁻¹ (tail cap + invert) → P_ℓ^SB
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

A raw spectrum with $\kappa \approx 4.3 \times 10^4$ can be reduced to $\kappa \approx 25$ with $\alpha_t = 0.30$. Crucially, Saha does not discard directions — it only changes how aggressively their curvature is trusted at a given step. As training proceeds and factor estimates stabilize, $\alpha_t \to 1$ recovers the native KFAC geometry.

### 2. Bose Curvature Condensation

Even after early instability subsides, KFAC factors remain structurally heavy-tailed: a small head captures most curvature mass while a long tail contains weak or noisy modes.

**Condensation rank.** Define normalized spectral mass $p_i = \tilde{\sigma}_i(t) / \sum_j \tilde{\sigma}_j(t)$ and cumulative sum $C_k = \sum_{i=1}^k p_i$. Given a target mass fraction $m \in (0, 1]$, the condensation rank is $k^* = \min\{k : C_k \geq m\}$.

**Head-and-tail inverse weights.**

$$w_i(t) = \begin{cases} (\tilde{\sigma}_i(t) + \lambda_t)^{-1} & i \leq k^*, \\ \lambda_{\text{tail}}^{-1} & i > k^*, \end{cases}$$

yielding $\hat{C}_t^{-1} = U\,\text{diag}(w(t))\,U^\top$ with the hard guarantee $w_i(t) \leq \lambda_{\text{tail}}^{-1}$ for all tail modes.

Bose is not truncated SVD — tail directions are not discarded. It is also not global over-damping — the head inverse is unchanged. It is a selective cap: full-rank spectral effort is concentrated where it carries reliable curvature signal, while the noisy tail is routed through a safe, bounded fallback.

### Full Algorithm

**Algorithm: SahaBose-KFAC — Per-Factor Inverse (at each eigensolve refresh)**

```
Input: factor C, annealing exponent α_t, mass target m, damping λ_t, tail floor λ_tail, stabilizer ε > 0

1. Eigendecompose:   C = U diag(σ) U⊤   with σ₁ ≥ ··· ≥ σ_d ≥ 0
2. Saha annealing:   σ̃ᵢ(t) ← (σᵢ + ε)^(α_t)
3. Bose rank:        normalize pᵢ = σ̃ᵢ(t) / Σⱼ σ̃ⱼ(t),  k* = min{k : Σᵢ₌₁ᵏ pᵢ ≥ m}
4. Bose weights:     wᵢ(t) = (σ̃ᵢ(t) + λ_t)⁻¹   for i ≤ k*
                     wᵢ(t) = λ_tail⁻¹             for i > k*
5. Return:           Ĉ_t⁻¹ = U diag(w(t)) U⊤
```

**Complexity note.** Relative to standard KFAC, only the spectral inversion routine changes. With a partial eigensolve (top-$k^*$ head plus a constant-cost tail rule), the dominant cost becomes the head solve — substantially cheaper when $k^* \ll d$.

---

## Installation

### Requirements

- Python 3.10+
- PyTorch 2.0+
- CUDA-capable GPU (recommended)

### Install

```bash
# Clone the repository
git clone https://github.com/Rishik00/SABER-KFAC.git
cd SABER-KFAC

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\Activate.ps1    # Windows PowerShell

pip install -r requirements.txt
```

Optional extras:

```bash
pip install sacrebleu       # BLEU scoring for captioning
pip install qwen-vl-utils   # Qwen2-VL utilities
```

### Key dependencies

| Package | Purpose |
|---------|---------|
| `torch>=2.0` | Deep learning framework |
| `transformers` | Model APIs (BLIP, SigLIP, Qwen2-VL, PaliGemma) |
| `datasets` | HuggingFace dataset loading |
| `peft` | LoRA adapter integration |

---

## Quick Start

### 1. Use the optimizer in your code

```python
import sys
sys.path.insert(0, "path/to/SABER-KFAC/src")

from saber_optim_loader import load_saber_kfac

SaberKFAC = load_saber_kfac()
optimizer = SaberKFAC(model, lr=1e-3, update_freq=10)

# Standard training loop
for batch in dataloader:
    loss = model(batch)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

The loader is required because the canonical implementation lives at `src/saber-optim/saber-kfac.py` — the hyphen in the filename prevents a direct import.

### 2. Run a supported experiment

```bash
# Flickr30k captioning with BLIP
python src/image_captioning_blip.py

# Flickr30k captioning with Qwen2-VL
python src/image_captioning_qwen.py

# COCO captioning with PaliGemma + LoRA
python src/coco_image_captioning.py

# Flickr30k image-text retrieval with SigLIP
python src/train_text_retrieval_siglip.py
```

### 3. Run the optimizer test suite

```bash
pytest src/saber-optim/tests -v
pytest src/saber-optim/tests/test_saber_kfac.py -v
```

See [QUICKSTART.md](QUICKSTART.md) for a more detailed walkthrough including key hyperparameters and experiment configuration.

---

## Supported Experiments

| Task | Model | Dataset | Script | Status |
|------|-------|---------|--------|--------|
| Image captioning | BLIP | Flickr30k | `src/image_captioning_blip.py` | Supported |
| Image captioning | Qwen2-VL | Flickr30k | `src/image_captioning_qwen.py` | Supported |
| Image captioning | PaliGemma + LoRA | COCO 2014 | `src/coco_image_captioning.py` | Supported |
| Image-text retrieval | SigLIP | Flickr30k | `src/train_text_retrieval_siglip.py` | Supported |
| NLI / text classification / QA | Gemma + LoRA | SNLI, AG News, SQuAD | `src/anish/*.py` | Supported |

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
SABER-KFAC/
  README.md
  QUICKSTART.md
  requirements.txt
  src/
    saber-optim/
      saber-kfac.py              # Main SahaBose-KFAC optimizer
      operators.py               # Saha and Bose spectral operators
      layers.py                  # Per-layer preconditioning logic
      utils.py                   # Factor extraction and scheduler utilities
      tests/                     # Optimizer unit tests
    optims/
      ekfac.py                   # Baseline EKFAC implementation
      shampoo.py                 # Baseline Shampoo implementation
    saber_optim_loader.py        # Public loader for saber-kfac.py
    saber_coverage.py            # Layer coverage audit helper
    run_utils.py                 # Run directory, logging, and output helpers
    train_script_utils.py        # Shared training-script utilities
    image_captioning_blip.py
    image_captioning_qwen.py
    coco_image_captioning.py
    train_text_retrieval_siglip.py
    anish/
      ag_news.py
      snli.py
      squad.py
      plot_utils.py
```

### Core Optimizer Path

The canonical implementation lives at [`src/saber-optim/saber-kfac.py`](src/saber-optim/saber-kfac.py). Because the filename contains a hyphen, the public interface is [`src/saber_optim_loader.py`](src/saber_optim_loader.py), which exposes `load_saber_kfac()`. Always use the loader when integrating SABER into external code.

---

## Reproducibility

### Environment

- Python 3.10+ recommended
- PyTorch, Transformers, Datasets, and PEFT required for all maintained training scripts
- `requirements.txt` captures the baseline environment

### Reproducing a run

For research-grade reruns, record:

| Parameter | Where to find it |
|-----------|-----------------|
| Script used | Filename + git commit |
| Model identifier | Script-local `MODEL_NAME` or equivalent |
| Dataset split / subset size | Script-local config |
| Optimizer name and hyperparameters | Script-local config |
| `update_freq` | Optimizer constructor |
| `max_full_factor_dim` | Optimizer constructor |
| Random seed | Script-local config |
| Hardware | GPU model and count |

A reproducible run should also preserve: the generated metrics JSON, any produced plots, and checkpoints saved by the script. The current scripts are not normalized behind a single configuration system, so exact reproduction still depends on preserving script-local settings.

---

## Citation

If you use SahaBose-KFAC in academic work, please cite the paper and include the repository commit used for your experiments.

```bibtex
@misc{saberkfac2025,
  title     = {SahaBose-KFAC: Spectral Stabilization and Curvature Condensation for Kronecker-Factored Approximate Curvature},
  author    = {<Author(s)>},
  year      = {2025},
  eprint    = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url       = {https://arxiv.org/abs/XXXX.XXXXX},
}
```

---

## License

MIT — see [LICENSE](LICENSE) for details.
