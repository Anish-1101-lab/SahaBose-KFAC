# SahaBose-KFAC

Research code for **SahaBose-KFAC**, a Kronecker-factored second-order optimizer designed to make K-FAC more stable and more practical in modern deep networks. This repository centers on the optimizer implementation, multimodal captioning and retrieval experiments, and a small set of reproducible training entrypoints.

## Abstract

Kronecker-Factored Approximate Curvature (KFAC) is a principled approximation to natural-gradient descent, yet its practical adoption in modern deep networks remains limited by two persistent barriers: instability and brittle tuning induced by scalar, globally chosen damping, and high curvature-management overhead from maintaining and inverting full-rank Kronecker factors.

SahaBose-KFAC extends KFAC with two complementary spectral operators inspired by principles associated with Meghnad Saha and Satyendranath Bose:

- **Saha spectral annealing** replaces uniform damping with temperature-annealed, mode-wise damping in the Kronecker eigenbasis. This suppresses unstable or poorly estimated directions early in training and relaxes that control as curvature estimates stabilize.
- **Bose curvature condensation** ranks eigenmodes by stabilized Fisher contribution and concentrates computation on the smallest adaptive subspace that captures most of the useful curvature signal, while routing the remaining spectral tail through a bounded fallback.

Together, these operators decouple stability from efficiency: Saha reduces spectral brittleness, while Bose reduces curvature overhead and limits tail-noise amplification. The repository includes the optimizer implementation, experiment scripts, and result/checkpoint plumbing used to reproduce multimodal and language-model experiments.

## What This Repository Supports

This repository should be read as three layers:

- **Core optimizer**: the maintained SahaBose-KFAC implementation under [src/saber-optim](C:/Users/user/Desktop/SABER-KFAC/src/saber-optim)
- **Supported experiments**: the multimodal scripts under [src](C:/Users/user/Desktop/SABER-KFAC/src) for captioning and retrieval
- **Research sandbox**: [src/anish](C:/Users/user/Desktop/SABER-KFAC/src/anish), kept for exploratory work but not treated as the main supported surface

The main supported focus is:

- Flickr30k image captioning
- Flickr30k image-text retrieval
- COCO captioning
- SABER-KFAC core unit tests

## Quick Start

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Optional extras:

```bash
pip install sacrebleu
pip install qwen-vl-utils
```

### 2. Run a supported experiment

```bash
# Flickr30k captioning with BLIP
python src/image_captioning_blip.py

# Flickr30k captioning with Qwen2-VL
python src/image_captioning_qwen.py

# Flickr30k retrieval with SigLIP
python src/train_text_retrieval_siglip.py
```

### 3. Run optimizer tests

```bash
pytest src/saber-optim/tests -v
```

## Supported Experiments

The repository contains many historical scripts, but the supported experiment surface for cleanup and documentation is intentionally narrow.

| Task | Model family | Dataset | Script | Status |
|------|--------------|---------|--------|--------|
| Image captioning | BLIP | Flickr30k | `src/image_captioning_blip.py` | Supported |
| Image captioning | Qwen2-VL | Flickr30k | `src/image_captioning_qwen.py` | Supported |
| Image captioning | PaliGemma + LoRA | COCO 2014 | `src/coco_image_captioning.py` | Supported |
| Image-text retrieval | SigLIP | Flickr30k | `src/train_text_retrieval_siglip.py` | Supported |
| Optimizer research sandbox | Gemma / task-specific LoRA | AG News, SNLI, SQuAD | `src/anish/*.py` | Experimental |

Notes:

- Most script hyperparameters are defined near the top of each file rather than exposed through a uniform CLI.
- Some older training scripts in `src/` are historical and should not be treated as part of the cleaned, supported surface.

## Repository Layout

```text
SABER-KFAC/
  README.md
  requirements.txt
  src/
    saber-optim/
      saber-kfac.py         # Main SahaBose-KFAC optimizer
      operators.py          # SAHA and BOSE spectral operators
      layers.py             # Per-layer preconditioning logic
      utils.py              # Factor extraction and scheduler utilities
      tests/                # Optimizer unit tests
    optims/
      ekfac.py              # Baseline EKFAC implementation
      shampoo.py            # Baseline Shampoo implementation
    saber_optim_loader.py   # Stable loader for saber-kfac.py
    saber_coverage.py       # Layer coverage audit helper
    run_utils.py            # Run directory, logging, and output helpers
    train_script_utils.py   # Shared training-script utilities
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

The canonical SABER implementation currently lives in [src/saber-optim/saber-kfac.py](C:/Users/user/Desktop/SABER-KFAC/src/saber-optim/saber-kfac.py). Because the filename contains a hyphen, the public loader is [src/saber_optim_loader.py](C:/Users/user/Desktop/SABER-KFAC/src/saber_optim_loader.py), which exposes `load_saber_kfac()`.

Use that loader when integrating SABER into other code:

```python
import sys
sys.path.insert(0, "path/to/SABER-KFAC/src")

from saber_optim_loader import load_saber_kfac

SaberKFAC = load_saber_kfac()
optimizer = SaberKFAC(model, lr=1e-3, update_freq=10)
```

## Reproducibility

### Environment

- Python 3.10+ is recommended
- PyTorch, Transformers, Datasets, and PEFT are required for the maintained training scripts
- `requirements.txt` contains the baseline environment used by this repository

### Outputs

Training scripts write outputs to timestamped run directories, typically under `src/results/`:

```text
src/results/<run_name>/<timestamp>/
  *.json
  *.png
  console.log
  profiler/
```

In practice, a reproducible run should preserve:

- the exact script used
- the modified hyperparameters, if any
- the generated metrics JSON
- the produced plots
- any checkpoints saved by the script

### Reproduction Discipline

For research-grade reruns, record:

- model identifier
- dataset split or subset size
- optimizer name and hyperparameters
- `update_freq`
- `max_full_factor_dim`
- random seed
- hardware used

The current scripts are not yet normalized behind a single configuration system, so exact reproduction still depends on preserving script-local settings.

## Optimizer Overview

SahaBose-KFAC keeps the K-FAC structure but changes how curvature is regularized and compressed.

### Saha Spectral Annealing

- operates in the Kronecker eigenbasis
- replaces uniform scalar damping with mode-wise damping
- is intended to suppress unstable high-curvature directions early
- relaxes toward less restrictive behavior later in training

### Bose Curvature Condensation

- ranks eigendirections by stabilized Fisher contribution
- keeps only the smallest useful curvature subspace needed to explain most of the signal
- routes the spectral tail through a bounded fallback path
- reduces full-factor overhead without discarding second-order structure entirely

## Layer Support

The optimizer code currently includes paths for:

- `nn.Linear`
- `nn.Conv2d`
- `nn.LayerNorm`
- `nn.Embedding`
- `nn.MultiheadAttention`
- `nn.RNN`

The most reliable and best-tested paths are the common feedforward ones:

- linear
- conv2d
- layernorm
- embedding

## Known Limitations

This section is intentionally explicit. The repository is research code, not a polished library.

- The canonical optimizer implementation is not yet packaged as a normal importable Python module; it is loaded through [src/saber_optim_loader.py](C:/Users/user/Desktop/SABER-KFAC/src/saber_optim_loader.py).
- `src/anish` is exploratory and may diverge from the maintained optimizer path.
- Some historical scripts outside the supported surface still contain stale import assumptions and should be treated as archive-quality, not mainline-quality.
- MultiheadAttention support exists, but its coverage and behavior should be treated as partial rather than fully generalized.
- Script configuration is still mostly file-local and not centralized through one CLI or config schema.
- Large experiments depend on Hugging Face model access, dataset downloads, and sufficient GPU memory; the repository does not hide those infrastructure assumptions.

## Gated and Large Models

Some supported experiments require external model access:

- `src/coco_image_captioning.py` uses `google/paligemma-3b-mix-224`
- `src/image_captioning_qwen.py` requires the Qwen2-VL stack

Before running gated models:

1. Accept the model license on Hugging Face.
2. Log in locally with `huggingface-cli login`.
3. Verify that the required processor and tokenizer packages are installed.

## Testing

Primary test surface:

```bash
pytest src/saber-optim/tests
pytest src/saber-optim/tests/test_saber_kfac.py
```

The optimizer unit tests are the maintained verification layer. Experiment scripts should still be treated as research entrypoints and validated with targeted smoke runs.

## Research Sandbox

[src/anish](C:/Users/user/Desktop/SABER-KFAC/src/anish) is intentionally kept in the repository because it contains useful downstream experiments and embedded optimizer variants. It should not be read as the canonical implementation or the cleanest entrypoint for new work.

Use it when you want:

- task-specific Gemma LoRA experiments
- quick local hypothesis testing
- comparisons against embedded optimizer variants

Do not use it as the source of truth for packaging, API shape, or maintained docs.

## Citation

If you use this repository in academic work, cite the corresponding SahaBose-KFAC paper and include the repository commit used for your experiments.

## License

MIT
