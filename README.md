# SABER-KFAC

Second-order optimizer research codebase. Benchmarks SABER-KFAC (Saha-Bose spectral shaping applied to K-FAC) against EKFAC, Shampoo, K-FAC, and AdamW on multimodal captioning and retrieval tasks.

## Quick Start

```bash
# Install
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\Activate.ps1       # Windows PowerShell
pip install -r requirements.txt

# Run image captioning (downloads Flickr30k + BLIP on first run)
python src/image_captioning_blip.py

# Run the test suite
pytest src/saber-optim/tests -v
```

## Experiments

Config knobs (batch size, learning rates, dataset size) are hardcoded near the top of each script — edit them directly before running.

| Task | Model | Dataset | Optimizers | Script |
|------|-------|---------|------------|--------|
| Image captioning | BLIP | Flickr30k | AdamW · KFAC · Shampoo · SABER | `src/image_captioning_blip.py` |
| Image captioning | Qwen2-VL-2B | Flickr30k | AdamW · KFAC · Shampoo · SABER | `src/image_captioning_qwen.py` |
| Image captioning | PaliGemma-3B + LoRA | COCO 2014 | AdamW · EKFAC · Shampoo · SABER | `src/coco_image_captioning.py` |
| Image-text retrieval | SigLIP | Flickr30k | AdamW · EKFAC · Shampoo · SABER | `src/train_text_retrieval_siglip.py` |
| LM pre-training (fixed budget) | GPT | custom corpus | AdamW · SABER | `src/lm_pretrain_compare/train_fixed_budget.py` |

### Run Commands

```bash
# BLIP image captioning on Flickr30k
python src/image_captioning_blip.py

# Qwen2-VL image captioning on Flickr30k  (requires qwen-vl-utils)
python src/image_captioning_qwen.py

# PaliGemma COCO captioning  (requires HF auth, see below)
python src/coco_image_captioning.py

# SigLIP image-text retrieval on Flickr30k
python src/train_text_retrieval_siglip.py
```

## Using SABER-KFAC in Your Own Code

```python
import sys
sys.path.insert(0, "path/to/SABER-KFAC/src")

from saber_optim_loader import load_saber_kfac
SaberKFAC = load_saber_kfac()

model = YourModel()
optimizer = SaberKFAC(model, lr=1e-3, update_freq=10)

for batch in loader:
    optimizer.zero_grad()
    loss = criterion(model(batch["x"]), batch["y"])
    loss.backward()
    optimizer.step()
```

The loader uses `importlib.util` because the implementation file is named `saber-kfac.py` (hyphen prevents a standard import statement). The `SaberKFAC` class is the stable public API.

## Repository Layout

```
SABER-KFAC/
  src/
    saber-optim/              # SABER-KFAC optimizer implementation
      saber-kfac.py           #   SaberKFAC class (main optimizer)
      layers.py               #   per-layer gradient preconditioning
      operators.py            #   SAHA / BOSE spectral operators
      utils.py                #   KFACUtils, SahaScheduler
      tests/                  #   pytest unit tests
    optims/                   # Baseline optimizers: EKFAC, Shampoo
    saber_optim_loader.py     # importlib loader for saber-kfac.py
    image_captioning_blip.py
    image_captioning_qwen.py
    coco_image_captioning.py
    train_text_retrieval_siglip.py
    lm_pretrain_compare/      # Fixed-budget LM pre-training scripts
    run_utils.py              # Shared run directory / logging utilities
    train_script_utils.py     # Shared training helpers
    saber_coverage.py         # Audits which layers SABER preconditions
    profiler_toolbox.py       # Optional PyTorch profiler integration
    anish/                    # Research sandbox (see anish/README.md)
    results/                  # Auto-created run artifacts (gitignored)
  requirements.txt
  README.md
```

## Install

**Python venv:**

```bash
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\Activate.ps1       # Windows PowerShell
pip install -r requirements.txt
```

**uv (faster):**

```bash
pip install uv && uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

**Optional extras:**

```bash
pip install sacrebleu      # BLEU evaluation in captioning scripts
pip install qwen-vl-utils  # required for image_captioning_qwen.py
```

## Gated Models

`src/coco_image_captioning.py` uses `google/paligemma-3b-mix-224`, which requires HuggingFace access:

1. Accept the model license on HuggingFace.
2. Log in locally: `huggingface-cli login`

## Outputs

Each script writes to a timestamped directory (gitignored):

```
src/results/<run_name>/<YYYYMMDD_HHMMSS>/
  metrics.json
  <task>.png          # training loss + eval metric plots
  profiler/           # optional profiler artifacts
```

## Tests

```bash
pytest src/saber-optim/tests          # all unit tests
pytest src/saber-optim/tests/test_saber_kfac.py   # optimizer only
```

## Troubleshooting

**Out of memory** — lower `BATCH_SIZE`, `MAX_TRAIN_SAMPLES`, or `MAX_LENGTH` in the script's config block near the top of each file.

**ImportError on Shampoo / EKFAC** — run scripts from the repository root with `PYTHONPATH=src`, or use the run commands above which set the path implicitly.

**PaliGemma 401/403** — run `huggingface-cli login` and confirm you accepted the model license.

**BLEU skipped** — install `sacrebleu`: `pip install sacrebleu`.

**Slow first run** — model weights and datasets are downloaded and cached on first run; subsequent runs are fast.

## License

MIT
