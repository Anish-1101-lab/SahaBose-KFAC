# SABER-KFAC

Second-order optimizer research codebase. Benchmarks SABER-KFAC (Saha-Annealed Block-diagonal Eigendecomposed Reconstruction) against K-FAC, Shampoo, AdamW, and SGD across a range of vision, language, and multimodal tasks.

## Quick Start

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt

# 2. Run the fastest experiment (CPU, small dataset, ~1 min)
python src/train_mnist.py

# 3. Run a controlled comparison (CIFAR-10, pick optimizer)
python src/train_cifar.py --optimizer SABER-Standard --epochs 5
```

## Experiments

All commands run from repository root. Config knobs (batch size, learning rates, dataset size) are hardcoded near the top of each script — edit them directly before running.

| # | Task | Model | Dataset | Optimizers | Script |
|---|------|-------|---------|------------|--------|
| 1 | Image classification | Small CNN | MNIST | SABER | `src/train_mnist.py` |
| 2 | Image classification | ResNet-20 | CIFAR-10 | SGD · Adam · Shampoo · EKFAC · SABER | `src/train_cifar.py` |
| 3 | Sequence memory | RNN | Synthetic | SGD · Adam · KFAC · SABER-KFAC | `src/train_rnns.py` |
| 4 | LM pre-training | GPT | FineWeb-Edu | AdamW · KFAC · SABER | `src/train_transformer.py` |
| 5 | Text classification | BERT / RoBERTa + LoRA | SST-2 | AdamW · SABER | `src/train_text_classification.py` |
| 6 | Text classification | LLaMA-3.2 | SST-2 | AdamW · SABER | `src/train_text_classification_llama.py` |
| 7 | NLI | LLaMA-3.2 + LoRA | SNLI | AdamW · SABER | `src/train_nli.py` |
| 8 | Reading comprehension | LLaMA-3.2 | SQuAD | AdamW · SABER | `src/train_qa_model.py` |
| 9 | VQA | ViLT | VQAv2 | AdamW · SABER | `src/train_vqa_model.py` |
| 10 | Image captioning | BLIP | Flickr30k | AdamW · KFAC · Shampoo · SABER | `src/image_captioning_blip.py` |
| 11 | Image captioning | Qwen2-VL-2B | Flickr30k | AdamW · KFAC · Shampoo · SABER | `src/image_captioning_qwen.py` |
| 12 | Image-text retrieval | SigLIP | Flickr30k | AdamW · SABER | `src/train_text_retrieval_siglip.py` |
| 13 | Image captioning | PaliGemma-3B + LoRA | COCO 2014 | AdamW · SABER | `src/coco_image_captioning.py` |

### Run Commands

```bash
# MNIST (CPU, fixed SABER config, ~1 min)
python src/train_mnist.py

# CIFAR-10 (--optimizer: SGD | Adam | Shampoo | EKFAC | SABER-Standard)
python src/train_cifar.py --optimizer SABER-Standard --epochs 5 --batch-size 64

# RNN copy-memory (--optimizer: SGD | Adam | KFAC | SABER-KFAC)
python src/train_rnns.py --optimizer SABER-KFAC --epochs 5 --steps-per-epoch 100

# GPT on FineWeb (--optimizer: adamw | kfac | saber)
python src/train_transformer.py --optimizer saber --max-steps 500 --batch-size 8 --device cuda

# BERT/RoBERTa SST-2  (config hardcoded; edit OPTIMIZERS_TO_RUN in the file)
python src/train_text_classification.py

# LLaMA SST-2  (requires HF auth, see below)
python src/train_text_classification_llama.py

# LLaMA NLI / SQuAD
python src/train_nli.py
python src/train_qa_model.py

# ViLT VQA  (first run downloads large COCO images)
python src/train_vqa_model.py

# BLIP image captioning on Flickr30k
python src/image_captioning_blip.py

# Qwen2-VL image captioning on Flickr30k
python src/image_captioning_qwen.py

# SigLIP image-text retrieval on Flickr30k
python src/train_text_retrieval_siglip.py

# PaliGemma COCO captioning  (requires HF auth)
python src/coco_image_captioning.py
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
pip install sacrebleu    # BLEU evaluation in captioning scripts
pip install qwen-vl-utils  # required for image_captioning_qwen.py
```

## Gated Models (LLaMA, PaliGemma)

Scripts 6–8 and 13 use access-gated HuggingFace models:

- `meta-llama/Llama-3.2-1B` / `3B` / `1B-Instruct`
- `google/paligemma-3b-mix-224`

1. Accept the model license on HuggingFace.
2. Log in locally:

```bash
huggingface-cli login
```

## Outputs

Each script writes to a timestamped directory:

```
src/results/<run_name>/<YYYYMMDD_HHMMSS>/
  metrics.json
  <task>.png          # training loss + eval metric plots
  model.pt            # optional checkpoint
  profiler/           # optional, see below
```

## Profiler

All `src/train_*.py` and captioning scripts support PyTorch profiler integration:

```bash
python src/train_cifar.py \
  --optimizer SABER-Standard \
  --enable-profiler \
  --profiler-config src/profiler_config_example.json \
  --profile-optimizer-names all   # or comma-separated names, default: saber
```

Profiler outputs land in `src/results/.../profiler/<optimizer_name>/`.

## Repository Layout

```
SABER-KFAC/
  saber/                  # Original SABER-KFAC family (package-style)
  src/
    train_*.py            # Experiment entrypoints (see table above)
    image_captioning_*.py # Captioning experiments
    coco_image_captioning.py
    saber-optim/          # Modular implementation used by src/ scripts
      saber-kfac.py
      tests/
      tooling/profiler/profile_saber.py
    results/              # Auto-created run artifacts
  requirements.txt
  compare_optimizers.py   # Legacy root benchmarks
  benchmark_*.py
  plot_*.py
```

## Using SABER-KFAC in Your Own Code

```python
from saber.optimizer import SaberKFAC

model = YourModel()
optimizer = SaberKFAC(model, lr=1e-3, update_freq=10)

for batch in loader:
    optimizer.zero_grad()
    loss = criterion(model(batch["x"]), batch["y"])
    loss.backward()
    optimizer.step()
```

Or load the modular version directly:

```python
from src.saber_optim_loader import load_saber_kfac
SaberKFAC = load_saber_kfac()
```

## Tests

```bash
pytest src/saber-optim/tests          # all unit tests
pytest src/saber-optim/tests/test_saber_kfac.py   # optimizer only
```

## Troubleshooting

**Out of memory** — lower `BATCH_SIZE`, `MAX_TRAIN_SAMPLES`, or `MAX_LENGTH` in the script's config block. For `train_transformer.py`, also reduce `--batch-size` and `--max-steps`.

**LLaMA 401/403** — run `huggingface-cli login` and confirm you accepted the model license.

**BLEU skipped** — install `sacrebleu`: `pip install sacrebleu`.

**Profiler output missing** — make sure `--enable-profiler` is set and `--profile-optimizer-names` matches your optimizer label (or use `all`).

**Slow first run** — model weights and datasets are being downloaded and cached; subsequent runs are fast.

## License

MIT
