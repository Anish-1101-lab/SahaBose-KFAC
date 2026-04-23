# SABER-KFAC

SABER-KFAC research codebase for optimizer experiments across vision, language, and profiling workloads.

This repository currently contains two SABER-KFAC implementations:

- `saber/` (original package-style implementation)
- `src/saber-optim/` (modular implementation used by `src/train_*.py` via `src/saber_optim_loader.py`)

If you are running the scripts in `src/`, use the instructions below as-is from the repository root.

## What You Can Run

- Optimizer training scripts in `src/`:
  - MNIST, CIFAR-10, copy-memory RNN, GPT-style transformer
  - BERT/RoBERTa SST-2
  - LLaMA SST-2, SNLI, SQuAD
  - ViLT VQAv2
- Profiler-integrated runs (`--enable-profiler`) with per-optimizer filtering
- Internal profiler runner in `src/saber-optim/tooling/profiler/`
- Unit tests for `src/saber-optim/`
- Legacy benchmark/plot scripts in repository root

## Repository Layout

```text
SABER-KFAC/
  saber/                                # Original SABER-KFAC family implementation
  src/
    train_*.py                          # Main experiment entrypoints
    profiler_toolbox.py                 # Shared profiling integration for src/train_*.py
    profiler_config_example.json        # Example profiler config
    run_utils.py                        # Run directory + JSON helpers
    saber_optim_loader.py               # Loader used by src/train_*.py to import src/saber-optim/saber-kfac.py
    saber-optim/
      saber-kfac.py                     # Modular SABER-KFAC implementation used by src/train_*.py
      tests/                            # Unit tests for src/saber-optim
      tooling/profiler/profile_saber.py # Internal SABER profiling runner
    results/                            # Auto-created run artifacts
  compare_optimizers.py                 # Legacy root scripts
  benchmark_time_to_target.py
  benchmark_lr_sweep.py
  plot_loss_landscape.py
  plot_complex_trajectories.py
  plot_optimizer_trajectories.py
  generate_plots.py
```

## Prerequisites

- Python
- `pip`
- Internet access for dataset/model downloads

Recommended:

- CUDA GPU for LLaMA, ViLT, and transformer runs
- Enough disk space for model and dataset caches

Heavy downloads to expect:

- `Graphcore/vqa` first run downloads COCO images (large)
- LLaMA checkpoints require access approval and download from Hugging Face
- FineWeb streaming in `train_transformer.py` can consume significant network bandwidth

## Setup

### Option A: standard `venv` + `pip`

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Option B: `uv`

```bash
pip install uv
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Hugging Face Access (for LLaMA and some model checkpoints)

Some scripts use gated LLaMA models:

- `meta-llama/Llama-3.2-1B`
- `meta-llama/Llama-3.2-3B`
- `meta-llama/Llama-3.2-1B-Instruct`

Before running those scripts:

1. Accept the model license on Hugging Face.
2. Authenticate locally:

```bash
huggingface-cli login
```

## Common Output Pattern

All `src/train_*.py` scripts create a timestamped run directory:

```text
src/results/<run_name>/<YYYYMMDD_HHMMSS>/
```

Typical artifacts:

- `metrics.json`
- task-specific plots (`*.png`)
- optional `model.pt` or checkpoint file
- optional profiler outputs:
  - `profiler/<optimizer_label>/summary.json`
  - `profiler/<optimizer_label>/torch_top_time.txt`
  - `profiler/<optimizer_label>/torch_top_memory.txt`

## Profiler Flags (shared by `src/train_*.py`)

These flags are added by `src/profiler_toolbox.py`:

- `--enable-profiler`
- `--profiler-config <path-to-json>`
- `--profile-optimizer-names <selector>`

Notes:

- `--profile-optimizer-names` accepts comma-separated names or `all`.
- Default selector is `saber`.
- Example config file: `src/profiler_config_example.json`.

Example:

```bash
python src/train_cifar.py \
  --optimizer SABER-Standard \
  --epochs 1 \
  --enable-profiler \
  --profiler-config src/profiler_config_example.json \
  --profile-optimizer-names all
```

## Run Commands (src/)

Run all commands from repository root.

### 1) MNIST (SABER)

Script: `src/train_mnist.py`

- Device is CPU in this script.
- Uses a small subset (`1000` train / `100` test).
- Fixed optimizer: `SaberKFAC(model, lr=0.001, update_freq=10)`.

```bash
python src/train_mnist.py
python src/train_mnist.py --enable-profiler --profiler-config src/profiler_config_example.json
```

Run name: `mnist`

### 2) CIFAR-10 ResNet-20

Script: `src/train_cifar.py`

CLI options:

- `--optimizer {SGD,Adam,Shampoo,EKFAC,SABER-Standard}` (default `SABER-Standard`)
- `--epochs` (default `2`)
- `--batch-size` (default `64`)

```bash
python src/train_cifar.py --optimizer SABER-Standard --epochs 2 --batch-size 64
python src/train_cifar.py --optimizer Adam --epochs 2
```

Run name: `cifar`

### 3) Copy-memory RNN

Script: `src/train_rnns.py`

CLI options include:

- `--optimizer {SGD,Adam,KFAC,SABER-KFAC}`
- `--epochs`, `--batch-size`, `--T`, `--hidden-size`, `--embed-size`, `--num-layers`, `--steps-per-epoch`
- loss-surface mode: `--plot-landscape --grid-size --grid-range --surface-batches`

```bash
python src/train_rnns.py --optimizer SABER-KFAC --epochs 5 --steps-per-epoch 100
python src/train_rnns.py --plot-landscape --epochs 1 --steps-per-epoch 20 --grid-size 11
```

Run name: `mxrnns`

### 4) GPT-style transformer on streamed FineWeb-Edu

Script: `src/train_transformer.py`

CLI options include:

- `--optimizer {adamw,kfac,saber}`
- `--epochs`, `--batch-size`, `--max-steps`, `--log-interval`
- `--num-tokens`
- `--checkpoint-path`
- optimizer knobs: `--lr --weight-decay --damping --update-freq --momentum --warmup-steps`
- `--device {auto,cpu,cuda}`

```bash
python src/train_transformer.py --optimizer adamw --epochs 1 --max-steps 3000 --batch-size 24
python src/train_transformer.py --optimizer saber --epochs 1 --max-steps 500 --batch-size 8 --device cuda
```

Run name: `transformer`

### 5) Text classification (BERT or RoBERTa + LoRA on SST-2)

Script: `src/train_text_classification.py`

Important:

- Primary config is hardcoded near top of file.
- Runtime CLI only adds profiler flags.
- Default `OPTIMIZERS_TO_RUN = ["adamw", "saber"]`.

```bash
python src/train_text_classification.py
python src/train_text_classification.py --enable-profiler --profiler-config src/profiler_config_example.json
```

Run name: `text_classification`

### 6) LLaMA sequence classification (SST-2)

Script: `src/train_text_classification_llama.py`

Important:

- Requires Hugging Face authentication and LLaMA access.
- Primary config is hardcoded near top of file.
- Runtime CLI only adds profiler flags.

```bash
python src/train_text_classification_llama.py
```

Run name: `text_classification_llama`

### 7) NLI (SNLI, LLaMA + LoRA)

Script: `src/train_nli.py`

Important:

- Requires Hugging Face authentication and LLaMA access.
- Primary config is hardcoded near top of file.
- Runtime CLI only adds profiler flags.

```bash
python src/train_nli.py
```

Run name: `snli`

### 8) QA (SQuAD causal-LM formatting, LLaMA)

Script: `src/train_qa_model.py`

Important:

- Requires Hugging Face authentication and LLaMA access.
- Primary config is hardcoded near top of file.
- Runtime CLI only adds profiler flags.

```bash
python src/train_qa_model.py
```

Run name: `qa`

### 9) VQA (ViLT on VQAv2)

Script: `src/train_vqa_model.py`

Important:

- First run can download large COCO image data.
- Uses AdamW baseline by default.
- Primary config is hardcoded near top of file.
- Runtime CLI only adds profiler flags.

```bash
python src/train_vqa_model.py
```

Run name: `vqa`

## Internal Profiling Runner (`src/saber-optim/tooling/profiler`)

Script: `src/saber-optim/tooling/profiler/profile_saber.py`

Example commands:

```bash
python src/saber-optim/tooling/profiler/profile_saber.py --model mlp --steps 40 --update-freq 10
python src/saber-optim/tooling/profiler/profile_saber.py --model cnn --steps 40 --update-freq 10
python src/saber-optim/tooling/profiler/profile_saber.py --model transformer --steps 30 --update-freq 20 --enable-bose
```

Default output:

```text
src/results/profiling/<YYYYMMDD_HHMMSS>/
```

## Tests

Primary tests are in `src/saber-optim/tests`:

```bash
pytest src/saber-optim/tests/test_operators.py
pytest src/saber-optim/tests/test_utils.py
pytest src/saber-optim/tests/test_layers.py
pytest src/saber-optim/tests/test_saber_kfac.py
pytest src/saber-optim/tests
```

## Legacy Root Scripts

These are runnable from root and mostly self-contained:

- `compare_optimizers.py`
- `benchmark_time_to_target.py`
- `benchmark_lr_sweep.py`
- `generate_plots.py`
- `plot_loss_landscape.py`
- `plot_optimizer_trajectories.py`
- `plot_complex_trajectories.py`

Example:

```bash
python compare_optimizers.py
python benchmark_time_to_target.py
python benchmark_lr_sweep.py
python generate_plots.py
python plot_loss_landscape.py
python plot_optimizer_trajectories.py
python plot_complex_trajectories.py
```

Typical generated files in root:

- `time_to_target.png`
- `spectral_comparison.png`
- `loss_landscape_comparison.png`
- `optimizer_trajectories.png`
- `complex_trajectories.png`

## Using SABER-KFAC In Your Own Code

For the package under `saber/`:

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

Note: `saber/__init__.py` is currently empty, so `from saber import SaberKFAC` will not work unless you export it there.

## Troubleshooting

### 1) `FileNotFoundError` for profiler config

Use the existing file:

- `src/profiler_config_example.json`

### 2) LLaMA model access errors (401/403)

- Ensure you accepted the model license on Hugging Face.
- Run `huggingface-cli login` in your active environment.

### 3) Out-of-memory (GPU or RAM)

Lower values in hardcoded config blocks for affected script:

- `BATCH_SIZE`, `EVAL_BATCH_SIZE`
- `MAX_SAMPLES`, `MAX_TRAIN_SAMPLES`, `DATASET_SIZE`
- `MAX_LENGTH`
- `GRAD_ACCUM`

For `train_transformer.py`, also reduce:

- `--batch-size`
- `--num-tokens`
- `--max-steps`

### 4) Script appears slow at startup

First run may be downloading:

- model weights
- datasets
- tokenizer files

Subsequent runs should be faster due to cache reuse.

### 5) Profiler outputs not generated

- Ensure `--enable-profiler` is set.
- Ensure optimizer selector matches run label, or use `--profile-optimizer-names all`.

## Notes

- `setup.sh` and `setup_and_test.sh` are convenience scripts and may not reflect the latest verified test path layout.
- Recommended test command is `pytest src/saber-optim/tests`.

## License

MIT
