# src/anish/ — Research Sandbox

Scripts in this directory are exploratory research work. They are **not** part of
the primary supported experiment surface and are not covered by the test suite.

## Files

- `ag_news.py` — Gemma-2-9b fine-tuning on AG News (LoRA, multi-optimizer comparison)
- `snli.py` — NLI fine-tuning
- `squad.py` — Reading comprehension fine-tuning
- `plot_utils.py` — Plotting helpers

## Running

Scripts expect `src/` to be on the Python path. Run from the repository root:

```bash
PYTHONPATH=src python src/anish/ag_news.py
```

These scripts require HuggingFace authentication for gated models (same as the
main captioning scripts).
