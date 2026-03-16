# SABER Profiling Runner

Run from repo root:

```bash
python tooling/profiling/profile_saber.py --model mlp --steps 40 --update-freq 10 --output-dir profiling_runs/mlp_u10
```

For CNN-heavy path:

```bash
python tooling/profiling/profile_saber.py --model cnn --steps 40 --update-freq 10 --output-dir profiling_runs/cnn_u10
```

For transformer-like path:

```bash
python tooling/profiling/profile_saber.py --model transformer --steps 30 --update-freq 20 --enable-bose --output-dir profiling_runs/tx_u20
```

Useful flags:

- `--include-precondition`: also times `_left_precondition`/`_right_precondition`.
- `--profile-wait`, `--profile-warmup`, `--profile-active`: profiler schedule control.
- `--max-full-factor-dim`: quickly test approximation thresholds.

Outputs:

- `run_meta.json`: exact run configuration.
- `torch_profiler_table.txt`: top ops from `torch.profiler`.
- `saber_breakdown.json`: optimizer-internal breakpoint timing.
- `tb_trace/`: TensorBoard trace files.

TensorBoard view:

```bash
tensorboard --logdir profiling_runs
```
