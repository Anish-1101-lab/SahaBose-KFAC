# SABER Profiling Runner (SRC)

These are prepared commands only. They were not executed.

```bash
python src/saber-optim/tooling/profiler/profile_saber.py --model mlp --steps 40 --update-freq 10
python src/saber-optim/tooling/profiler/profile_saber.py --model cnn --steps 40 --update-freq 10
python src/saber-optim/tooling/profiler/profile_saber.py --model transformer --steps 30 --update-freq 20 --enable-bose
```

Default output path:

```text
src/results/profiling/<timestamp>/
```
