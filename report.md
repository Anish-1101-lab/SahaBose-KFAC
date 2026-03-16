# SABER-KFAC Optimizer Review Report

Date: 2026-03-16  
Repository: `C:\Users\user\Desktop\SABER-KFAC`  
Primary target file: `saber/optimizer.py`

## 1) Objective

You asked for a rigorous review of the SABER-KFAC optimizer with emphasis on:

- Where step-time is being spent.
- What can be made faster immediately.
- Where memory pressure is coming from.
- Whether there is redundancy/bloat in current structure.
- Whether your proposed `src` structure with layer/operator/util split is a good direction.

This report documents exactly what I did, why I did it, and how each claim was derived.

## 2) Scope and Constraints

### Scope covered

- Static audit of:
  - `saber/optimizer.py`
  - `saber/kfac_utils.py`
  - `saber/operators.py`
  - `saber/scheduler.py`
  - `tests/test_optimizer.py`
  - `tests/test_operators.py`
  - `src/saber-optim/*` (alternate/in-progress implementation)
- Runtime micro-profiling using short, focused Python scripts.
- No code modifications were made in optimizer implementation during this pass.

### Constraints encountered

- `pytest` is not installed in this shell environment.
  - `pytest` command unavailable.
  - `python -m pytest` reports `No module named pytest`.
- Per your instruction, no further test-suite runs were performed after you said not to run tests.
- Runtime measurements were done on CPU-only environment:
  - Python `3.13.9`
  - Torch `2.10.0+cpu`
  - `torch.cuda.is_available() == False`

Implication: absolute timings are machine/environment-specific; relative bottleneck ordering is still useful.

## 3) Methodology (What was done and why)

I used a 4-layer methodology to avoid guessing:

1. **Code-path audit (static)**
   - Read target optimizer with line numbers.
   - Traced factor extraction, inversion, and preconditioned update flow.
   - Flagged potential shape/correctness/performance risks.

2. **Cross-file behavior verification**
   - Read `kfac_utils.py` and `operators.py` to validate assumptions.
   - Read tests for expected behavior/coverage boundaries.

3. **Targeted micro-profiling**
   - Instrumented optimizer methods (`_update_factors`, `_invert_factor`, `_apply_momentum_update`) via monkeypatch timing wrappers.
   - Ran small synthetic models to isolate hotspots by workload type:
     - MLP-heavy
     - CNN-heavy

4. **Focused micro-benchmarks for individual operators**
   - Benchmarked eigendecomposition scaling (`torch.linalg.eigh`).
   - Benchmarked matrix reconstruction with and without `torch.diag`.
   - Benchmarked Bose operator sorting overhead.
   - Probed state tensor retention across steps for memory behavior.

This sequence was chosen to combine:
- static correctness review (line-level),
- empirical runtime evidence (component-level),
- practical recommendations grounded in this codebase.

## 4) Files inspected

- `saber/optimizer.py`
- `saber/kfac_utils.py`
- `saber/operators.py`
- `saber/scheduler.py`
- `tests/test_optimizer.py`
- `tests/test_operators.py`
- `src/saber-optim/saber-kfac.py`
- `src/saber-optim/layers.py`
- `src/saber-optim/operators.py`
- `src/saber-optim/utils.py`

## 5) Command/analysis timeline

### A) Repository and target discovery

- Listed repository and files (`Get-ChildItem`, `rg --files`).
- Located optimizer usages (`rg -n "SaberKFAC\(" -S`).
- Located tuning-related parameters (`update_freq`, `enable_bose`, etc.).

### B) Source audit

- Loaded target files with line numbers to make precise references.
- Confirmed layer hooks, factor update cadence, inversion path, per-layer update logic, and fallback logic.

### C) Runtime checks and profiling scripts

- Environment introspection:
  - Python/Torch versions and CUDA availability.
- MLP timing instrumentation:
  - Timed `_update_factors`, `_invert_factor`, `_apply_momentum_update`.
- `update_freq` sweep:
  - Measured `step()` latency as inverse-refresh cadence increased.
- Operator microbench:
  - `Q @ diag(w) @ Q^T` vs `(Q * w) @ Q^T`.
- Bose microbench:
  - Sort + cumsum path runtime across vector sizes.
- Eigh scaling:
  - Runtime growth with matrix dimension.
- LayerNorm shape probe:
  - Verified dimension mismatch in current preconditioning path.
- Hook-state retention probe:
  - Verified `last_input`/`last_grad_output` remain when `update_freq > 1`.
- CNN timing instrumentation:
  - Repeated method-level timing on conv-heavy graph to detect shift in hotspot.

No persistent repository edits were made during these runtime checks.

## 6) Evidence and Findings

Findings are ordered by severity and practical impact.

### Finding 1 (High): LayerNorm preconditioning has a shape mismatch and often silently falls back

**Where:**

- `kfac_utils.py` LayerNorm extraction returns scalar-like `g` covariance input:
  - `g_scalar = g_flat.reshape(-1, 1)` in `extract_factors`.
- In optimizer step, LayerNorm preconditioning applies `inv_g @ grad_full`.

**Why this is problematic:**

- `inv_g` is effectively shape `(1,1)`.
- `grad_full` is shape `(feature_dim, 1 or 2)`.
- Matrix multiplication fails unless `feature_dim == 1`.

**Observed behavior:**

- Runtime `RuntimeError` reproduced in probe script.
- The error path is swallowed by `try/except RuntimeError` and falls back to raw gradient.
- Result: LayerNorm frequently receives SGD-like updates instead of KFAC-preconditioned updates.

**Impact:**

- Hidden correctness issue (behavior not matching intent).
- Wasted compute around attempted precondition path.

### Finding 2 (High): Inverse reconstruction uses explicit `torch.diag` and costs extra time/memory

**Where:**

- `_invert_factor` returns: `evecs @ torch.diag(reconstructed_weights) @ evecs.t()`.

**Benchmark result:**

- Replacing with column-scaling form `(evecs * weights.unsqueeze(0)) @ evecs.t()` yielded about `1.6x` to `1.9x` speedup in microbench for `n=256..1024`.
- Max numerical diff in test script was `0.0`.

**Impact:**

- Avoidable allocation and compute overhead in hot path.

### Finding 3 (High): Hook-cached tensors are retained between non-update steps, increasing memory pressure

**Where:**

- Hooks store `last_input` and `last_grad_output` every backward.
- These are deleted only inside `_update_factors`.
- `_update_factors` only runs on `self.steps % self.update_freq == 0`.

**Observed behavior:**

- With `update_freq=10`, after step 2 and 3 states still had `last_input` and `last_grad_output`.

**Impact:**

- Additional memory retention proportional to model/layer activation sizes.
- Increased pressure likely worse on GPU.

### Finding 4 (High): Diagonal approximation threshold is applied asymmetrically (only `G`, not `A`)

**Where:**

- `G` uses `compute_diag_cov` for large output dims.
- `A` always uses full covariance in non-embedding cases.

**Why this matters:**

- For wide layers (especially conv unfolded activations), `A` can dominate both memory and eigendecomp cost.
- Asymmetry leaves large potential speed/memory gain unused.

### Finding 5 (Medium): Conv factor extraction (`F.unfold`) is a major cost in CNN workloads

**Where:**

- `kfac_utils.extract_factors` for conv uses:
  - `F.unfold(...)`
  - transpose/reshape into 2D for covariance.

**Observed behavior (CNN profile):**

- `_update_factors` consumed more total time than `_invert_factor` in a conv-heavy synthetic run.

**Impact:**

- On conv models, inversion is not the only hotspot; extraction path is also expensive.

### Finding 6 (Medium): Diagnostics and spectral capture are in hot path and can add overhead

**Where:**

- Frequent `.item()` and `print` in diagnostic helpers.
- Optional spectral gains capture performs `.cpu().numpy()`.

**Impact:**

- Added sync/host transfer/IO overhead; especially problematic on GPU.
- Should be behind an explicit debug/telemetry flag.

### Finding 7 (Medium): `register_full_backward_hook` everywhere can be costly/noisy

**Where:**

- Full backward hook attached for each supported module.

**Observed:**

- Warnings in runtime probes about hook behavior when inputs don’t require grads.

**Impact:**

- Hook overhead and noise.
- Potentially avoidable with alternative capture strategies.

### Finding 8 (Low): Eigendecomposition failure fallback is abrupt

**Where:**

- On `LinAlgError`, returns identity matrix directly.

**Impact:**

- Sudden behavior jump; safer staged fallback could preserve more signal.

### Finding 9 (Low): Codebase duplication/bloat exists

**Where:**

- Parallel implementations:
  - production-like: `saber/*`
  - in-progress duplicate: `src/saber-optim/*`

**Notes:**

- `src/saber-optim/saber-kfac.py` is incomplete and diverges significantly.
- Maintaining both paths raises cognitive and maintenance cost.

## 7) Profiling outputs and interpretation

### MLP-like profile (method-level buckets)

Representative output:

- `avg_step_s ≈ 8.65`
- `_update_factors`: `~2.05s total` over `40` calls (`~51ms/call`)
- `_invert_factor`: `~78.48s total` over `80` calls (`~981ms/call`)
- `_apply_momentum_update`: `~0.34s total` over `80` calls (`~4.3ms/call`)

Interpretation:

- In this setting, inversion dominates very strongly.

### `update_freq` sweep (same small MLP family)

Representative averages:

- `update_freq=1`: `~466.72 ms/step`
- `update_freq=5`: `~119.16 ms/step`
- `update_freq=10`: `~84.96 ms/step`
- `update_freq=20`: `~50.02 ms/step`

Interpretation:

- Lower inverse refresh rate gives immediate throughput gains.
- Supports your own hypothesis directly.

### Eigh scaling microbench

Representative values:

- `256`: `~3.04 ms`
- `512`: `~14.76 ms`
- `1024`: `~77.36 ms`
- `1536`: `~219.97 ms`
- `2048`: `~575.45 ms`

Interpretation:

- Superlinear growth confirms large full-factor eigendecompositions are expensive.

### `diag` reconstruction microbench

Representative values:

- `Q @ diag(w) @ Q^T` vs `(Q * w) @ Q^T`
- Speedup roughly `1.63x` to `1.93x` across tested sizes.
- Numerical equivalence in microbench.

### Bose operator microbench

Representative values:

- `n=256`: `~0.14 ms`
- `n=4096`: `~0.58 ms`

Interpretation:

- Bose sorting path is comparatively small; not your primary bottleneck.

### CNN-like profile (method-level buckets)

Representative output:

- `avg_step_s ≈ 0.314`
- `_update_factors`: `~1.90s total` over `40` calls (`~47.5ms/call`)
- `_invert_factor`: `~0.51s total` over `80` calls (`~6.4ms/call`)

Interpretation:

- For conv workloads, factor extraction (especially unfold path) becomes dominant.

## 8) Consistency and limitations

### What is consistent across checks

- `update_freq` has large direct effect on step time.
- Large full-matrix eigendecomp is expensive and scales poorly.
- `torch.diag` reconstruction introduces avoidable overhead.
- Bottleneck identity is workload-dependent (MLP/transformer-like vs CNN-like).

### Limitations

- CPU-only measurements; GPU behavior will differ in absolute values.
- Synthetic models may not match your exact training stack.
- Hook warnings indicate some profiling scripts used settings where input grads were not required; this affects warnings/noise but not the core bottleneck signals.
- No formal benchmark harness integration yet; these are focused probes, not full experiment suite runs.

## 9) Immediate actions to speed up `step()`

If the goal is fastest practical gain with minimal disruption, do these first:

1. **Decouple update cadences**
   - Add `factor_update_freq` and `inv_update_freq`.
   - Start with e.g. factors every 5 steps, inverses every 20 steps.
   - This exploits the largest measured speed lever immediately.

2. **Replace explicit diagonal matrix reconstruction**
   - Change:
     - `evecs @ torch.diag(w) @ evecs.t()`
   - To:
     - `(evecs * w.unsqueeze(0)) @ evecs.t()`
   - Fast drop-in improvement in hot inversion path.

3. **Broaden approximation policy for large factors**
   - Apply thresholding/approximation to both `A` and `G` (not just `G`).
   - Options: diagonal for both, or low-rank head + diagonal tail.
   - This targets both compute and memory bloat.

## 10) Codebase bloat reduction plan

To reduce complexity and improve maintainability:

1. **Single source of truth**
   - Keep one canonical implementation (`saber/`).
   - Either delete/archive or clearly gate `src/saber-optim/` as experimental.

2. **Layer adapter registry (your idea)**
   - Move `if layer_type == ...` branches into layer adapters:
     - `extract_factors`
     - `precondition`
     - `params_to_update`
   - Register by module type; optimizer becomes orchestration-focused.

3. **Separate concerns by subsystem**
   - `curvature/`: inverse strategies, damping, spectral transforms.
   - `layers/`: per-layer math adapters.
   - `telemetry/`: diagnostics and optional spectral captures.
   - `optimizer.py`: scheduling, state management, parameter updates.

4. **Gate debugging features**
   - Add `debug=False` default and central logger hooks.
   - Remove ad hoc print paths from hot loops.

5. **Define explicit policy config**
   - Centralize thresholds and cadence rules in one config object/dataclass.
   - Avoid scattered conditionals and magic constants.

## 11) Direct answer on your architecture question

Yes, moving layer-specific logic into tiny classes + registry is a strong design direction for this project.

Why it helps here:

- Removes the large branching block in `step()`.
- Makes per-layer optimization easier to reason about and benchmark independently.
- Enables targeted approximations (e.g., special LayerNorm policy) without destabilizing entire optimizer.
- Reduces merge conflicts and drift as the optimizer evolves.

## 12) What I would do next (implementation sequence)

1. Fix LayerNorm path correctness first (or temporarily disable LayerNorm KFAC path cleanly).
2. Implement `diag`-free reconstruction optimization.
3. Add dual-cadence update controls (`factor_update_freq`, `inv_update_freq`).
4. Add symmetric approximation thresholding for `A` and `G`.
5. Refactor into layer adapter registry incrementally (start with Linear + Conv2d).

## 13) Appendix: key command patterns used

- Repo/file discovery:
  - `Get-ChildItem -Force`
  - `rg --files`
  - `rg -n "SaberKFAC\(" -S`
- Source reading with line numbers:
  - `Get-Content <file> | ForEach-Object { ... }`
- Runtime checks:
  - `python -c "..."`
  - Inline scripts via PowerShell here-string piped to Python.

No destructive git commands were used.
