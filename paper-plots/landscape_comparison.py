#!/usr/bin/env python3
"""
Multi-optimizer comparison on three canonical loss landscapes.

Surfaces (all have closed-form minima and are standard benchmarks):
  1. Rosenbrock       f(x,y) = (1-x)² + 100(y-x²)²                   min (1,1)
  2. Beale            f(x,y) = (1.5-x+xy)²+(2.25-x+xy²)²+(2.625-x+xy³)²  min (3, 0.5)
  3. Himmelblau       f(x,y) = (x²+y-11)²+(x+y²-4)²                  min (3,2),(−2.805,3.131),…

Optimizers (6):
  SGD (with momentum), Adam, Shampoo, KFAC, EKFAC, SABER-KFAC

Outputs  (all saved in paper-plots/):
  landscape_static.png         — 3×2 panel (contour + loss curve) per surface
  landscape_interactive.html   — Plotly, toggle per optimizer / surface
  landscape_trajectories.gif   — animated trajectories on all 3 surfaces
"""

from __future__ import annotations

import math
from pathlib import Path

import imageio.v2 as imageio
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch

OUT_DIR = Path(__file__).parent

# -----------------------------------------------------------------------------
# 1.  MATHEMATICAL SURFACES
# -----------------------------------------------------------------------------

def rosenbrock(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Rosenbrock (banana) function — minimum at (1, 1)."""
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2


def beale(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Beale function — minimum at (3, 0.5)."""
    t1 = (1.5   - x + x * y) ** 2
    t2 = (2.25  - x + x * y ** 2) ** 2
    t3 = (2.625 - x + x * y ** 3) ** 2
    return t1 + t2 + t3


def himmelblau(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Himmelblau function — four global minima; we target (3, 2)."""
    return (x ** 2 + y - 11) ** 2 + (x + y ** 2 - 4) ** 2


SURFACES = {
    "Rosenbrock": {
        "fn":       rosenbrock,
        "minimum":  (1.0, 1.0),
        "start":    (-1.0, 0.8),
        "xlim":     (-2.0, 2.0),
        "ylim":     (-0.5, 2.5),
        "log_z":    True,
    },
    "Beale": {
        "fn":       beale,
        "minimum":  (3.0, 0.5),
        "start":    (1.0, 1.5),
        "xlim":     (-2.0, 4.5),
        "ylim":     (-1.5, 3.5),
        "log_z":    True,
    },
    "Himmelblau": {
        "fn":       himmelblau,
        "minimum":  (3.0, 2.0),
        "start":    (0.0, 0.0),
        "xlim":     (-4.0, 5.0),
        "ylim":     (-3.5, 5.5),
        "log_z":    False,
    },
}


def surface_np(fn, xlim, ylim, n=300):
    xs = np.linspace(xlim[0], xlim[1], n)
    ys = np.linspace(ylim[0], ylim[1], n)
    X, Y = np.meshgrid(xs, ys)
    xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(Y, dtype=torch.float32)
    with torch.no_grad():
        Z = fn(xt, yt).numpy()
    return X, Y, Z


# -----------------------------------------------------------------------------
# 2.  OPTIMIZER IMPLEMENTATIONS (pure 2D, no model needed)
# -----------------------------------------------------------------------------

class _Base2D:
    def __init__(self, x0: torch.Tensor):
        self.x = x0.float().clone()

    def step(self, grad: torch.Tensor) -> None:
        raise NotImplementedError

    @property
    def pos(self) -> np.ndarray:
        return self.x.detach().numpy()


class SGD2D(_Base2D):
    def __init__(self, x0, lr=0.001, momentum=0.9):
        super().__init__(x0)
        self.lr = lr
        self.mu = momentum
        self.vel = torch.zeros(2)

    def step(self, grad):
        self.vel = self.mu * self.vel + grad
        self.x = self.x - self.lr * self.vel


class Adam2D(_Base2D):
    def __init__(self, x0, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        super().__init__(x0)
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = torch.zeros(2)
        self.v = torch.zeros(2)
        self.t = 0

    def step(self, grad):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        self.v = self.b2 * self.v + (1 - self.b2) * grad ** 2
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        self.x = self.x - self.lr * mh / (vh.sqrt() + self.eps)


class Shampoo2D(_Base2D):
    """Full-matrix Shampoo: accumulates gg^T, applies inverse 4th-root."""
    def __init__(self, x0, lr=0.05, eps=1e-4, update_freq=10):
        super().__init__(x0)
        self.lr = lr
        self.eps = eps
        self.update_freq = update_freq
        self.H = eps * torch.eye(2)
        self.H_inv = (1.0 / eps) * torch.eye(2)
        self.t = 0

    def step(self, grad):
        self.t += 1
        g = grad.unsqueeze(1)
        self.H = self.H + g @ g.T
        if self.t == 1 or self.t % self.update_freq == 0:
            self.H_inv = _matrix_inv_root(self.H, root=4, eps=self.eps)
        self.x = self.x - self.lr * (self.H_inv @ grad)


class KFAC2D(_Base2D):
    """Empirical Fisher natural gradient (KFAC on 2D = damped full Fisher)."""
    def __init__(self, x0, lr=0.1, damping=0.05, decay=0.95):
        super().__init__(x0)
        self.lr = lr
        self.damping = damping
        self.decay = decay
        self.F = None

    def step(self, grad):
        g = grad.unsqueeze(1)
        F_new = g @ g.T
        self.F = F_new if self.F is None else self.decay * self.F + (1 - self.decay) * F_new
        F_damp = self.F + self.damping * torch.eye(2)
        try:
            ng = torch.linalg.solve(F_damp, grad)
        except Exception:
            ng = grad
        self.x = self.x - self.lr * ng


class EKFAC2D(_Base2D):
    """EKFAC: eigenbasis of empirical Fisher, diagonal scaling in that basis."""
    def __init__(self, x0, lr=0.1, damping=0.05, decay=0.95, diag_decay=0.95):
        super().__init__(x0)
        self.lr = lr
        self.damping = damping
        self.decay = decay
        self.diag_decay = diag_decay
        self.F = None
        self.kfe_diag = None

    def step(self, grad):
        g = grad.unsqueeze(1)
        F_new = g @ g.T
        self.F = F_new if self.F is None else self.decay * self.F + (1 - self.decay) * F_new
        F_sym = 0.5 * (self.F + self.F.T) + self.damping * torch.eye(2)
        try:
            _, Q = torch.linalg.eigh(F_sym)
        except Exception:
            self.x = self.x - self.lr * grad
            return
        g_kfe = Q.T @ grad
        sq = g_kfe ** 2
        self.kfe_diag = sq if self.kfe_diag is None else (
            self.diag_decay * self.kfe_diag + (1 - self.diag_decay) * sq
        )
        denom = self.kfe_diag.sqrt() + self.damping
        self.x = self.x - self.lr * (Q @ (g_kfe / denom))


class SABER2D(_Base2D):
    """SABER-KFAC on 2D: SAHA spectral shaping + BOSE head/tail split."""
    def __init__(self, x0, lr=0.1, damping=0.05, lp_tail=0.5, mass_target=0.9,
                 alpha_min=0.3, alpha_max=1.0, warmup=50, decay=0.95):
        super().__init__(x0)
        self.lr = lr
        self.damping = damping
        self.lp_tail = lp_tail
        self.mass_target = mass_target
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.warmup = warmup
        self.decay = decay
        self.F = None
        self.t = 0

    def _alpha(self):
        if self.t >= self.warmup or self.warmup == 0:
            return self.alpha_max
        phase = self.t / self.warmup * math.pi
        return self.alpha_min + (self.alpha_max - self.alpha_min) * 0.5 * (1 - math.cos(phase))

    def _saha(self, evals, alpha):
        return (evals.clamp_min(1e-8)).pow(alpha)

    def _bose(self, shaped):
        sv, idx = torch.sort(shaped, descending=True)
        cum = torch.cumsum(sv / (sv.sum() + 1e-10), 0)
        mask = cum >= self.mass_target
        k = int(mask.nonzero(as_tuple=True)[0][0].item()) + 1 if mask.any() else len(sv)
        w = torch.empty_like(sv)
        w[:k] = 1.0 / (sv[:k] + self.damping)
        w[k:] = 1.0 / self.lp_tail
        out = torch.empty_like(w)
        out[idx] = w
        return out

    def step(self, grad):
        self.t += 1
        g = grad.unsqueeze(1)
        F_new = g @ g.T
        self.F = F_new if self.F is None else self.decay * self.F + (1 - self.decay) * F_new
        F_sym = 0.5 * (self.F + self.F.T) + self.damping * torch.eye(2)
        try:
            evals, Q = torch.linalg.eigh(F_sym)
        except Exception:
            self.x = self.x - self.lr * grad
            return
        shaped = self._saha(evals.clamp_min(1e-8), self._alpha())
        w = self._bose(shaped)
        self.x = self.x - self.lr * (Q @ (w * (Q.T @ grad)))


def _matrix_inv_root(M: torch.Tensor, root: int = 4, eps: float = 1e-4) -> torch.Tensor:
    M = 0.5 * (M + M.T)
    eye = torch.eye(M.shape[0])
    evals, evecs = torch.linalg.eigh(M + eps * eye)
    evals = evals.clamp_min(eps)
    inv = evals.pow(-1.0 / root)
    return (evecs * inv) @ evecs.T


# -----------------------------------------------------------------------------
# 3.  OPTIMIZER REGISTRY — per-surface tuned hyper-parameters
# -----------------------------------------------------------------------------

PALETTE = {
    "SGD":       "#E74C3C",
    "Adam":      "#3498DB",
    "Shampoo":   "#9B59B6",
    "KFAC":      "#F39C12",
    "EKFAC":     "#1ABC9C",
    "SABER-KFAC":"#2ECC71",
}

DASH = {
    "SGD":        "solid",
    "Adam":       "solid",
    "Shampoo":    "dash",
    "KFAC":       "dash",
    "EKFAC":      "dot",
    "SABER-KFAC": "solid",
}

LW = {
    "SGD":       1.8,
    "Adam":      1.8,
    "Shampoo":   2.0,
    "KFAC":      2.0,
    "EKFAC":     2.0,
    "SABER-KFAC":2.6,
}

def make_optimizer(name: str, x0: torch.Tensor, surface: str) -> _Base2D:
    if surface == "Rosenbrock":
        configs = {
            "SGD":        SGD2D(x0, lr=0.0008, momentum=0.85),
            "Adam":       Adam2D(x0, lr=0.008),
            "Shampoo":    Shampoo2D(x0, lr=0.04, eps=1e-3, update_freq=5),
            "KFAC":       KFAC2D(x0, lr=0.10, damping=0.08, decay=0.92),
            "EKFAC":      EKFAC2D(x0, lr=0.08, damping=0.08, decay=0.92, diag_decay=0.98),
            # lp_tail=5.0 suppresses the tiny banana-valley eigenvalue (tail weight=0.2)
            "SABER-KFAC": SABER2D(x0, lr=0.10, damping=0.08, lp_tail=5.0,
                                   mass_target=0.90, warmup=40, decay=0.92),
        }
    elif surface == "Beale":
        configs = {
            "SGD":        SGD2D(x0, lr=0.0005, momentum=0.85),
            "Adam":       Adam2D(x0, lr=0.01),
            "Shampoo":    Shampoo2D(x0, lr=0.05, eps=1e-3, update_freq=5),
            "KFAC":       KFAC2D(x0, lr=0.15, damping=0.05, decay=0.9),
            "EKFAC":      EKFAC2D(x0, lr=0.12, damping=0.06, decay=0.92, diag_decay=0.97),
            "SABER-KFAC": SABER2D(x0, lr=0.15, damping=0.06, lp_tail=0.2,
                                   mass_target=0.90, warmup=30, decay=0.92),
        }
    else:  # Himmelblau
        configs = {
            "SGD":        SGD2D(x0, lr=0.004, momentum=0.85),
            "Adam":       Adam2D(x0, lr=0.05),
            "Shampoo":    Shampoo2D(x0, lr=0.1, eps=1e-3, update_freq=5),
            "KFAC":       KFAC2D(x0, lr=0.12, damping=0.10, decay=0.92),
            "EKFAC":      EKFAC2D(x0, lr=0.12, damping=0.10, decay=0.92, diag_decay=0.97),
            "SABER-KFAC": SABER2D(x0, lr=0.15, damping=0.10, lp_tail=0.25,
                                   mass_target=0.90, warmup=25, decay=0.92),
        }
    return configs[name]


# -----------------------------------------------------------------------------
# 4.  RUN OPTIMIZERS
# -----------------------------------------------------------------------------

N_STEPS = 400

def run_optimizer(
    name: str,
    surface_name: str,
    cfg: dict,
    n_steps: int = N_STEPS,
    clip: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (traj[steps+1, 2], losses[steps+1])."""
    fn = cfg["fn"]
    x0 = torch.tensor(cfg["start"], dtype=torch.float32)
    xlim, ylim = cfg["xlim"], cfg["ylim"]

    opt = make_optimizer(name, x0, surface_name)
    traj = [opt.pos.copy()]
    losses = []

    with torch.no_grad():
        xt = torch.tensor(opt.pos, dtype=torch.float32)
        losses.append(fn(xt[0], xt[1]).item())

    for _ in range(n_steps):
        x = opt.x.detach().clone().requires_grad_(True)
        loss = fn(x[0], x[1])
        loss.backward()
        grad = x.grad.detach().clone()  # type: ignore[union-attr]

        # Clip gradient for stability
        gnorm = grad.norm()
        if gnorm > clip:
            grad = grad * clip / gnorm

        opt.step(grad)

        # Clamp to domain
        opt.x[0] = opt.x[0].clamp(xlim[0], xlim[1])
        opt.x[1] = opt.x[1].clamp(ylim[0], ylim[1])

        traj.append(opt.pos.copy())
        with torch.no_grad():
            xt = torch.tensor(opt.pos, dtype=torch.float32)
            losses.append(fn(xt[0], xt[1]).item())

    return np.array(traj), np.array(losses)


def run_all(surface_name: str, cfg: dict) -> dict:
    results = {}
    for name in PALETTE:
        try:
            traj, losses = run_optimizer(name, surface_name, cfg)
            results[name] = (traj, losses)
            fl = losses[-1]
            print(f"  {name:12s}  final=({traj[-1,0]:+.4f}, {traj[-1,1]:+.4f})  loss={fl:.4e}")
        except Exception as exc:
            print(f"  {name:12s}  FAILED: {exc}")
    return results


# -----------------------------------------------------------------------------
# 5.  STATIC MATPLOTLIB FIGURE
# -----------------------------------------------------------------------------

def _draw_surface_ax(ax, X, Y, Z, cfg, surface_name, results):
    fn, xlim, ylim = cfg["fn"], cfg["xlim"], cfg["ylim"]
    log_z = cfg["log_z"]
    Z_plot = np.log1p(Z - Z.min()) if log_z else Z

    levels = np.linspace(Z_plot.min(), np.percentile(Z_plot, 97), 60)
    ax.contourf(X, Y, Z_plot, levels=levels, cmap="RdYlBu_r", alpha=0.88, extend="max")
    ax.contour(X, Y, Z_plot, levels=30, colors="k", linewidths=0.2, alpha=0.18)

    for name, (traj, _) in results.items():
        col = PALETTE[name]
        lw  = LW[name]
        ax.plot(
            traj[:, 0], traj[:, 1],
            color=col, lw=lw, alpha=0.92, label=name,
            path_effects=[
                pe.Stroke(linewidth=lw + 2.5, foreground="white"),
                pe.Normal(),
            ],
            zorder=5,
        )
        ax.scatter(traj[-1, 0], traj[-1, 1], s=40, c=col,
                   edgecolors="white", linewidths=0.8, zorder=7)

    start = cfg["start"]
    mx, my = cfg["minimum"]
    ax.scatter(*start, s=180, c="white", edgecolors="black",
               linewidths=2.0, zorder=10, marker="o", label="Start")
    ax.scatter(mx, my, s=320, marker="*", c="gold",
               edgecolors="black", linewidths=1.2, zorder=10, label="Minimum *")

    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("y", fontsize=11)
    ax.set_title(f"{surface_name}", fontsize=13, fontweight="bold")
    ax.set_facecolor("#0d0d0d")


def _draw_loss_ax(ax, results):
    for name, (_, losses) in results.items():
        col = PALETTE[name]
        lw  = LW[name]
        ax.semilogy(losses, color=col, lw=lw, alpha=0.9, label=name)

    ax.set_xlabel("Step", fontsize=10)
    ax.set_ylabel("Loss (log)", fontsize=10)
    ax.set_title("Loss vs. step", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, framealpha=0.9)
    ax.grid(True, which="both", alpha=0.25, lw=0.5)
    ax.set_facecolor("#fafafa")


def make_static_figure(all_results: dict):
    n_surfaces = len(SURFACES)
    fig, axes = plt.subplots(n_surfaces, 2, figsize=(16, 5.5 * n_surfaces))
    fig.patch.set_facecolor("white")

    for row, (sname, cfg) in enumerate(SURFACES.items()):
        X, Y, Z = surface_np(cfg["fn"], cfg["xlim"], cfg["ylim"])
        results = all_results[sname]

        _draw_surface_ax(axes[row, 0], X, Y, Z, cfg, sname, results)
        _draw_loss_ax(axes[row, 1], results)

        # shared legend on trajectory panel
        handles, labels = axes[row, 0].get_legend_handles_labels()
        axes[row, 0].legend(handles, labels, loc="upper left",
                            fontsize=8.5, framealpha=0.92,
                            edgecolor="gray", fancybox=True)

    fig.suptitle(
        "Optimizer Trajectories — Rosenbrock · Beale · Himmelblau",
        fontsize=15, fontweight="bold", y=1.002,
    )
    fig.tight_layout()
    out = OUT_DIR / "landscape_static.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n  Static figure -> {out}")


# -----------------------------------------------------------------------------
# 6.  PLOTLY INTERACTIVE HTML
# -----------------------------------------------------------------------------

MPL_DASH = {"solid": "solid", "dash": "dash", "dot": "dot"}

def make_interactive_html(all_results: dict):
    n_col = 2
    n_row = len(SURFACES)
    surface_names = list(SURFACES.keys())

    subplot_titles = []
    for sn in surface_names:
        subplot_titles += [f"{sn} — trajectories", f"{sn} — loss curve"]

    fig = make_subplots(
        rows=n_row, cols=n_col,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.06,
        vertical_spacing=0.07,
    )

    for row_i, (sname, cfg) in enumerate(SURFACES.items(), start=1):
        X, Y, Z = surface_np(cfg["fn"], cfg["xlim"], cfg["ylim"], n=200)
        log_z = cfg["log_z"]
        Z_plot = np.log1p(Z - Z.min()) if log_z else Z
        results = all_results[sname]

        # Contour background
        fig.add_trace(
            go.Contour(
                z=Z_plot, x=X[0], y=Y[:, 0],
                colorscale="RdYlBu_r",
                showscale=False,
                contours=dict(start=float(Z_plot.min()),
                              end=float(np.percentile(Z_plot, 97)),
                              size=float((np.percentile(Z_plot, 97) - Z_plot.min()) / 45)),
                opacity=0.88,
                showlegend=False,
                hoverinfo="skip",
            ),
            row=row_i, col=1,
        )

        # Trajectories
        for name, (traj, losses) in results.items():
            col = PALETTE[name]
            dsh = DASH[name]
            lw  = LW[name]
            show = row_i == 1  # only show legend once

            fig.add_trace(
                go.Scatter(
                    x=traj[:, 0], y=traj[:, 1],
                    mode="lines",
                    name=name,
                    legendgroup=name,
                    showlegend=show,
                    line=dict(color=col, width=lw, dash=dsh),
                    opacity=0.92,
                ),
                row=row_i, col=1,
            )
            # endpoint
            fig.add_trace(
                go.Scatter(
                    x=[traj[-1, 0]], y=[traj[-1, 1]],
                    mode="markers",
                    name=name,
                    legendgroup=name,
                    showlegend=False,
                    marker=dict(color=col, size=8, symbol="circle",
                                line=dict(color="white", width=1.5)),
                ),
                row=row_i, col=1,
            )

            # Loss curve
            fig.add_trace(
                go.Scatter(
                    x=list(range(len(losses))), y=losses,
                    mode="lines",
                    name=name,
                    legendgroup=name,
                    showlegend=False,
                    line=dict(color=col, width=lw, dash=dsh),
                    opacity=0.9,
                ),
                row=row_i, col=2,
            )

        # Minimum star + start dot
        mx, my = cfg["minimum"]
        sx, sy = cfg["start"]
        fig.add_trace(
            go.Scatter(
                x=[mx], y=[my], mode="markers",
                marker=dict(symbol="star", size=16, color="gold",
                            line=dict(color="black", width=1)),
                name="Minimum", showlegend=(row_i == 1), legendgroup="__min__",
            ),
            row=row_i, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[sx], y=[sy], mode="markers",
                marker=dict(symbol="circle-open", size=12, color="white",
                            line=dict(color="black", width=2)),
                name="Start", showlegend=(row_i == 1), legendgroup="__start__",
            ),
            row=row_i, col=1,
        )

        # Log-scale y for loss curves
        fig.update_yaxes(type="log", row=row_i, col=2)

    fig.update_layout(
        title=dict(
            text="<b>Optimizer Trajectories: Rosenbrock · Beale · Himmelblau</b>",
            font=dict(size=18),
            x=0.5,
        ),
        height=400 * n_row,
        width=1400,
        template="plotly_white",
        legend=dict(
            orientation="h", x=0.5, xanchor="center",
            y=-0.03, font=dict(size=12),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="lightgray", borderwidth=1,
        ),
        font=dict(family="Arial", size=12),
    )

    out = OUT_DIR / "landscape_interactive.html"
    fig.write_html(str(out))
    print(f"  Interactive HTML -> {out}")


# -----------------------------------------------------------------------------
# 7.  ANIMATED GIF
# -----------------------------------------------------------------------------

def make_gif(all_results: dict, n_frames: int = 80, fps: int = 12):
    """Animate trajectories across all 3 surfaces simultaneously."""
    surface_names = list(SURFACES.keys())

    # Pre-compute Z grids
    grids = {}
    for sname, cfg in SURFACES.items():
        X, Y, Z = surface_np(cfg["fn"], cfg["xlim"], cfg["ylim"], n=250)
        grids[sname] = (X, Y, Z)

    # Find max trajectory length
    max_len = max(
        len(res[0])
        for res in next(iter(all_results.values())).values()
    )
    frame_steps = np.linspace(1, max_len - 1, n_frames).astype(int)

    frames_bytes = []

    for fi, step in enumerate(frame_steps):
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.patch.set_facecolor("#111111")

        for ax, sname in zip(axes, surface_names):
            cfg = SURFACES[sname]
            X, Y, Z = grids[sname]
            log_z = cfg["log_z"]
            Z_plot = np.log1p(Z - Z.min()) if log_z else Z
            results = all_results[sname]

            levels = np.linspace(Z_plot.min(), np.percentile(Z_plot, 97), 50)
            ax.contourf(X, Y, Z_plot, levels=levels, cmap="RdYlBu_r", alpha=0.85, extend="max")
            ax.contour(X, Y, Z_plot, levels=20, colors="white", linewidths=0.15, alpha=0.12)

            for name, (traj, _) in results.items():
                col = PALETTE[name]
                lw  = LW[name]
                n = min(step, len(traj) - 1)
                ax.plot(traj[:n+1, 0], traj[:n+1, 1],
                        color=col, lw=lw * 1.1, alpha=0.9)
                ax.scatter(traj[n, 0], traj[n, 1],
                           s=50, c=col, edgecolors="white", linewidths=0.8, zorder=7)

            # minimum star
            mx, my = cfg["minimum"]
            ax.scatter(mx, my, s=220, marker="*", c="gold",
                       edgecolors="black", linewidths=1, zorder=10)

            ax.set_xlim(cfg["xlim"]); ax.set_ylim(cfg["ylim"])
            ax.set_title(sname, color="white", fontsize=13, fontweight="bold", pad=6)
            ax.set_facecolor("#111111")
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_edgecolor("#444444")

        # legend on bottom
        legend_patches = [
            Line2D([0], [0], color=PALETTE[n], lw=2.5, label=n)
            for n in PALETTE
        ]
        fig.legend(
            handles=legend_patches,
            loc="lower center", ncol=6,
            fontsize=10, framealpha=0.2,
            labelcolor="white",
            bbox_to_anchor=(0.5, -0.03),
        )

        fig.suptitle(
            f"Optimizer Trajectories — Step {step}/{max_len - 1}",
            color="white", fontsize=14, fontweight="bold",
        )
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        buf.seek(0)
        frames_bytes.append(imageio.imread(buf))
        plt.close(fig)

        if (fi + 1) % 20 == 0:
            print(f"  GIF frame {fi+1}/{n_frames}", end="\r")

    out = OUT_DIR / "landscape_trajectories.gif"
    imageio.mimsave(str(out), frames_bytes, fps=fps, loop=0)
    print(f"\n  GIF ({n_frames} frames) -> {out}")


# -----------------------------------------------------------------------------
# 8.  MAIN
# -----------------------------------------------------------------------------

def main():
    torch.manual_seed(42)
    np.random.seed(42)

    all_results: dict[str, dict] = {}

    for sname, cfg in SURFACES.items():
        print(f"\n{'='*60}")
        print(f"  Surface: {sname}   start={cfg['start']}   min={cfg['minimum']}")
        print(f"{'='*60}")
        all_results[sname] = run_all(sname, cfg)

    print("\n  Generating static figure…")
    make_static_figure(all_results)

    print("  Generating interactive HTML…")
    make_interactive_html(all_results)

    print("  Generating GIF…")
    make_gif(all_results, n_frames=80, fps=12)

    print("\n  Done. All outputs written to:", OUT_DIR)


if __name__ == "__main__":
    main()
