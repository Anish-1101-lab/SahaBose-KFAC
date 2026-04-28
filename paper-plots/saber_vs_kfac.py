#!/usr/bin/env python3
"""
SABER-KFAC vs plain KFAC on 2D loss surfaces.

Shows four side-by-side comparisons on each of three surfaces:
  - KFAC trajectory             (plain damped natural gradient)
  - KFAC + SAHA only            (spectral shaping, no BOSE split)
  - EKFAC                       (eigenbasis diagonal scaling)
  - SABER-KFAC                  (SAHA + BOSE + warm-up schedule)

Also plots spectral weight distributions at several steps.

Outputs (paper-plots/):
  saber_vs_kfac_trajectories.png   — 3×4 grid of contour + trajectory panels
  saber_vs_kfac_spectral.png       — spectral weight comparison across steps
"""

from __future__ import annotations

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from pathlib import Path
import torch

OUT_DIR = Path(__file__).parent


# -----------------------------------------------------------------------------
# 1.  SURFACES  (same as landscape_comparison.py)
# -----------------------------------------------------------------------------

def rosenbrock(x, y):
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

def beale(x, y):
    return (1.5 - x + x*y)**2 + (2.25 - x + x*y**2)**2 + (2.625 - x + x*y**3)**2

def himmelblau(x, y):
    return (x**2 + y - 11)**2 + (x + y**2 - 4)**2


SURFACES = {
    "Rosenbrock": dict(fn=rosenbrock, minimum=(1.0, 1.0),  start=(-1.0, 0.8),
                       xlim=(-2.0, 2.0),  ylim=(-0.5, 2.5), log_z=True),
    "Beale":      dict(fn=beale,      minimum=(3.0, 0.5),  start=(1.0, 1.5),
                       xlim=(-2.0, 4.5),  ylim=(-1.5, 3.5), log_z=True),
    "Himmelblau": dict(fn=himmelblau, minimum=(3.0, 2.0),  start=(0.0, 0.0),
                       xlim=(-4.0, 5.0),  ylim=(-3.5, 5.5), log_z=False),
}


def surface_np(fn, xlim, ylim, n=280):
    xs = np.linspace(xlim[0], xlim[1], n)
    ys = np.linspace(ylim[0], ylim[1], n)
    X, Y = np.meshgrid(xs, ys)
    with torch.no_grad():
        Z = fn(torch.tensor(X, dtype=torch.float32),
               torch.tensor(Y, dtype=torch.float32)).numpy()
    return X, Y, Z


# -----------------------------------------------------------------------------
# 2.  KFAC-FAMILY OPTIMIZERS
# -----------------------------------------------------------------------------

class _Base2D:
    def __init__(self, x0):
        self.x = x0.float().clone()
    def step(self, grad): raise NotImplementedError
    @property
    def pos(self): return self.x.detach().numpy()


class KFAC2D(_Base2D):
    """Plain KFAC: damped empirical Fisher natural gradient."""
    def __init__(self, x0, lr=0.1, damping=0.05, decay=0.9):
        super().__init__(x0)
        self.lr, self.damping, self.decay = lr, damping, decay
        self.F = None
        self.spectral_log: list[np.ndarray] = []

    def step(self, grad):
        g = grad.unsqueeze(1)
        F_new = g @ g.T
        self.F = F_new if self.F is None else self.decay * self.F + (1 - self.decay) * F_new
        F_damp = self.F + self.damping * torch.eye(2)
        evals, evecs = torch.linalg.eigh(F_damp)
        weights = 1.0 / evals.clamp_min(1e-8)
        self.spectral_log.append(weights.detach().numpy())
        ng = evecs @ (weights * (evecs.T @ grad))
        self.x = self.x - self.lr * ng


class KFAC_SAHA(_Base2D):
    """KFAC + SAHA spectral shaping only (no BOSE split)."""
    def __init__(self, x0, lr=0.1, damping=0.05, decay=0.9,
                 alpha_min=0.3, alpha_max=1.0, warmup=50):
        super().__init__(x0)
        self.lr, self.damping, self.decay = lr, damping, decay
        self.alpha_min, self.alpha_max, self.warmup = alpha_min, alpha_max, warmup
        self.F = None
        self.t = 0
        self.spectral_log: list[np.ndarray] = []

    def _alpha(self):
        if self.t >= self.warmup or self.warmup == 0:
            return self.alpha_max
        phase = self.t / self.warmup * math.pi
        return self.alpha_min + (self.alpha_max - self.alpha_min) * 0.5 * (1 - math.cos(phase))

    def step(self, grad):
        self.t += 1
        g = grad.unsqueeze(1)
        F_new = g @ g.T
        self.F = F_new if self.F is None else self.decay * self.F + (1 - self.decay) * F_new
        F_sym = 0.5 * (self.F + self.F.T) + self.damping * torch.eye(2)
        evals, evecs = torch.linalg.eigh(F_sym)
        evals = evals.clamp_min(1e-8)
        alpha = self._alpha()
        shaped = (evals + 1e-6).pow(alpha)
        weights = 1.0 / (shaped + self.damping)
        self.spectral_log.append(weights.detach().numpy())
        ng = evecs @ (weights * (evecs.T @ grad))
        self.x = self.x - self.lr * ng


class EKFAC2D(_Base2D):
    """EKFAC: eigenbasis of Fisher + diagonal second-moment scaling."""
    def __init__(self, x0, lr=0.1, damping=0.05, decay=0.9, diag_decay=0.95):
        super().__init__(x0)
        self.lr, self.damping, self.decay, self.diag_decay = lr, damping, decay, diag_decay
        self.F = None
        self.kfe_diag = None
        self.spectral_log: list[np.ndarray] = []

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
        weights = 1.0 / denom
        self.spectral_log.append(weights.detach().numpy())
        self.x = self.x - self.lr * (Q @ (g_kfe / denom))


class SABER2D(_Base2D):
    """SABER-KFAC: SAHA + BOSE + cosine warmup."""
    def __init__(self, x0, lr=0.1, damping=0.04, lp_tail=0.5, mass_target=0.85,
                 alpha_min=0.3, alpha_max=1.0, warmup=50, decay=0.9):
        super().__init__(x0)
        self.lr, self.damping, self.lp_tail = lr, damping, lp_tail
        self.mass_target = mass_target
        self.alpha_min, self.alpha_max, self.warmup = alpha_min, alpha_max, warmup
        self.decay = decay
        self.F = None
        self.t = 0
        self.spectral_log: list[np.ndarray] = []

    def _alpha(self):
        if self.t >= self.warmup or self.warmup == 0:
            return self.alpha_max
        phase = self.t / self.warmup * math.pi
        return self.alpha_min + (self.alpha_max - self.alpha_min) * 0.5 * (1 - math.cos(phase))

    def _saha(self, ev, alpha):
        return (ev + 1e-6).pow(alpha)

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
            evals, evecs = torch.linalg.eigh(F_sym)
        except Exception:
            self.x = self.x - self.lr * grad
            return
        evals = evals.clamp_min(1e-8)
        shaped = self._saha(evals, self._alpha())
        w = self._bose(shaped)
        self.spectral_log.append(w.detach().numpy())
        self.x = self.x - self.lr * (evecs @ (w * (evecs.T @ grad)))


OPTIMIZERS_CFG = {
    "KFAC":          {"color": "#F39C12", "lw": 2.0, "label": "KFAC"},
    "KFAC+SAHA":     {"color": "#E67E22", "lw": 2.0, "label": "KFAC + SAHA"},
    "EKFAC":         {"color": "#1ABC9C", "lw": 2.0, "label": "EKFAC"},
    "SABER-KFAC":    {"color": "#2ECC71", "lw": 2.8, "label": "SABER-KFAC"},
}


def _make_opt(name, x0, surface_name):
    if surface_name == "Rosenbrock":
        return {
            "KFAC":       KFAC2D(x0, lr=0.12, damping=0.05),
            "KFAC+SAHA":  KFAC_SAHA(x0, lr=0.12, damping=0.05, warmup=30),
            "EKFAC":      EKFAC2D(x0, lr=0.12, damping=0.05),
            "SABER-KFAC": SABER2D(x0, lr=0.15, damping=0.04, warmup=30),
        }[name]
    elif surface_name == "Beale":
        return {
            "KFAC":       KFAC2D(x0, lr=0.15, damping=0.05),
            "KFAC+SAHA":  KFAC_SAHA(x0, lr=0.15, damping=0.05, warmup=30),
            "EKFAC":      EKFAC2D(x0, lr=0.15, damping=0.05),
            "SABER-KFAC": SABER2D(x0, lr=0.18, damping=0.04, warmup=30),
        }[name]
    else:  # Himmelblau
        return {
            "KFAC":       KFAC2D(x0, lr=0.2, damping=0.05),
            "KFAC+SAHA":  KFAC_SAHA(x0, lr=0.2, damping=0.05, warmup=20),
            "EKFAC":      EKFAC2D(x0, lr=0.2, damping=0.05),
            "SABER-KFAC": SABER2D(x0, lr=0.25, damping=0.04, warmup=20),
        }[name]


# -----------------------------------------------------------------------------
# 3.  RUN
# -----------------------------------------------------------------------------

N_STEPS = 400

def run_all_kfac(surface_name, cfg, n_steps=N_STEPS):
    results = {}
    fn = cfg["fn"]
    x0 = torch.tensor(cfg["start"], dtype=torch.float32)
    xlim, ylim = cfg["xlim"], cfg["ylim"]

    for name in OPTIMIZERS_CFG:
        opt = _make_opt(name, x0.clone(), surface_name)
        traj = [opt.pos.copy()]
        losses = []
        with torch.no_grad():
            xt = torch.tensor(opt.pos, dtype=torch.float32)
            losses.append(fn(xt[0], xt[1]).item())

        for _ in range(n_steps):
            x = opt.x.detach().clone().requires_grad_(True)
            loss = fn(x[0], x[1])
            loss.backward()
            grad = x.grad.detach().clone()
            gnorm = grad.norm()
            if gnorm > 15.0:
                grad = grad * 15.0 / gnorm
            opt.step(grad)
            opt.x[0] = opt.x[0].clamp(xlim[0], xlim[1])
            opt.x[1] = opt.x[1].clamp(ylim[0], ylim[1])
            traj.append(opt.pos.copy())
            with torch.no_grad():
                xt = torch.tensor(opt.pos, dtype=torch.float32)
                losses.append(fn(xt[0], xt[1]).item())

        results[name] = (np.array(traj), np.array(losses), opt.spectral_log)
        print(f"  {name:12s}  final=({traj[-1][0]:+.4f},{traj[-1][1]:+.4f})  "
              f"loss={losses[-1]:.4e}")

    return results


# -----------------------------------------------------------------------------
# 4.  TRAJECTORY COMPARISON FIGURE
# -----------------------------------------------------------------------------

def make_trajectory_figure(all_results):
    surface_names = list(SURFACES.keys())
    n_surf = len(surface_names)

    # rows = surfaces, cols = [contour + loss]
    fig, axes = plt.subplots(n_surf, 2, figsize=(16, 5.5 * n_surf))
    fig.patch.set_facecolor("white")

    for row, sname in enumerate(surface_names):
        cfg = SURFACES[sname]
        X, Y, Z = surface_np(cfg["fn"], cfg["xlim"], cfg["ylim"])
        log_z = cfg["log_z"]
        Z_plot = np.log1p(Z - Z.min()) if log_z else Z
        results = all_results[sname]

        ax_c = axes[row, 0]  # contour
        ax_l = axes[row, 1]  # loss

        levels = np.linspace(Z_plot.min(), np.percentile(Z_plot, 97), 60)
        ax_c.contourf(X, Y, Z_plot, levels=levels, cmap="RdYlBu_r", alpha=0.88, extend="max")
        ax_c.contour(X, Y, Z_plot, levels=25, colors="k", linewidths=0.2, alpha=0.18)

        for name, (traj, losses, _) in results.items():
            ocfg = OPTIMIZERS_CFG[name]
            col = ocfg["color"]
            lw  = ocfg["lw"]
            lbl = ocfg["label"]
            ax_c.plot(
                traj[:, 0], traj[:, 1],
                color=col, lw=lw, alpha=0.92, label=lbl,
                path_effects=[
                    pe.Stroke(linewidth=lw + 2.5, foreground="white"),
                    pe.Normal(),
                ],
                zorder=5,
            )
            ax_c.scatter(traj[-1, 0], traj[-1, 1], s=50, c=col,
                         edgecolors="white", linewidths=0.8, zorder=7)
            ax_l.semilogy(losses, color=col, lw=lw, alpha=0.9, label=lbl)

        mx, my = float(cfg["minimum"][0]), float(cfg["minimum"][1])  # type: ignore[index]
        sx, sy = float(cfg["start"][0]), float(cfg["start"][1])  # type: ignore[index]
        ax_c.scatter(mx, my, s=320, marker="*", c="gold",
                     edgecolors="black", linewidths=1.2, zorder=10)
        ax_c.scatter(sx, sy, s=180, c="white", edgecolors="black",
                     linewidths=2.0, zorder=10)

        ax_c.set_xlim(cfg["xlim"]); ax_c.set_ylim(cfg["ylim"])
        ax_c.set_xlabel("x", fontsize=11); ax_c.set_ylabel("y", fontsize=11)
        ax_c.set_title(f"{sname} — trajectories", fontsize=12, fontweight="bold")
        ax_c.set_facecolor("#0d0d0d")
        ax_c.legend(loc="upper left", fontsize=8.5, framealpha=0.92,
                    edgecolor="gray", fancybox=True)

        ax_l.set_xlabel("Step", fontsize=10)
        ax_l.set_ylabel("Loss (log)", fontsize=10)
        ax_l.set_title(f"{sname} — loss vs step", fontsize=12, fontweight="bold")
        ax_l.legend(fontsize=9, framealpha=0.9)
        ax_l.grid(True, which="both", alpha=0.25, lw=0.5)
        ax_l.set_facecolor("#fafafa")

    fig.suptitle(
        "KFAC vs KFAC+SAHA vs EKFAC vs SABER-KFAC",
        fontsize=15, fontweight="bold", y=1.002,
    )
    fig.tight_layout()
    out = OUT_DIR / "saber_vs_kfac_trajectories.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n  Trajectory figure -> {out}")


# -----------------------------------------------------------------------------
# 5.  SPECTRAL WEIGHT FIGURE
# -----------------------------------------------------------------------------

def make_spectral_figure(all_results):
    """Show how spectral weights evolve over training for each variant."""
    surface_names = list(SURFACES.keys())
    snap_steps = [0, 10, 30, 100, 200, 399]

    fig, axes = plt.subplots(len(surface_names), len(snap_steps),
                             figsize=(16, 4.5 * len(surface_names)))
    fig.patch.set_facecolor("white")

    for row, sname in enumerate(surface_names):
        results = all_results[sname]
        for col_i, step in enumerate(snap_steps):
            ax = axes[row, col_i]
            for name, (_, _, spectral_log) in results.items():
                ocfg = OPTIMIZERS_CFG[name]
                if step >= len(spectral_log):
                    s = spectral_log[-1] if spectral_log else np.array([0.0, 0.0])
                else:
                    s = spectral_log[step]
                xs = np.arange(1, len(s) + 1)
                ax.bar(
                    xs + list(OPTIMIZERS_CFG.keys()).index(name) * 0.18,
                    s, width=0.16,
                    color=ocfg["color"], alpha=0.85,
                    label=ocfg["label"] if row == 0 and col_i == 0 else "",
                )

            ax.set_title(
                f"Step {step}" if row == 0 else f"Step {step}",
                fontsize=9, fontweight="bold",
            )
            ax.set_xticks([1, 2])
            ax.set_xticklabels([r"$\lambda_1$", r"$\lambda_2$"], fontsize=9)
            ax.set_ylabel("Spectral weight" if col_i == 0 else "", fontsize=8)
            ax.set_facecolor("#fafafa")
            ax.grid(axis="y", alpha=0.3, lw=0.5)
            if row == 0 and col_i == len(snap_steps) - 1:
                ax.legend(fontsize=7, loc="upper right", framealpha=0.9)

        axes[row, 0].set_ylabel(f"{sname}\nSpectral weight", fontsize=9, fontweight="bold")

    fig.suptitle(
        "Spectral Weight Distribution: KFAC variants over training",
        fontsize=14, fontweight="bold",
    )
    fig.tight_layout()
    out = OUT_DIR / "saber_vs_kfac_spectral.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Spectral figure -> {out}")


# -----------------------------------------------------------------------------
# 6.  MAIN
# -----------------------------------------------------------------------------

def main():
    torch.manual_seed(42)
    np.random.seed(42)

    all_results = {}

    for sname, cfg in SURFACES.items():
        print(f"\n{'='*60}")
        print(f"  Surface: {sname}")
        print(f"{'='*60}")
        all_results[sname] = run_all_kfac(sname, cfg)

    make_trajectory_figure(all_results)
    make_spectral_figure(all_results)

    print("\n  Done. All outputs written to:", OUT_DIR)


if __name__ == "__main__":
    main()
