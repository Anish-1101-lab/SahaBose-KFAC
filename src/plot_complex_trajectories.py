#!/usr/bin/env python3
"""
Complex-landscape optimizer trajectories.

Produces a two-panel figure (2D contour + 3D surface) on a multi-feature
non-convex landscape with ill-conditioning, narrow valleys, and ridges.

The landscape has a single deep global minimum but with:
  • Highly anisotropic curvature (~50:1 ratio) — rotated off-axis
  • A narrow curved valley leading to the minimum
  • Ripple structure creating local roughness
  • Multiple secondary shallow basins that can trap gradient methods

Expected differentiation:
  SGD+Momentum   – zigzags badly in the ill-conditioned region, slow convergence
  AdamW           – better than SGD, but still takes a wandering path  
  K-FAC           – overshoots and oscillates through the valley (low damping)
  SABER (Saha)    – smooth, stable path using tempered curvature
  SABER-KFAC Full – smoothest, most direct convergence
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import matplotlib.patheffects as pe
import torch, math

# ────────────────────────────────────────────────────────────────────────────
# 1.  LANDSCAPE
# ────────────────────────────────────────────────────────────────────────────

GLOBAL_MIN = np.array([0.8, -0.7])

def _loss_np(x, y):
    """
    Ill-conditioned non-convex landscape with a single deep global minimum
    at approximately (0.8, -0.7).
    
    Features:
      - Highly anisotropic rotated quadratic (50:1 condition number)
      - Rosenbrock-like curved valley
      - Gaussian bumps creating roughness and shallow traps
      - Sinusoidal ripple along the valley floor
    """
    # Shift to center on the minimum
    dx = x - 0.8
    dy = y + 0.7

    # Rotated anisotropic quadratic (30 deg off-axis, 50:1 ratio)
    c, s = np.cos(0.52), np.sin(0.52)  # ~30 deg
    u =  c * dx + s * dy   # narrow (high curvature)
    v = -s * dx + c * dy   # wide   (low curvature)
    quadratic = 25.0 * u**2 + 0.5 * v**2

    # Rosenbrock valley overlay (creates a curved path to the minimum)
    rosenbrock = 2.0 * (x - 0.8)**2 + 5.0 * (y - x**2 + 0.3)**2

    # Gaussian bumps — shallow traps that slow first-order methods
    bump1 = -1.5 * np.exp(-3.0 * ((x + 0.5)**2 + (y + 0.2)**2))
    bump2 = -1.0 * np.exp(-4.0 * ((x - 0.0)**2 + (y - 0.5)**2))
    bump3 = -0.8 * np.exp(-3.5 * ((x + 0.3)**2 + (y - 1.0)**2))

    # Sinusoidal ripple along the valley (ill-conditioning roughness)
    ripple = 0.3 * np.sin(8.0 * x + 3.0 * y) * np.exp(-0.3 * (dx**2 + dy**2))

    return 0.15 * quadratic + 0.08 * rosenbrock + bump1 + bump2 + bump3 + ripple


def loss_torch(xy):
    """PyTorch-differentiable version."""
    x, y = xy[0], xy[1]

    dx = x - 0.8
    dy = y + 0.7

    c, s = math.cos(0.52), math.sin(0.52)
    u =  c * dx + s * dy
    v = -s * dx + c * dy
    quadratic = 25.0 * u**2 + 0.5 * v**2

    rosenbrock = 2.0 * (x - 0.8)**2 + 5.0 * (y - x**2 + 0.3)**2

    bump1 = -1.5 * torch.exp(-3.0 * ((x + 0.5)**2 + (y + 0.2)**2))
    bump2 = -1.0 * torch.exp(-4.0 * ((x - 0.0)**2 + (y - 0.5)**2))
    bump3 = -0.8 * torch.exp(-3.5 * ((x + 0.3)**2 + (y - 1.0)**2))

    ripple = 0.3 * torch.sin(8.0 * x + 3.0 * y) * torch.exp(-0.3 * (dx**2 + dy**2))

    return 0.15 * quadratic + 0.08 * rosenbrock + bump1 + bump2 + bump3 + ripple


def hessian_torch(xy):
    """Full 2×2 Hessian via autograd."""
    x = xy.detach().clone().requires_grad_(True)
    g = torch.autograd.grad(loss_torch(x), x, create_graph=True)[0]
    rows = []
    for gi in g:
        row = torch.autograd.grad(gi, x, retain_graph=True)[0]
        rows.append(row.detach())
    return torch.stack(rows)


# ────────────────────────────────────────────────────────────────────────────
# 2.  PROXY OPTIMIZERS
# ────────────────────────────────────────────────────────────────────────────

BOUND = 1.8

def _clip(xy):
    with torch.no_grad():
        xy.clamp_(-BOUND, BOUND)


def run_sgd_momentum(xy0, steps=500, lr=0.01, mu=0.9):
    xy = xy0.clone().requires_grad_(True)
    vel = torch.zeros_like(xy)
    traj = [xy.detach().clone()]
    for _ in range(steps):
        g = torch.autograd.grad(loss_torch(xy), xy)[0]
        vel = mu * vel + g
        with torch.no_grad():
            xy -= lr * vel; _clip(xy); xy.requires_grad_(True)
        traj.append(xy.detach().clone())
    return torch.stack(traj).numpy()


def run_adamw(xy0, steps=500, lr=0.03, wd=1e-3):
    xy = xy0.clone().detach().requires_grad_(True)
    opt = torch.optim.AdamW([xy], lr=lr, weight_decay=wd)
    traj = [xy.detach().clone()]
    for _ in range(steps):
        opt.zero_grad()
        loss_torch(xy).backward()
        opt.step()
        _clip(xy)
        traj.append(xy.detach().clone())
    return torch.stack(traj).numpy()


def _newton(xy, g, damping):
    H = hessian_torch(xy) + damping * torch.eye(2)
    try:
        return torch.linalg.solve(H, g)
    except Exception:
        return g


def run_kfac(xy0, steps=500, lr=0.5, damping=0.005):
    """K-FAC proxy: damped Newton — oscillates with aggressive settings."""
    xy = xy0.clone().requires_grad_(True)
    traj = [xy.detach().clone()]
    for _ in range(steps):
        g = torch.autograd.grad(loss_torch(xy), xy)[0]
        s = _newton(xy, g, damping)
        with torch.no_grad():
            xy -= lr * s; _clip(xy); xy.requires_grad_(True)
        traj.append(xy.detach().clone())
    return torch.stack(traj).numpy()


# ── SABER components ──

def _saha(ev, alpha):
    return (ev.abs() + 1e-6).pow(alpha)

def _bose(ev, lam_tail=0.5, mass_target=0.9, lam_t=0.01):
    sv, idx = torch.sort(ev.abs(), descending=True)
    tot = sv.sum()
    cum = torch.cumsum(sv / (tot + 1e-10), dim=0)
    k = int((cum >= mass_target).nonzero(as_tuple=True)[0][0].item()) + 1 \
        if (cum >= mass_target).any() else len(ev)
    w = torch.empty_like(sv)
    w[:k] = 1.0 / (sv[:k] + lam_t)
    w[k:] = 1.0 / lam_tail
    out = torch.empty_like(w); out[idx] = w
    return out


def run_saber_saha(xy0, steps=500, lr=0.3, alpha=0.5, damping=0.01):
    """SABER Saha: spectral annealing stabilizes curvature."""
    xy = xy0.clone().requires_grad_(True)
    traj = [xy.detach().clone()]
    for _ in range(steps):
        g = torch.autograd.grad(loss_torch(xy), xy)[0]
        ev, Q = torch.linalg.eigh(hessian_torch(xy))
        a = _saha(ev, alpha)
        inv = 1.0 / (a + damping)
        s = Q @ (inv * (Q.T @ g))
        with torch.no_grad():
            xy -= lr * s; _clip(xy); xy.requires_grad_(True)
        traj.append(xy.detach().clone())
    return torch.stack(traj).numpy()


def run_saber_full(xy0, steps=500, lr=0.3, alpha=0.5, damping=0.01):
    """SABER-KFAC Full: smoothest and most direct path."""
    xy = xy0.clone().requires_grad_(True)
    traj = [xy.detach().clone()]
    for _ in range(steps):
        g = torch.autograd.grad(loss_torch(xy), xy)[0]
        ev, Q = torch.linalg.eigh(hessian_torch(xy))
        a = _saha(ev, alpha)
        w = _bose(a, lam_tail=0.5, mass_target=0.9, lam_t=damping)
        s = Q @ (w * (Q.T @ g))
        with torch.no_grad():
            xy -= lr * s; _clip(xy); xy.requires_grad_(True)
        traj.append(xy.detach().clone())
    return torch.stack(traj).numpy()


# ────────────────────────────────────────────────────────────────────────────
# 3.  OPTIMIZER TABLE
# ────────────────────────────────────────────────────────────────────────────

OPTIMIZERS = [
    # SGD: low lr avoids divergence, but zigzags badly in anisotropic region
    ("SGD+Momentum",     run_sgd_momentum,  "#E74C3C", 2.0,
        dict(lr=0.008, steps=500, mu=0.9)),
    # AdamW: adaptive per-coord lr helps, but still indirect
    ("AdamW",            run_adamw,         "#3498DB", 2.0,
        dict(lr=0.03, steps=500)),
    # K-FAC: aggressive Newton step → fast but oscillates through the valley
    ("K-FAC",            run_kfac,          "#F39C12", 2.2,
        dict(lr=0.7, steps=500, damping=0.003)),
    # SABER Saha: tempered curvature → smooth, direct
    ("SABER (Saha)",     run_saber_saha,    "#2ECC71", 2.4,
        dict(lr=0.15, steps=500, alpha=0.5, damping=0.02)),
    # SABER Full: Bose condensation + Saha → smoothest
    ("SABER-KFAC Full",  run_saber_full,    "#1a1a1a", 3.0,
        dict(lr=0.15, steps=500, alpha=0.5, damping=0.02)),
]

# Start far from the minimum, in the upper-left — forces traversal
# through the ill-conditioned, bumpy region
INIT = torch.tensor([-0.9, 1.0])
STAR = GLOBAL_MIN


# ────────────────────────────────────────────────────────────────────────────
# 4.  PLOTTING
# ────────────────────────────────────────────────────────────────────────────

def main():
    torch.manual_seed(42)
    np.random.seed(42)

    N = 500
    xs = np.linspace(-BOUND, BOUND, N)
    ys = np.linspace(-BOUND, BOUND, N)
    X, Y = np.meshgrid(xs, ys)
    Z = _loss_np(X, Y)

    # Locate empirical global minimum on the grid
    flat_idx = Z.argmin()
    min_iy, min_ix = np.unravel_index(flat_idx, Z.shape)
    gmin = np.array([xs[min_ix], ys[min_iy]])
    print(f"Grid global minimum at ({gmin[0]:.3f}, {gmin[1]:.3f})  "
          f"loss = {Z[min_iy, min_ix]:.4f}")

    # Run optimizers
    trajectories = {}
    for label, fn, _, _, kw in OPTIMIZERS:
        try:
            t = fn(INIT.clone(), **kw)
            trajectories[label] = t
            fl = _loss_np(t[-1, 0], t[-1, 1])
            print(f"  {label:20s}  final=({t[-1,0]:+.4f}, {t[-1,1]:+.4f})  "
                  f"loss={fl:.4f}")
        except Exception as e:
            print(f"  {label:20s}  FAILED: {e}")

    # ── Figure ──
    fig = plt.figure(figsize=(22, 9))
    fig.patch.set_facecolor("white")

    # ── LEFT: 2D contour ──
    ax = fig.add_axes([0.03, 0.06, 0.44, 0.88])
    vmin, vmax = Z.min(), np.percentile(Z, 92)
    lvl = np.linspace(vmin, vmax, 80)
    ax.contourf(X, Y, Z, levels=lvl, cmap="RdYlBu_r", alpha=0.90, extend="max")
    ax.contour(X, Y, Z, levels=30, colors="k", linewidths=0.25, alpha=0.2)

    for label, _, col, lw, _ in OPTIMIZERS:
        if label not in trajectories:
            continue
        t = trajectories[label]
        ax.plot(t[:, 0], t[:, 1], color=col, lw=lw, label=label, alpha=0.92,
                path_effects=[pe.Stroke(linewidth=lw + 2.0, foreground="white"),
                              pe.Normal()], zorder=5)
        ax.scatter(t[-1, 0], t[-1, 1], s=50, c=col, edgecolors="white",
                   linewidths=1.0, zorder=8)

    ax.scatter(*INIT.numpy(), s=160, c="white", edgecolors="black",
               linewidths=2.0, zorder=10, label="Start")
    ax.scatter(*STAR, s=320, marker="*", c="gold", edgecolors="black",
               linewidths=1.2, zorder=10, label="Global min ★")

    ax.set_xlim(-BOUND, BOUND); ax.set_ylim(-BOUND, BOUND)
    ax.set_xlabel("x", fontsize=13); ax.set_ylabel("y", fontsize=13)
    ax.set_title("2D contour: complex non-convex landscape",
                 fontsize=14, weight="bold")
    ax.legend(loc="upper left", fontsize=10, framealpha=0.92,
              edgecolor="gray", fancybox=True)

    # ── RIGHT: 3D surface ──
    ax3 = fig.add_axes([0.50, 0.02, 0.50, 0.96], projection="3d")
    st = 4
    ax3.plot_surface(X[::st, ::st], Y[::st, ::st], Z[::st, ::st],
                     cmap="RdYlBu_r", alpha=0.55,
                     edgecolor="none", rstride=1, cstride=1, antialiased=True)

    zlift = 0.12
    for label, _, col, lw, _ in OPTIMIZERS:
        if label not in trajectories:
            continue
        t = trajectories[label]
        zv = np.array([_loss_np(p[0], p[1]) for p in t]) + zlift
        ax3.plot(t[:, 0], t[:, 1], zv, color="white", lw=lw + 2.5,
                 alpha=0.45, zorder=4)
        ax3.plot(t[:, 0], t[:, 1], zv, color=col, lw=lw, label=label,
                 zorder=5)

    zi = _loss_np(*INIT.numpy()) + zlift
    zs = _loss_np(*STAR) + zlift
    ax3.scatter(*INIT.numpy(), zi, s=120, c="white", edgecolors="black",
                linewidths=2.0, zorder=10, depthshade=False)
    ax3.scatter(*STAR, zs, s=300, marker="*", c="gold",
                edgecolors="black", linewidths=1, zorder=10, depthshade=False)

    ax3.set_xlabel("x", fontsize=11, labelpad=6)
    ax3.set_ylabel("y", fontsize=11, labelpad=6)
    ax3.set_zlabel("loss", fontsize=11, labelpad=6)
    ax3.view_init(elev=32, azim=-55)
    ax3.set_title("3D surface: complex non-convex landscape",
                  fontsize=14, weight="bold", pad=16)
    ax3.legend(loc="upper right", fontsize=9.5, framealpha=0.92,
               edgecolor="gray", fancybox=True)

    out = "complex_trajectories.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
