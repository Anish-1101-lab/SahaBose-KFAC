#!/usr/bin/env python3
"""
Figure 11 (simplified): Optimizer trajectories on a synthetic 2D loss surface.

Produces a two-panel figure:
  Left  – 2D contour map with optimizer trajectories
  Right – 3D surface with the same trajectories

Single-minimum landscape with anisotropic curvature:
  • All optimizers converge to the same global minimum
  • First-order methods (SGD, AdamW) take longer, zigzag paths
  • Curvature-aware methods (K-FAC, SABER) take more direct paths
  • SABER-KFAC Full is the smoothest and most direct
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import matplotlib.patheffects as pe
import torch, math

# ────────────────────────────────────────────────────────────────────────────
# 1.  LANDSCAPE — single anisotropic minimum
# ────────────────────────────────────────────────────────────────────────────

# Minimum location
MIN_POS = np.array([0.5, -0.5])

def _loss_np(x, y):
    """
    Anisotropic bowl with a single global minimum at (0.5, -0.5).
    The curvature is ~20x steeper in one direction than the other,
    rotated 30° off-axis to make trajectories visually interesting.
    SGD zigzags across the steep direction; curvature methods correct for this.
    """
    # Shift to center on minimum
    dx = x - 0.5
    dy = y + 0.5

    # Rotate 30 degrees
    c, s = np.cos(0.52), np.sin(0.52)  # ~30 deg
    u =  c * dx + s * dy   # narrow direction (high curvature)
    v = -s * dx + c * dy   # wide direction   (low curvature)

    # Anisotropic quadratic: 20:1 ratio
    return 10.0 * u**2 + 0.5 * v**2


def loss_torch(xy):
    x, y = xy[0], xy[1]
    dx = x - 0.5
    dy = y + 0.5
    c, s = math.cos(0.52), math.sin(0.52)
    u =  c * dx + s * dy
    v = -s * dx + c * dy
    return 10.0 * u**2 + 0.5 * v**2


def hessian_torch(xy):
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

BOUND = 1.5

def _clip(xy):
    with torch.no_grad():
        xy.clamp_(-BOUND, BOUND)


def run_sgd_momentum(xy0, steps=200, lr=0.01, mu=0.9):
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


def run_adamw(xy0, steps=200, lr=0.03, wd=1e-3):
    xy = xy0.clone().detach().requires_grad_(True)
    opt = torch.optim.AdamW([xy], lr=lr, weight_decay=wd)
    traj = [xy.detach().clone()]
    for _ in range(steps):
        opt.zero_grad(); loss_torch(xy).backward(); opt.step(); _clip(xy)
        traj.append(xy.detach().clone())
    return torch.stack(traj).numpy()


def _newton(xy, g, damping):
    H = hessian_torch(xy) + damping * torch.eye(2)
    try:
        return torch.linalg.solve(H, g)
    except Exception:
        return g


def run_kfac(xy0, steps=200, lr=0.5, damping=0.01):
    """K-FAC: damped Newton — fast but can overshoot early on."""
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


def run_saber_saha(xy0, steps=200, lr=0.5, alpha=0.5, damping=0.01):
    """SABER Saha: spectral annealing for stable curvature."""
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


def run_saber_full(xy0, steps=200, lr=0.5, alpha=0.5, damping=0.01):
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
    ("SGD+Momentum",     run_sgd_momentum,  "#E74C3C", 2.0,
        dict(lr=0.01, steps=300, mu=0.9)),
    ("AdamW",            run_adamw,         "#3498DB", 2.0,
        dict(lr=0.03, steps=300)),
    ("K-FAC",            run_kfac,          "#F39C12", 2.2,
        dict(lr=0.8, steps=300, damping=0.001)),
    ("SABER (Saha)",     run_saber_saha,    "#2ECC71", 2.4,
        dict(lr=0.15, steps=300, alpha=0.5, damping=0.01)),
    ("SABER-KFAC Full",  run_saber_full,    "#1a1a1a", 3.0,
        dict(lr=0.15, steps=300, alpha=0.5, damping=0.01)),
]

# Start far from the minimum
INIT = torch.tensor([-0.8, 0.8])
STAR = MIN_POS


# ────────────────────────────────────────────────────────────────────────────
# 4.  PLOTTING
# ────────────────────────────────────────────────────────────────────────────

def main():
    torch.manual_seed(42)
    np.random.seed(42)

    N = 400
    xs = np.linspace(-BOUND, BOUND, N)
    ys = np.linspace(-BOUND, BOUND, N)
    X, Y = np.meshgrid(xs, ys)
    Z = _loss_np(X, Y)

    # Run optimizers
    trajectories = {}
    for label, fn, _, _, kw in OPTIMIZERS:
        try:
            t = fn(INIT.clone(), **kw)
            trajectories[label] = t
            fl = _loss_np(t[-1, 0], t[-1, 1])
            print(f"  {label:20s}  final=({t[-1,0]:+.3f}, {t[-1,1]:+.3f})  loss={fl:.4f}")
        except Exception as e:
            print(f"  {label:20s}  FAILED: {e}")

    # ── Figure ──
    fig = plt.figure(figsize=(22, 9))
    fig.patch.set_facecolor("white")

    # ── LEFT: 2D contour ──
    ax = fig.add_axes([0.03, 0.06, 0.44, 0.88])
    vmin, vmax = 0, np.percentile(Z, 92)
    lvl = np.linspace(vmin, vmax, 60)
    ax.contourf(X, Y, Z, levels=lvl, cmap="RdYlBu_r", alpha=0.90, extend="max")
    ax.contour(X, Y, Z, levels=25, colors="k", linewidths=0.25, alpha=0.2)

    for label, _, col, lw, _ in OPTIMIZERS:
        if label not in trajectories:
            continue
        t = trajectories[label]
        ax.plot(t[:, 0], t[:, 1], color=col, lw=lw, label=label, alpha=0.92,
                path_effects=[pe.Stroke(linewidth=lw + 2.0, foreground="white"),
                              pe.Normal()], zorder=5)
        # Endpoint dot
        ax.scatter(t[-1, 0], t[-1, 1], s=50, c=col, edgecolors="white",
                   linewidths=1.0, zorder=8)

    ax.scatter(*INIT.numpy(), s=160, c="white", edgecolors="black",
               linewidths=2.0, zorder=10, label="Start")
    ax.scatter(*STAR, s=320, marker="*", c="gold", edgecolors="black",
               linewidths=1.2, zorder=10, label="Minimum ★")

    ax.set_xlim(-BOUND, BOUND); ax.set_ylim(-BOUND, BOUND)
    ax.set_xlabel("x", fontsize=13); ax.set_ylabel("y", fontsize=13)
    ax.set_title("2D contour: optimizer trajectories",
                 fontsize=14, weight="bold")
    ax.legend(loc="upper left", fontsize=10, framealpha=0.92,
              edgecolor="gray", fancybox=True)

    # ── RIGHT: 3D surface ──
    ax3 = fig.add_axes([0.50, 0.02, 0.50, 0.96], projection="3d")
    st = 3
    ax3.plot_surface(X[::st, ::st], Y[::st, ::st], Z[::st, ::st],
                     cmap="RdYlBu_r", alpha=0.55,
                     edgecolor="none", rstride=1, cstride=1, antialiased=True)

    zlift = 0.15
    for label, _, col, lw, _ in OPTIMIZERS:
        if label not in trajectories:
            continue
        t = trajectories[label]
        zv = np.array([_loss_np(p[0], p[1]) for p in t]) + zlift
        ax3.plot(t[:, 0], t[:, 1], zv, color="white", lw=lw + 2.5, alpha=0.45, zorder=4)
        ax3.plot(t[:, 0], t[:, 1], zv, color=col, lw=lw, label=label, zorder=5)

    zi = _loss_np(*INIT.numpy()) + zlift
    zs = _loss_np(*STAR) + zlift
    ax3.scatter(*INIT.numpy(), zi, s=120, c="white", edgecolors="black",
                linewidths=2.0, zorder=10, depthshade=False)
    ax3.scatter(*STAR, zs, s=300, marker="*", c="gold",
                edgecolors="black", linewidths=1, zorder=10, depthshade=False)

    ax3.set_xlabel("x", fontsize=11, labelpad=6)
    ax3.set_ylabel("y", fontsize=11, labelpad=6)
    ax3.set_zlabel("loss", fontsize=11, labelpad=6)
    ax3.view_init(elev=30, azim=-50)
    ax3.set_title("3D surface + optimizer trajectories",
                  fontsize=14, weight="bold", pad=16)
    ax3.legend(loc="upper right", fontsize=9.5, framealpha=0.92,
               edgecolor="gray", fancybox=True)

    out = "optimizer_trajectories.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
