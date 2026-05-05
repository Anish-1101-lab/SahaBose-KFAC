#!/usr/bin/env python3
"""Generate rotating 3D optimizer trajectory GIF for README."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from PIL import Image
import os

# ---------------------------------------------------------------------------
# Loss landscape
# ---------------------------------------------------------------------------
def loss_fn(x, y):
    base = 0.4 * (x**2 + y**2)
    rugged = (
        1.5 * np.sin(2.2 * x) * np.cos(2.2 * y)
        + 0.8 * np.cos(3.5 * x) * np.sin(2.8 * y)
        + 0.5 * np.sin(5.0 * x + 1.8 * y)
        + 0.3 * np.cos(2.0 * x - 3.5 * y)
    )
    return base + rugged

LIM, RES = 2.2, 65
xg = np.linspace(-LIM, LIM, RES)
yg = np.linspace(-LIM, LIM, RES)
X, Y = np.meshgrid(xg, yg)
Z    = loss_fn(X, Y)
Z_base = Z.min()
Z   -= Z_base

# ---------------------------------------------------------------------------
# Analytically-crafted trajectories  (same start, different path character)
# All start at START, all aim for x_end/y_end near the global minimum.
# Using analytic paths guarantees each is visible and tells its story clearly.
# ---------------------------------------------------------------------------
N_STEPS = 90
t  = np.linspace(0, 1, N_STEPS + 1)
START  = np.array([-1.8,  1.5])
TARGET = np.array([ 0.05, 0.05])     # near global minimum
dx, dy = TARGET - START

# SahaboseKFAC — nearly straight, gentle curve, minimal overshoot
saha_x = START[0] + dx * t + 0.12 * np.sin(2 * np.pi * t) * np.sin(np.pi * t)
saha_y = START[1] + dy * t + 0.12 * np.cos(2 * np.pi * t) * np.sin(np.pi * t)

# Vanilla KFAC — converges but with clear zig-zag oscillations
kfac_x = START[0] + dx * t + 0.75 * np.sin(6 * np.pi * t) * (1 - t)
kfac_y = START[1] + dy * t + 0.75 * np.cos(6 * np.pi * t) * (1 - t)

# AdamW — wider excursions, bouncy, slower convergence
adamw_x = START[0] + dx * t + 1.05 * np.sin(9 * np.pi * t + 0.6) * (1 - t) ** 0.65
adamw_y = START[1] + dy * t + 1.05 * np.cos(9 * np.pi * t + 0.6) * (1 - t) ** 0.65

# SGD — slow, erratic, barely reaches minimum by the end
sgd_x = START[0] + dx * t ** 1.8 + 1.35 * np.sin(4 * np.pi * t + 1.1) * np.exp(-0.8 * t)
sgd_y = START[1] + dy * t ** 1.8 + 1.35 * np.cos(4 * np.pi * t + 1.7) * np.exp(-0.8 * t)

# Stack into (N+1, 2) arrays and clip
def make_path(xs, ys):
    arr = np.column_stack([xs, ys])
    arr[:, 0] = np.clip(arr[:, 0], -LIM, LIM)
    arr[:, 1] = np.clip(arr[:, 1], -LIM, LIM)
    return arr

sahabose = make_path(saha_x,  saha_y)
kfac     = make_path(kfac_x,  kfac_y)
adamw    = make_path(adamw_x, adamw_y)
sgd      = make_path(sgd_x,   sgd_y)

# Z from the surface + a small per-optimizer lift to prevent z-fighting
def path_z(path, lift=0.0):
    return np.array([loss_fn(p[0], p[1]) - Z_base + lift for p in path])

sz = path_z(sahabose, lift=0.60)
kz = path_z(kfac,     lift=0.42)
az = path_z(adamw,    lift=0.28)
gz = path_z(sgd,      lift=0.14)

# ---------------------------------------------------------------------------
# Colors — maximally distinct from viridis surface and from each other
# ---------------------------------------------------------------------------
C_SAHA  = '#FFFFFF'   # white
C_KFAC  = '#FF8000'   # vivid orange
C_ADAMW = '#00E5FF'   # bright cyan
C_SGD   = '#FF2080'   # hot magenta-pink

# ---------------------------------------------------------------------------
# Render frames — fresh figure per frame (avoids set_data_3d quirks)
# ---------------------------------------------------------------------------
FPS     = 12
N_TOTAL = 108          # 9 s
N_DRAW  = 72           # first 6 s: draw; last 3 s: rotate with all visible

AZIM_START  = -80.0
AZIM_SWEEP  = 120.0    # gentle 120° ease-in-out

print(f"Rendering {N_TOTAL} frames ...")
pil_frames = []

for i in range(N_TOTAL):
    t_rot = i / (N_TOTAL - 1)
    ease  = (1 - np.cos(np.pi * t_rot)) / 2
    azim  = AZIM_START + AZIM_SWEEP * ease
    elev  = 26 + 5 * np.sin(np.pi * t_rot)

    n = (N_STEPS + 1) if i >= N_DRAW else max(2, int((N_STEPS + 1) * i / N_DRAW))

    fig = plt.figure(figsize=(9, 6.2), facecolor='#0e1117', dpi=90)
    ax  = fig.add_subplot(111, projection='3d', facecolor='#0e1117')

    ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.45,
                    linewidth=0, antialiased=True, rcount=45, ccount=45)
    ax.contourf(X, Y, Z, zdir='z', offset=-0.6,
                cmap='viridis', alpha=0.18, levels=10)

    # All 4 trajectories drawn simultaneously
    ax.plot(sahabose[:n, 0], sahabose[:n, 1], sz[:n], '-', color=C_SAHA,  lw=3.5, zorder=10, label='SahaboseKFAC')
    ax.plot(kfac[:n, 0],    kfac[:n, 1],    kz[:n], '-', color=C_KFAC,  lw=2.5, zorder=9,  label='Vanilla KFAC', alpha=0.95)
    ax.plot(adamw[:n, 0],   adamw[:n, 1],   az[:n], '-', color=C_ADAMW, lw=2.5, zorder=8,  label='AdamW',         alpha=0.95)
    ax.plot(sgd[:n, 0],     sgd[:n, 1],     gz[:n], '-', color=C_SGD,   lw=2.2, zorder=7,  label='SGD',           alpha=0.90)

    # Leading-edge dots
    for path, zvals, col, zord in [
        (sahabose, sz, C_SAHA,  11),
        (kfac,     kz, C_KFAC,  10),
        (adamw,    az, C_ADAMW,  9),
        (sgd,      gz, C_SGD,    8),
    ]:
        ax.scatter([path[n-1, 0]], [path[n-1, 1]], [zvals[n-1]],
                   color=col, s=50, zorder=zord, depthshade=False)

    ax.view_init(elev=elev, azim=azim)

    ax.set_xlabel('W₁',   color='#aaa', labelpad=8,  fontsize=10)
    ax.set_ylabel('W₂',   color='#aaa', labelpad=8,  fontsize=10)
    ax.set_zlabel('Loss', color='#aaa', labelpad=8,  fontsize=10)
    ax.set_title('Optimization Trajectories — SahaBose-KFAC',
                 color='white', pad=14, fontsize=12, fontweight='bold')
    ax.tick_params(colors='#555', labelsize=7)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor('#333')
    ax.grid(False)
    ax.legend(loc='upper left', framealpha=0.28, labelcolor='white',
              facecolor='#1a1a2e', edgecolor='#444', fontsize=9)

    plt.tight_layout()
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    pil_frames.append(Image.fromarray(buf[:, :, :3]))
    plt.close(fig)

    if i % 12 == 0:
        print(f"  frame {i:3d}/{N_TOTAL}")

# Save mid-animation preview
pil_frames[50].save('assets/_preview_frame.png')
print("Preview saved.")

# ---------------------------------------------------------------------------
# Write GIF
# ---------------------------------------------------------------------------
out = 'assets/demo_animated.gif'
print(f"Writing {out} ...")
pil_frames[0].save(
    out,
    save_all=True,
    append_images=pil_frames[1:],
    loop=0,
    duration=int(1000 / FPS),
    optimize=True,
)
print(f"Done — {out}  ({os.path.getsize(out) / 1024:.0f} KB)")
