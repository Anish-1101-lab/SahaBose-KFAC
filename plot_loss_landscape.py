#!/usr/bin/env python3
"""
Loss landscape visualization (Goldstein et al., 2018).

Trains ResNet-20 on a CIFAR-10 subset with four optimizers
(SGD, Adam, K-FAC baseline, SABER-KFAC), then visualizes the
2D loss surface around each converged model using filter-normalized
random directions.

Approach:
  θ* = trained model weights
  δ₁, δ₂ = two random directions, filter-normalized so ‖d_filter‖ = ‖w_filter‖
  L(α, β) = loss(θ* + α·δ₁ + β·δ₂)  evaluated on a grid

Reference:
  Li, Xu, Taylor, Studer, Goldstein. "Visualizing the Loss Landscape of
  Neural Nets." NeurIPS 2018.
  https://github.com/tomgoldstein/loss-landscape
"""

import copy, time, math, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms

# ── Import SABER-KFAC ───────────────────────────────────────────────────────
from saber.optimizer import SaberKFAC


# ════════════════════════════════════════════════════════════════════════════
# 1.  MODEL – ResNet-20 for CIFAR-10
# ════════════════════════════════════════════════════════════════════════════

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, 1, stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNetCIFAR(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super().__init__()
        self.in_planes = 16
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(block, 16, num_blocks[0], 1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], 2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], 2)
        self.linear = nn.Linear(64, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, 8)
        out = out.view(out.size(0), -1)
        return self.linear(out)


def resnet20():
    return ResNetCIFAR(BasicBlock, [3, 3, 3])


# ════════════════════════════════════════════════════════════════════════════
# 2.  FILTER-NORMALIZED RANDOM DIRECTIONS (from Goldstein et al.)
# ════════════════════════════════════════════════════════════════════════════

def _filter_normalize(direction, weights):
    """
    Rescale each filter in `direction` so that
        ‖d_filter‖ = ‖w_filter‖
    For bias/BN (1-D tensors), zero them out.
    """
    for d, w in zip(direction, weights):
        if d.dim() <= 1:
            d.fill_(0)               # ignore bias / BN params
        else:
            for filt_d, filt_w in zip(d, w):
                filt_d.mul_(filt_w.norm() / (filt_d.norm() + 1e-10))


def create_random_direction(net):
    """Random Gaussian direction, filter-normalized to match net's weights."""
    weights = [p.data for p in net.parameters()]
    direction = [torch.randn_like(w) for w in weights]
    _filter_normalize(direction, weights)
    return direction


# ════════════════════════════════════════════════════════════════════════════
# 3.  LOSS SURFACE EVALUATION
# ════════════════════════════════════════════════════════════════════════════

def set_weights(net, origin, d1, d2, alpha, beta):
    """Set net's parameters to  origin + alpha*d1 + beta*d2."""
    for p, w0, dx, dy in zip(net.parameters(), origin, d1, d2):
        p.data.copy_(w0 + alpha * dx + beta * dy)


@torch.no_grad()
def eval_loss(net, loader, device):
    """Full-batch cross-entropy on `loader`."""
    net.eval()
    total_loss, total_samples = 0.0, 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        output = net(data)
        total_loss += F.cross_entropy(output, target, reduction='sum').item()
        total_samples += target.size(0)
    return total_loss / total_samples


def compute_loss_surface(net, origin, d1, d2, loader, device,
                         grid_range=1.0, grid_size=21):
    """
    Evaluate L(origin + α·d1 + β·d2) on a grid.
    Returns xs, ys (1-D), Z (2-D).
    """
    xs = np.linspace(-grid_range, grid_range, grid_size)
    ys = np.linspace(-grid_range, grid_range, grid_size)
    Z = np.zeros((grid_size, grid_size))

    total = grid_size * grid_size
    for i, alpha in enumerate(xs):
        for j, beta in enumerate(ys):
            set_weights(net, origin, d1, d2, alpha, beta)
            Z[j, i] = eval_loss(net, loader, device)
            done = i * grid_size + j + 1
            if done % 20 == 0 or done == total:
                print(f"    surface: {done}/{total}", end="\r")
    print()
    return xs, ys, Z


# ════════════════════════════════════════════════════════════════════════════
# 4.  TRAINING LOOP
# ════════════════════════════════════════════════════════════════════════════

def train_model(model, device, train_loader, optimizer, epochs, opt_name):
    """Train for `epochs` and return final state_dict."""
    model.train()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        running_loss, n_batches = 0.0, 0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(data), target)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1
        elapsed = time.time() - t0
        avg = running_loss / n_batches
        print(f"  [{opt_name}] epoch {epoch}/{epochs}  "
              f"loss={avg:.4f}  time={elapsed:.1f}s")
    return copy.deepcopy([p.data.clone() for p in model.parameters()])


# ════════════════════════════════════════════════════════════════════════════
# 5.  MAIN
# ════════════════════════════════════════════════════════════════════════════

OPTIMIZERS_CFG = {
    "SGD": dict(color="#E74C3C", epochs=10),
    "Adam": dict(color="#3498DB", epochs=10),
    "K-FAC (baseline)": dict(color="#F39C12", epochs=10),
    "SABER-KFAC": dict(color="#2ECC71", epochs=10),
}

def main():
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Data ──
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    full_train = datasets.CIFAR10("../data", train=True,
                                  download=True, transform=transform)

    # Subsample: 2k images for manageable CPU runtime
    N_TRAIN = 2000
    idx = list(range(0, len(full_train), len(full_train) // N_TRAIN))[:N_TRAIN]
    train_sub = torch.utils.data.Subset(full_train, idx)
    train_loader = torch.utils.data.DataLoader(
        train_sub, batch_size=64, shuffle=True, num_workers=0)

    # Separate eval loader (no shuffle, for deterministic loss eval)
    eval_loader = torch.utils.data.DataLoader(
        train_sub, batch_size=256, shuffle=False, num_workers=0)

    # ── Shared random directions (same for all models) ──
    ref_net = resnet20().to(device)
    d1 = create_random_direction(ref_net)
    d2 = create_random_direction(ref_net)
    d1 = [d.to(device) for d in d1]
    d2 = [d.to(device) for d in d2]
    del ref_net

    # ── Train each optimizer and compute its loss surface ──
    origins = {}
    surfaces = {}

    for opt_name, cfg in OPTIMIZERS_CFG.items():
        print(f"\n{'═'*60}")
        print(f"  Training: {opt_name}")
        print(f"{'═'*60}")

        model = resnet20().to(device)
        epochs = cfg["epochs"]

        if opt_name == "SGD":
            optimizer = optim.SGD(model.parameters(), lr=0.1,
                                 momentum=0.9, weight_decay=5e-4)
        elif opt_name == "Adam":
            optimizer = optim.Adam(model.parameters(), lr=0.001)
        elif opt_name == "K-FAC (baseline)":
            optimizer = SaberKFAC(model, lr=0.01, update_freq=10,
                                  enable_bose=False)
        elif opt_name == "SABER-KFAC":
            optimizer = SaberKFAC(model, lr=0.01, update_freq=10,
                                  enable_bose=True)

        origin = train_model(model, device, train_loader, optimizer,
                             epochs, opt_name)
        origins[opt_name] = origin

        # Compute loss surface around this trained model
        print(f"  Computing loss surface for {opt_name}...")
        xs, ys, Z = compute_loss_surface(
            model, origin, d1, d2, eval_loader, device,
            grid_range=1.0, grid_size=11)
        surfaces[opt_name] = (xs, ys, Z)

    # ── Plot ──
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.patch.set_facecolor("white")

    for ax, (opt_name, (xs, ys, Z)) in zip(axes.flat, surfaces.items()):
        cfg = OPTIMIZERS_CFG[opt_name]

        # Log-scale for better visualization
        Z_plot = np.log1p(Z - Z.min())

        X, Y = np.meshgrid(xs, ys)
        levels = np.linspace(Z_plot.min(), np.percentile(Z_plot, 95), 40)
        cf = ax.contourf(X, Y, Z_plot, levels=levels, cmap="RdYlBu_r",
                         extend="max", alpha=0.92)
        ax.contour(X, Y, Z_plot, levels=20, colors="k",
                   linewidths=0.3, alpha=0.25)

        # Mark the center (trained model)
        ax.scatter(0, 0, s=120, marker="*", c="gold", edgecolors="black",
                   linewidths=1.2, zorder=10)

        ax.set_title(opt_name, fontsize=14, fontweight="bold",
                     color=cfg["color"])
        ax.set_xlabel("direction 1", fontsize=10)
        ax.set_ylabel("direction 2", fontsize=10)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)

        # Add loss at center
        center_loss = Z[len(ys) // 2, len(xs) // 2]
        ax.text(0.02, 0.98, f"center loss: {center_loss:.3f}",
                transform=ax.transAxes, fontsize=9, va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          alpha=0.85))

    fig.suptitle(
        "Loss Landscape (Goldstein et al.): ResNet-20 / CIFAR-10",
        fontsize=16, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out = "loss_landscape_comparison.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
