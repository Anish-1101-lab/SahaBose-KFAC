import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from saber.optimizer import SaberKFAC


# --- Copy Memory Task ---

def generate_copy_memory_batch(batch_size, T, n_classes=8, device='cpu'):
    """
    Generates a batch for the copy memory task.

    Alphabet:
      0..n_classes-1  -> data tokens
      n_classes       -> blank token
      n_classes+1     -> delimiter token

    Input sequence (length T+20):
      positions  0..9      : 10 random data tokens
      positions 10..T+9    : blank
      position  T+10       : delimiter
      positions T+11..T+19 : blank

    Target (loss computed on last 10 positions only):
      positions T+10..T+19 : copies of positions 0..9
    """
    blank = n_classes
    delimiter = n_classes + 1
    seq_len = T + 20

    x = torch.full((batch_size, seq_len), blank, dtype=torch.long, device=device)
    x[:, :10] = torch.randint(0, n_classes, (batch_size, 10), device=device)
    x[:, T + 10] = delimiter

    # Target: last 10 positions reproduce the first 10 tokens
    y = x[:, :10].clone()  # (B, 10)

    return x, y


# --- Model ---

class SimpleRNN(nn.Module):
    """
    Vanilla Elman RNN built from explicit nn.Linear modules.
    This ensures KFAC hooks attach to all recurrent weight matrices.
    """
    def __init__(self, vocab_size, embed_size, hidden_size, output_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.input_linear = nn.Linear(embed_size, hidden_size)
        self.hidden_linear = nn.Linear(hidden_size, hidden_size, bias=False)
        self.output_linear = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: (B, T) integer tokens
        B, T = x.shape
        emb = self.embedding(x)  # (B, T, embed_size)
        h = torch.zeros(B, self.hidden_size, device=x.device)
        outputs = []
        for t in range(T):
            h = torch.tanh(self.input_linear(emb[:, t, :]) + self.hidden_linear(h))
            outputs.append(self.output_linear(h))
        return torch.stack(outputs, dim=1)  # (B, T, output_size)


# --- Training / Evaluation ---

def train(model, device, optimizer, epoch, batch_size, T, steps_per_epoch, log_interval=10):
    model.train()
    total_loss = 0.0
    start_time = time.time()

    for step in range(1, steps_per_epoch + 1):
        x, y = generate_copy_memory_batch(batch_size, T, device=device)
        optimizer.zero_grad()

        logits = model(x)               # (B, T+20, output_size)
        # Loss only on the last 10 positions (the copy output)
        logits_copy = logits[:, -10:, :]           # (B, 10, output_size)
        loss = F.cross_entropy(logits_copy.reshape(-1, logits_copy.shape[-1]), y.reshape(-1))

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        if log_interval > 0 and step % log_interval == 0:
            avg = total_loss / step
            print(f'  Epoch {epoch} [{step}/{steps_per_epoch}]  Loss: {loss.item():.4f}  Avg: {avg:.4f}')

    avg_loss = total_loss / steps_per_epoch
    elapsed = time.time() - start_time
    print(f'Epoch {epoch} done. Avg Loss: {avg_loss:.4f}  Time: {elapsed:.2f}s')
    return avg_loss, elapsed


def test(model, device, batch_size, T, n_eval_batches=20):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for _ in range(n_eval_batches):
            x, y = generate_copy_memory_batch(batch_size, T, device=device)
            logits = model(x)
            logits_copy = logits[:, -10:, :]
            total_loss += F.cross_entropy(
                logits_copy.reshape(-1, logits_copy.shape[-1]),
                y.reshape(-1),
                reduction='sum'
            ).item()
            preds = logits_copy.argmax(dim=-1)  # (B, 10)
            correct += preds.eq(y).sum().item()
            total += y.numel()

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    print(f'Test: Loss: {avg_loss:.4f}  Copy Accuracy: {correct}/{total} ({accuracy:.2f}%)')
    return accuracy, avg_loss


# --- Loss Landscape (Goldstein et al., 2018) ---

def _filter_normalize(direction, weights):
    """
    Rescale each filter in `direction` so that ‖d_filter‖ = ‖w_filter‖.
    For 1-D tensors (biases), zero them out (same convention as the original).
    """
    for d, w in zip(direction, weights):
        if d.dim() <= 1:
            d.fill_(0)
        else:
            for filt_d, filt_w in zip(d, w):
                filt_d.mul_(filt_w.norm() / (filt_d.norm() + 1e-10))


def create_random_direction(net):
    """Random Gaussian direction, filter-normalized to match net's weights."""
    weights = [p.data for p in net.parameters()]
    direction = [torch.randn_like(w) for w in weights]
    _filter_normalize(direction, weights)
    return direction


def set_weights(net, origin, d1, d2, alpha, beta):
    """Set net's parameters to  origin + alpha*d1 + beta*d2."""
    for p, w0, dx, dy in zip(net.parameters(), origin, d1, d2):
        p.data.copy_(w0 + alpha * dx + beta * dy)


@torch.no_grad()
def eval_loss_rnn(net, device, T, n_batches=20, batch_size=64):
    """Evaluate copy-memory loss at the current model weights."""
    net.eval()
    total_loss = 0.0
    total = 0
    for _ in range(n_batches):
        x, y = generate_copy_memory_batch(batch_size, T, device=device)
        logits = net(x)
        logits_copy = logits[:, -10:, :]
        total_loss += F.cross_entropy(
            logits_copy.reshape(-1, logits_copy.shape[-1]),
            y.reshape(-1),
            reduction='sum'
        ).item()
        total += y.numel()
    return total_loss / total


def compute_loss_surface(net, origin, d1, d2, device, T,
                         grid_range=1.0, grid_size=21, n_batches=20):
    """
    Evaluate L(origin + α·d1 + β·d2) on a uniform grid.
    Returns xs, ys (1-D arrays) and Z (2-D loss array).
    """
    xs = np.linspace(-grid_range, grid_range, grid_size)
    ys = np.linspace(-grid_range, grid_range, grid_size)
    Z = np.zeros((grid_size, grid_size))

    total = grid_size * grid_size
    for i, alpha in enumerate(xs):
        for j, beta in enumerate(ys):
            set_weights(net, origin, d1, d2, alpha, beta)
            Z[j, i] = eval_loss_rnn(net, device, T, n_batches=n_batches)
            done = i * grid_size + j + 1
            if done % 20 == 0 or done == total:
                print(f'  surface: {done}/{total}', end='\r')
    print()
    return xs, ys, Z


OPTIMIZER_COLORS = {
    'SGD': '#E74C3C',
    'Adam': '#3498DB',
    'Shampoo': '#F39C12',
    'SABER-Standard': '#2ECC71',
}


def plot_landscapes(surfaces, T, grid_range=1.0, out_file='rnn_loss_landscape.png'):
    """Plot 2x2 contour grid of loss landscapes and save to disk."""
    n = len(surfaces)
    cols = 2
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(14, 6 * rows))
    fig.patch.set_facecolor('white')

    for ax, (opt_name, (xs, ys, Z)) in zip(axes.flat, surfaces.items()):
        color = OPTIMIZER_COLORS.get(opt_name, 'gray')
        Z_plot = np.log1p(Z - Z.min())

        X, Y = np.meshgrid(xs, ys)
        levels = np.linspace(Z_plot.min(), np.percentile(Z_plot, 95), 40)
        ax.contourf(X, Y, Z_plot, levels=levels, cmap='RdYlBu_r', extend='max', alpha=0.92)
        ax.contour(X, Y, Z_plot, levels=20, colors='k', linewidths=0.3, alpha=0.25)

        # Mark the trained model at the origin
        ax.scatter(0, 0, s=120, marker='*', c='gold', edgecolors='black',
                   linewidths=1.2, zorder=10)

        ax.set_title(opt_name, fontsize=14, fontweight='bold', color=color)
        ax.set_xlabel('direction 1', fontsize=10)
        ax.set_ylabel('direction 2', fontsize=10)
        ax.set_xlim(-grid_range, grid_range)
        ax.set_ylim(-grid_range, grid_range)

        center_loss = Z[len(ys) // 2, len(xs) // 2]
        ax.text(0.02, 0.98, f'center loss: {center_loss:.3f}',
                transform=ax.transAxes, fontsize=9, va='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85))

    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)

    fig.suptitle(f'Loss Landscape (Goldstein et al.): SimpleRNN / Copy Memory (T={T})',
                 fontsize=16, fontweight='bold', y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(out_file, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'\nSaved → {out_file}')


# --- Main ---

def _build_optimizer(opt_name, model):
    if opt_name == 'SGD':
        return optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    elif opt_name == 'Adam':
        return optim.Adam(model.parameters(), lr=0.001)
    elif opt_name == 'Shampoo':
        from saber.shampoo import Shampoo
        return Shampoo(model.parameters(), lr=0.01, momentum=0.9, update_freq=10)
    elif opt_name == 'SABER-Standard':
        return SaberKFAC(model, lr=0.01, update_freq=10)
    raise ValueError(f'Unknown optimizer: {opt_name}')


def main():
    parser = argparse.ArgumentParser(description='Copy Memory RNN Training')
    parser.add_argument('--optimizer', type=str, default='SABER-Standard',
                        choices=['SGD', 'Adam', 'Shampoo', 'SABER-Standard'],
                        help='Optimizer to use (default: SABER-Standard)')
    parser.add_argument('--epochs', type=int, default=5,
                        help='Number of training epochs (default: 5)')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Batch size (default: 64)')
    parser.add_argument('--T', type=int, default=100,
                        help='Copy memory delay length (default: 100)')
    parser.add_argument('--hidden-size', type=int, default=128,
                        help='RNN hidden size (default: 128)')
    parser.add_argument('--embed-size', type=int, default=16,
                        help='Token embedding size (default: 16)')
    parser.add_argument('--steps-per-epoch', type=int, default=100,
                        help='Batches per epoch (default: 100)')
    # Loss landscape args
    parser.add_argument('--plot-landscape', action='store_true',
                        help='Train all 4 optimizers and plot 2D loss landscapes')
    parser.add_argument('--grid-size', type=int, default=11,
                        help='Grid resolution for loss surface (default: 11)')
    parser.add_argument('--grid-range', type=float, default=1.0,
                        help='Axis range for loss surface (default: 1.0)')
    parser.add_argument('--surface-batches', type=int, default=10,
                        help='Eval batches per grid point (default: 10)')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    n_classes = 8           # data tokens 0..7
    vocab_size = n_classes + 2  # + blank + delimiter
    output_size = n_classes     # only predict data tokens at copy positions

    # ── Loss landscape mode: train all optimizers, plot comparison ────────────
    if args.plot_landscape:
        print('\n=== Loss Landscape Mode: training all optimizers ===')

        # Shared random directions (same for all models — fair comparison)
        ref_model = SimpleRNN(vocab_size, args.embed_size, args.hidden_size, output_size).to(device)
        d1 = [d.to(device) for d in create_random_direction(ref_model)]
        d2 = [d.to(device) for d in create_random_direction(ref_model)]
        del ref_model

        surfaces = {}
        for opt_name in ['SGD', 'Adam', 'Shampoo', 'SABER-Standard']:
            print(f'\n{"═" * 55}')
            print(f'  Training: {opt_name}')
            print(f'{"═" * 55}')

            model = SimpleRNN(vocab_size, args.embed_size, args.hidden_size, output_size).to(device)
            optimizer = _build_optimizer(opt_name, model)

            for epoch in range(1, args.epochs + 1):
                # log_interval=0 suppresses per-step output during landscape runs
                train(model, device, optimizer, epoch,
                      args.batch_size, args.T, args.steps_per_epoch, log_interval=0)

            acc, loss_val = test(model, device, args.batch_size, args.T)
            print(f'  Final: Acc={acc:.1f}%  Loss={loss_val:.4f}')

            origin = [p.data.clone() for p in model.parameters()]
            print(f'  Computing surface for {opt_name}...')
            xs, ys, Z = compute_loss_surface(
                model, origin, d1, d2, device, args.T,
                grid_range=args.grid_range,
                grid_size=args.grid_size,
                n_batches=args.surface_batches,
            )
            surfaces[opt_name] = (xs, ys, Z)

        out_file = f'rnn_loss_landscape_T{args.T}.png'
        plot_landscapes(surfaces, args.T, grid_range=args.grid_range, out_file=out_file)
        return

    # ── Single-optimizer training mode ───────────────────────────────────────
    opt_name = args.optimizer
    print(f'\n=== Training with {opt_name} (T={args.T}) ===')

    model = SimpleRNN(
        vocab_size=vocab_size,
        embed_size=args.embed_size,
        hidden_size=args.hidden_size,
        output_size=output_size
    ).to(device)

    optimizer = _build_optimizer(opt_name, model)

    print(f'Baseline loss (random): {torch.log(torch.tensor(float(n_classes))):.4f}')

    total_time = 0.0
    for epoch in range(1, args.epochs + 1):
        _, t = train(model, device, optimizer, epoch,
                     args.batch_size, args.T, args.steps_per_epoch)
        total_time += t

    acc, test_loss = test(model, device, args.batch_size, args.T)

    print(f'\n=== Results ({opt_name}, T={args.T}) ===')
    print(f'Accuracy: {acc:.2f}%  |  Time: {total_time:.2f}s  |  Loss: {test_loss:.4f}')


if __name__ == '__main__':
    main()
