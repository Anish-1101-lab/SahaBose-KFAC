import argparse
import time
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
        if step % log_interval == 0:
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


# --- Main ---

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
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    n_classes = 8           # data tokens 0..7
    vocab_size = n_classes + 2  # + blank + delimiter
    output_size = n_classes     # only predict data tokens at copy positions

    opt_name = args.optimizer
    print(f'\n=== Training with {opt_name} (T={args.T}) ===')

    model = SimpleRNN(
        vocab_size=vocab_size,
        embed_size=args.embed_size,
        hidden_size=args.hidden_size,
        output_size=output_size
    ).to(device)

    if opt_name == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    elif opt_name == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=0.001)
    elif opt_name == 'Shampoo':
        from saber.shampoo import Shampoo
        optimizer = Shampoo(model.parameters(), lr=0.01, momentum=0.9, update_freq=10)
    elif opt_name == 'SABER-Standard':
        optimizer = SaberKFAC(model, lr=0.01, update_freq=10)

    print(f'Baseline loss (random): {torch.log(torch.tensor(float(n_classes))):.4f}')

    total_time = 0.0
    for epoch in range(1, args.epochs + 1):
        loss, t = train(model, device, optimizer, epoch,
                        args.batch_size, args.T, args.steps_per_epoch)
        total_time += t

    acc, test_loss = test(model, device, args.batch_size, args.T)

    print(f'\n=== Results ({opt_name}, T={args.T}) ===')
    print(f'Accuracy: {acc:.2f}%  |  Time: {total_time:.2f}s  |  Loss: {test_loss:.4f}')


if __name__ == '__main__':
    main()
