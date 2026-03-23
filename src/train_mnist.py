import argparse
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

from profiler_toolbox import (
    add_profiler_cli_args,
    create_profiler_session,
    should_profile_optimizer,
)
from run_utils import prepare_run_dir
from saber_optim_loader import load_saber_kfac

SaberKFAC = load_saber_kfac()


class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 2)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(2304, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MNIST training with SaberKFAC")
    add_profiler_cli_args(parser)
    return parser.parse_args()


def train(args: argparse.Namespace):
    run_dir = prepare_run_dir("mnist")
    print(f"Run directory: {run_dir}")

    seed = 1
    torch.manual_seed(seed)

    device = torch.device("cpu")

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    dataset1 = datasets.MNIST("data", train=True, download=True, transform=transform)
    dataset2 = datasets.MNIST("data", train=False, transform=transform)

    indices = torch.arange(1000)
    dataset1 = torch.utils.data.Subset(dataset1, indices)
    indices_test = torch.arange(100)
    dataset2 = torch.utils.data.Subset(dataset2, indices_test)

    train_loader = torch.utils.data.DataLoader(dataset1, batch_size=64, shuffle=True)
    test_loader = torch.utils.data.DataLoader(dataset2, batch_size=1000)

    model = SimpleCNN().to(device)
    optimizer = SaberKFAC(model, lr=0.001, update_freq=10)

    profile_this_run = args.enable_profiler and should_profile_optimizer(
        "saber",
        args.profile_optimizer_names,
    )
    profiler = create_profiler_session(
        enabled=profile_this_run,
        device=device,
        run_dir=run_dir,
        label="saber",
        config_path=args.profiler_config,
    )
    profiler.attach_optimizer(optimizer)

    print("Starting training...")
    model.train()
    start_time = time.time()

    last_train_loss = None
    for epoch in range(1, 3):
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            with profiler.phase("zero_grad"):
                optimizer.zero_grad()
            with profiler.phase("forward"):
                output = model(data)
                loss = F.nll_loss(output, target)
            with profiler.phase("backward"):
                loss.backward()
            with profiler.phase("optimizer_step"):
                optimizer.step()
            profiler.on_optimizer_step()
            last_train_loss = loss.item()

            if batch_idx % 5 == 0:
                print(
                    f"Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}] "
                    f"Loss: {loss.item():.6f}"
                )

    total_time = time.time() - start_time
    print(f"Training finished in {total_time:.2f}s")

    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            with profiler.phase("eval_step"):
                output = model(data)
                test_loss += F.nll_loss(output, target, reduction="sum").item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

    profiler.finalize()

    test_loss /= len(test_loader.dataset)
    accuracy = 100.0 * correct / len(test_loader.dataset)
    print(
        f"\nTest set: Average loss: {test_loss:.4f}, "
        f"Accuracy: {correct}/{len(test_loader.dataset)} ({accuracy:.0f}%)\n"
    )

    metrics = {
        "seed": seed,
        "train_last_loss": last_train_loss,
        "test_loss": test_loss,
        "accuracy": accuracy,
        "total_time_s": total_time,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), run_dir / "model.pt")


if __name__ == "__main__":
    train(parse_args())
