import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from saber.optimizer import SaberKFAC
from saber.shampoo import Shampoo
import time
import matplotlib.pyplot as plt
import copy
import numpy as np
import os

# --- ResNet-20 Definition (Compact for script) ---
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNetCIFAR(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNetCIFAR, self).__init__()
        self.in_planes = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
        self.linear = nn.Linear(64, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, 8)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

def ResNet20():
    return ResNetCIFAR(BasicBlock, [3, 3, 3])

def test_acc(model, device, test_loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    return 100. * correct / len(test_loader.dataset)

def benchmark_optimizer(opt_name, train_loader, test_loader, device, target_acc=80.0, max_epochs=20):
    print(f"\n--- Benchmarking {opt_name} ---")
    model = ResNet20().to(device)
    
    if opt_name == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    elif opt_name == 'SABER':
        optimizer = SaberKFAC(model, lr=0.01, update_freq=10)
    elif opt_name == 'K-FAC':
        # Vanilla K-FAC: Bose off, Saha off
        optimizer = SaberKFAC(model, lr=0.01, update_freq=10,
                              alpha_min=1.0, alpha_max=1.0, 
                              enable_bose=False)
    elif opt_name == 'Shampoo':
        optimizer = Shampoo(model.parameters(), lr=0.01, momentum=0.9, update_freq=10)
    
    logs = {'times': [0], 'accs': [10.0]} # Init at random guess
    start_time = time.time()
    total_steps = 0
    
    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_start = time.time()
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.cross_entropy(output, target)
            loss.backward()
            
            # Helper for SABER
            if opt_name == 'SABER':
                optimizer.step()
            else:
                optimizer.step()
            
            total_steps += 1
            
            # Check for divergence
            if torch.isnan(loss):
                print(f"Diverged (NaN) at epoch {epoch}, step {total_steps}")
                return logs
                
        epoch_dur = time.time() - epoch_start
        current_acc = test_acc(model, device, test_loader)
        elapsed = time.time() - start_time
        
        print(f"Epoch {epoch}: Acc {current_acc:.2f}%, Time {elapsed:.2f}s")
        
        logs['times'].append(elapsed)
        logs['accs'].append(current_acc)
        
        if current_acc >= target_acc:
            print(f"Reached Target {target_acc}% in {elapsed:.2f}s!")
            return logs
            
    print(f"Finished max epochs ({max_epochs}). Max Acc: {max(logs['accs']):.2f}%")
    return logs

def main():
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Using device: {device}")
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    train_dataset = datasets.CIFAR10('../data', train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10('../data', train=False, transform=transform)
    
    # Subsample for speed
    subset_indices = list(range(0, len(train_dataset), 50000 // 5000))[:5000]
    train_dataset = torch.utils.data.Subset(train_dataset, subset_indices)
    test_dataset = torch.utils.data.Subset(test_dataset, list(range(0, 1000)))
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)
    
    results = {}
    optimizers = ['SGD', 'SABER', 'Shampoo']
    
    for opt in optimizers:
        results[opt] = benchmark_optimizer(opt, train_loader, test_loader, device, target_acc=70.0, max_epochs=10) # 70% reasonable for subsample
        
    # Plotting
    plt.figure(figsize=(10, 6))
    for opt, log in results.items():
        if len(log['times']) > 1:
            plt.plot(log['times'], log['accs'], label=f"{opt} (Max {max(log['accs']):.1f}%)", marker='o')
        else:
             plt.plot([], [], label=f"{opt} (Failed)")
             
    plt.axhline(y=70, color='r', linestyle='--', alpha=0.3, label='Target (70%)')
    plt.xlabel('Wall-Clock Time (s)')
    plt.ylabel('Test Accuracy (%)')
    plt.title('Time-to-Target: SABER vs Baselines (ResNet-20, CIFAR-10)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('time_to_target.png')
    print(f"Plot saved to {os.path.abspath('time_to_target.png')}")

if __name__ == '__main__':
    main()
