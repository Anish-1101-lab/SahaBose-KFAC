import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from saber.optimizer import SaberKFAC
import time
import numpy as np
import os

# --- ResNet-20 Definition (Reusable) ---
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

def get_optimizer(model, opt_name, lr):
    if opt_name == 'SGD':
        return optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    elif opt_name == 'K-FAC':
        # Vanilla K-FAC: Bose off, Saha off (alpha=1)
        return SaberKFAC(model, lr=lr, update_freq=10, 
                         alpha_min=1.0, alpha_max=1.0,
                         enable_bose=False)
    elif opt_name == 'SABER':
        # Standard SABER: Bose on, Saha on
        return SaberKFAC(model, lr=lr, update_freq=10, 
                         alpha_min=0.3, alpha_max=1.0,
                         enable_bose=True)
    return None

def test_stability(opt_name, lr, train_loader, device, steps=50):
    print(f"Testing {opt_name} @ LR={lr} for {steps} steps...")
    model = ResNet20().to(device)
    optimizer = get_optimizer(model, opt_name, lr)
    
    model.train()
    total_loss = 0
    
    try:
        iter_loader = iter(train_loader)
        for i in range(steps):
            try:
                data, target = next(iter_loader)
            except StopIteration:
                iter_loader = iter(train_loader)
                data, target = next(iter_loader)
                
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.cross_entropy(output, target)
            loss.backward()
            
            if hasattr(optimizer, 'step') and opt_name != 'SGD':
                 optimizer.step()
            else:
                 optimizer.step()
            
            total_loss += loss.item()
            
            if torch.isnan(loss) or loss.item() > 100:
                print(f"-> DIVERGED at step {i}")
                return False, i # Failed
                
    except RuntimeError as e:
        print(f"-> RUNTIME ERROR: {e}")
        return False, 0
        
    avg_loss = total_loss / steps
    print(f"-> Stable. Avg Loss: {avg_loss:.2f}")
    return True, steps

def main():
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Using device: {device}")
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    train_dataset = datasets.CIFAR10('../data', train=True, download=True, transform=transform)
    # Subset for speed
    subset_indices = list(range(0, len(train_dataset), 50000 // 5000))[:5000]
    train_dataset = torch.utils.data.Subset(train_dataset, subset_indices)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
    
    lrs = [0.01, 0.05, 0.1, 0.2, 0.5]
    optimizers = ['SGD', 'K-FAC', 'SABER']
    
    results = {opt: [] for opt in optimizers}
    
    for opt in optimizers:
        for lr in lrs:
            stable, steps = test_stability(opt, lr, train_loader, device)
            results[opt].append((lr, stable, steps))

    print("\n=== Stability Report ===")
    print(f"{'Optimizer':<10} | {'LR':<5} | {'Result':<10}")
    print("-" * 30)
    for opt in optimizers:
        for lr, stable, steps in results[opt]:
            status = "STABLE" if stable else f"FAIL(step {steps})"
            print(f"{opt:<10} | {lr:<5} | {status:<10}")

if __name__ == '__main__':
    main()
