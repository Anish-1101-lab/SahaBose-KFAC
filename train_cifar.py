
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from saber.optimizer import SaberKFAC
import time

# --- ResNet for CIFAR-10 (ResNet-20 approx) ---
# Standard ResNet for ImageNet uses 7x7 convs and maxpooling.
# CIFAR-10 ResNets use 3x3 convs and no maxpooling at the start.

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

def train(model, device, train_loader, optimizer, epoch, log_interval=50):
    model.train()
    total_loss = 0
    start_time = time.time()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.cross_entropy(output, target)
        loss.backward()
        
        if isinstance(optimizer, SaberKFAC):
            optimizer.step()
        else:
            optimizer.step()
            
        total_loss += loss.item()
        if batch_idx % log_interval == 0:
            print(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} ({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}')
            
    avg_loss = total_loss / len(train_loader)
    epoch_time = time.time() - start_time
    print(f'Epoch {epoch} finished. Avg Loss: {avg_loss:.4f}. Time: {epoch_time:.2f}s')
    return avg_loss, epoch_time

def test(model, device, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.cross_entropy(output, target, reduction='sum').item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    accuracy = 100. * correct / len(test_loader.dataset)
    print(f'Test set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({accuracy:.2f}%)\n')
    return accuracy, test_loss

def main():
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Using device: {device}")

    # CIFAR-10 Normalization
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    train_dataset = datasets.CIFAR10('../data', train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10('../data', train=False, transform=transform)
    
    # Subsample for faster local verification (10% of data)
    subset_indices = list(range(0, len(train_dataset), 50000 // 5000))[:5000]
    train_dataset = torch.utils.data.Subset(train_dataset, subset_indices)
    test_dataset = torch.utils.data.Subset(test_dataset, list(range(0, 1000))) # 1000 test images

    # Use smaller batch size if CPU, but SABER likes larger batches
    batch_size = 64 # Reduced for CPU RAM safety check
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)

    from saber.shampoo import Shampoo

    optimizers_to_test = ['SGD', 'Adam', 'Shampoo', 'SABER-Standard'] 

    results = {}

    for opt_name in optimizers_to_test:
        print(f"\n=== Training with {opt_name} ===")
        model = ResNet20().to(device)
        
        if opt_name == 'SGD':
            optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        elif opt_name == 'Adam':
            optimizer = optim.Adam(model.parameters(), lr=0.001)
        elif opt_name == 'Shampoo':
            # Shampoo typically needs simpler params, try lr=0.1 or 0.01
            optimizer = Shampoo(model.parameters(), lr=0.01, momentum=0.9, update_freq=10)
        elif opt_name == 'SABER-Standard':
            # Use standard update frequency (10) to verify correctness/convergence first
            optimizer = SaberKFAC(model, lr=0.01, update_freq=10) 
        elif opt_name == 'SABER-Amortized':
            continue
        
        total_time = 0
        epochs = 2 # Short run for verification
        
        for epoch in range(1, epochs + 1):
            loss, t = train(model, device, train_loader, optimizer, epoch)
            total_time += t
            
        acc, test_loss = test(model, device, test_loader)
        results[opt_name] = {'Accuracy': acc, 'Time': total_time, 'Loss': test_loss}

    print("\n=== Final CIFAR-10 Results (ResNet-20) ===")
    print(f"{'Optimizer':<20} | {'Acc (%)':<10} | {'Time (s)':<10} | {'Loss':<10}")
    print("-" * 55)
    for name, res in results.items():
        print(f"{name:<20} | {res['Accuracy']:<10.2f} | {res['Time']:<10.2f} | {res['Loss']:<10.4f}")

if __name__ == '__main__':
    main()
