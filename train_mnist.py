import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from saber.optimizer import SaberKFAC
import time

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 2) # Stride 2
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        # 28 ->(conv1)-> 26 ->(relu)-> 26 ->(conv2 str2)-> 12 ->(relu)-> 12 ->(pool2)-> 6
        # 6*6*64 = 2304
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

def train():
    seed = 1
    torch.manual_seed(seed)
    
    device = torch.device("cpu") # Use CPU for simplicity/compat
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # Download MNIST if needed (use download=True)
    dataset1 = datasets.MNIST('data', train=True, download=True, transform=transform)
    dataset2 = datasets.MNIST('data', train=False, transform=transform)
    
    # Subset for speed in verification
    indices = torch.arange(1000)
    dataset1 = torch.utils.data.Subset(dataset1, indices)
    indices_test = torch.arange(100)
    dataset2 = torch.utils.data.Subset(dataset2, indices_test)
    
    train_loader = torch.utils.data.DataLoader(dataset1, batch_size=64, shuffle=True)
    test_loader = torch.utils.data.DataLoader(dataset2, batch_size=1000)
    
    model = SimpleCNN().to(device)
    
    # Init SABER
    # Reduced LR to 0.001 for stability
    optimizer = SaberKFAC(model, lr=0.001, update_freq=10)
    
    print("Starting training...")
    model.train()
    start_time = time.time()
    
    for epoch in range(1, 3):
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()
            
            if batch_idx % 5 == 0:
                print(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}] Loss: {loss.item():.6f}')
                
    print(f"Training finished in {time.time() - start_time:.2f}s")
    
    # Test
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.nll_loss(output, target, reduction='sum').item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            
    test_loss /= len(test_loader.dataset)
    print(f'\nTest set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({100. * correct / len(test_loader.dataset):.0f}%)\n')

if __name__ == '__main__':
    train()
