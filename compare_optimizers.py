import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from saber.optimizer import SaberKFAC
import time
import copy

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

def train_eval(optimizer_name, model, train_loader, test_loader, device='cpu', epochs=2):
    print(f"\n--- Training with {optimizer_name} ---")
    
    if optimizer_name == 'SABER':
        optimizer = SaberKFAC(model, lr=0.001, update_freq=10)
    elif optimizer_name == 'SABER-50':
        optimizer = SaberKFAC(model, lr=0.001, update_freq=50)
    elif optimizer_name == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    elif optimizer_name == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
    model.train()
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        epoch_loss = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch} Avg Loss: {epoch_loss / len(train_loader):.4f}")
        
    train_time = time.time() - start_time
    print(f"Training Time: {train_time:.2f}s")
    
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
    accuracy = 100. * correct / len(test_loader.dataset)
    
    print(f"Test Accuracy: {accuracy:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")
    
    return accuracy, train_time, test_loss

def main():
    torch.manual_seed(1)
    device = torch.device("cpu")
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # Use full MNIST or a larger subset for a better comparison
    dataset1 = datasets.MNIST('data', train=True, download=True, transform=transform)
    dataset2 = datasets.MNIST('data', train=False, transform=transform)
    
    # Use 2000 samples for training to see faster results but enough signal
    indices = torch.arange(2000)
    dataset1 = torch.utils.data.Subset(dataset1, indices)
    indices_test = torch.arange(500)
    dataset2 = torch.utils.data.Subset(dataset2, indices_test)
    
    train_loader = torch.utils.data.DataLoader(dataset1, batch_size=64, shuffle=True)
    test_loader = torch.utils.data.DataLoader(dataset2, batch_size=1000)
    
    base_model = SimpleCNN().to(device)
    
    # Run Comparisons
    results = {}
    
    # SGD
    model_sgd = copy.deepcopy(base_model)
    results['SGD'] = train_eval('SGD', model_sgd, train_loader, test_loader, device)
    
    # Adam
    model_adam = copy.deepcopy(base_model)
    results['Adam'] = train_eval('Adam', model_adam, train_loader, test_loader, device)
    
    # SABER
    model_saber = copy.deepcopy(base_model)
    results['SABER (Freq=10)'] = train_eval('SABER', model_saber, train_loader, test_loader, device)

    # SABER (Amortized) - High Efficiency
    # Update inverse only every 50 steps (approx once per epoch or less)
    # This demonstrates the "Amortization" benefit.
    print(f"\n--- Training with SABER (Amortized) ---")
    model_saber_fast = copy.deepcopy(base_model)
    optimizer_fast = SaberKFAC(model_saber_fast, lr=0.001, update_freq=50)
    
    # Custom loop for amortized to track it separately or reuse train_eval if flexible
    # Let's just adjust train_eval to take kwargs or just run it manually here to be safe/clear
    # Or better, update train_eval to accept update_freq kwarg if passed to optimizer
    
    # Actually, simpler: just use train_eval but we need to pass the optimizer params.
    # Let's refactor train_eval slightly or just paste the call if I change train_eval.
    # I'll hack it by adding a specific branch in train_eval.
    
    results['SABER (Freq=50)'] = train_eval('SABER-50', model_saber_fast, train_loader, test_loader, device)
    
    print("\n\n=== Final Comparison Summary ===")
    print(f"{'Optimizer':<20} | {'Accuracy (%)':<12} | {'Time (s)':<10} | {'Test Loss':<10}")
    print("-" * 60)
    for name, (acc, time_taken, loss) in results.items():
        print(f"{name:<20} | {acc:<12.2f} | {time_taken:<10.2f} | {loss:<10.4f}")

if __name__ == '__main__':
    main()
