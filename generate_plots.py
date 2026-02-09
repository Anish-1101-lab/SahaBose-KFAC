import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from saber.optimizer import SaberKFAC
from saber.shampoo import Shampoo
import matplotlib.pyplot as plt
import numpy as np
import os

# Define small model for spectral analysis
class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        # Sufficiently large layer to show spectrum
        self.fc1 = nn.Linear(784, 256) 
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = x.view(-1, 784)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def run_spectral_capture():
    # Use random data for spectral check (geometry depends on layer size, not data dist)
    inputs = torch.randn(64, 784)
    targets = torch.randint(0, 10, (64,))
    
    device = torch.device('cpu')
    inputs, targets = inputs.to(device), targets.to(device)

    # --- Run SABER ---
    print("Running SABER spectral capture...")
    model_saber = SimpleNet().to(device)
    # Freq=1 to capture immediately
    opt_saber = SaberKFAC(model_saber, lr=0.01, update_freq=1) 
    
    for _ in range(5):
        opt_saber.zero_grad()
        output = model_saber(inputs)
        loss = nn.CrossEntropyLoss()(output, targets)
        loss.backward()
        # Mock closure for KFAC
        opt_saber.step(lambda: nn.CrossEntropyLoss()(model_saber(inputs), targets))

    saber_gains = None
    if hasattr(opt_saber, 'captured_spectral_gains'):
        # Get the first key
        if len(opt_saber.captured_spectral_gains) > 0:
            key = list(opt_saber.captured_spectral_gains.keys())[-1]
            saber_gains = opt_saber.captured_spectral_gains[key]
            print(f"Captured SABER gains from {key}: shape {saber_gains.shape}")

    # --- Run Shampoo ---
    print("Running Shampoo spectral capture...")
    model_shampoo = SimpleNet().to(device)
    # Freq=1
    opt_shampoo = Shampoo(model_shampoo.parameters(), lr=0.01, update_freq=1)
    
    for _ in range(5):
        opt_shampoo.zero_grad()
        output = model_shampoo(inputs)
        loss = nn.CrossEntropyLoss()(output, targets)
        loss.backward()
        opt_shampoo.step()

    shampoo_gains = None
    if hasattr(opt_shampoo, 'captured_spectral_gains'):
        if len(opt_shampoo.captured_spectral_gains) > 0:
            key = list(opt_shampoo.captured_spectral_gains.keys())[-1]
            shampoo_gains = opt_shampoo.captured_spectral_gains[key]
            print(f"Captured Shampoo gains from {key}: shape {shampoo_gains.shape}")

    # --- Run Vanilla K-FAC (SABER with Bose Off, Alpha=1) ---
    print("Running Vanilla K-FAC spectral capture...")
    model_kfac = SimpleNet().to(device)
    # Freq=1
    opt_kfac = SaberKFAC(model_kfac, lr=0.01, update_freq=1, 
                         alpha_min=1.0, alpha_max=1.0, # Disable Saha
                         enable_bose=False)            # Disable Bose
    
    for _ in range(5):
        opt_kfac.zero_grad()
        output = model_kfac(inputs)
        loss = nn.CrossEntropyLoss()(output, targets)
        loss.backward()
        # Mock closure
        opt_kfac.step(lambda: nn.CrossEntropyLoss()(model_kfac(inputs), targets))
        
    kfac_gains = None
    if hasattr(opt_kfac, 'captured_spectral_gains'):
        if len(opt_kfac.captured_spectral_gains) > 0:
            key = list(opt_kfac.captured_spectral_gains.keys())[-1]
            kfac_gains = opt_kfac.captured_spectral_gains[key]
            print(f"Captured K-FAC gains from {key}: shape {kfac_gains.shape}")

    # --- Plotting ---
    if saber_gains is not None and shampoo_gains is not None:
        plt.figure(figsize=(10, 6))
        
        saber_sorted = np.sort(saber_gains)[::-1]
        shampoo_sorted = np.sort(shampoo_gains)[::-1][0:len(saber_sorted)] # Match size if different
        
        plt.plot(saber_sorted, label='SABER (Plateau)', linewidth=2.5, color='green')
        plt.plot(shampoo_sorted, label='Shampoo (Tail Explosion)', linewidth=2.5, linestyle='--', color='red')
        
        if kfac_gains is not None:
             kfac_sorted = np.sort(kfac_gains)[::-1][0:len(saber_sorted)]
             plt.plot(kfac_sorted, label='K-FAC (Tail Explosion)', linewidth=2.5, linestyle='-.', color='orange')
        
        plt.title('Mechanism: Tail Explosion vs Plateau (Inverse Eigen-Gains)')
        plt.xlabel('Eigen-index')
        plt.ylabel('Gain Magnitude')
        plt.yscale('log')
        plt.grid(True, which="both", ls="-", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        
        out_path = 'spectral_comparison.png'
        plt.savefig(out_path)
        print(f"Plot saved to {os.path.abspath(out_path)}")
    else:
        print("Failed to capture gains.")

if __name__ == '__main__':
    run_spectral_capture()
