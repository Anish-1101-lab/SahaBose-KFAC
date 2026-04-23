from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from saber import EKFAC


class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(4 * 8 * 8, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv(x))
        x = x.reshape(x.shape[0], -1)
        return self.fc(x)


def test_ekfac_step_initializes_state_and_updates_params():
    torch.manual_seed(0)
    model = TinyNet()
    optimizer = EKFAC(model, lr=1e-2, update_freq=1, max_full_factor_dim=512)

    inputs = torch.randn(4, 3, 8, 8)
    targets = torch.randint(0, 5, (4,))

    before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
    }

    loss = nn.CrossEntropyLoss()(model(inputs), targets)
    loss.backward()
    optimizer.step()

    assert optimizer.steps == 1
    assert any(
        not torch.allclose(before[name], param)
        for name, param in model.named_parameters()
    )

    conv_state = optimizer.module_states[model.conv]
    fc_state = optimizer.module_states[model.fc]

    assert conv_state["eigvec_a"] is not None
    assert conv_state["eigvec_g"] is not None
    assert conv_state["kfe_diag"] is not None
    assert fc_state["eigvec_a"] is not None
    assert fc_state["eigvec_g"] is not None
    assert fc_state["kfe_diag"] is not None
