import torch
import torch.nn as nn
from saber.optimizer import SaberKFAC

def test_saber_optimization_step():
    # Simple model: Linear(10, 2)
    model = nn.Linear(10, 2)
    optimizer = SaberKFAC(model, lr=0.1, update_freq=1)
    
    # Fake data
    x = torch.randn(5, 10)
    y = torch.randn(5, 2)
    
    # Forward
    output = model(x)
    loss = nn.MSELoss()(output, y)
    
    # Backward
    optimizer.zero_grad()
    loss.backward()
    
    # Step
    optimizer.step()
    
    # Check if weights changed
    # We expect them to change.
    # Also verify if factors were computed (update_freq=1 means they should be).
    assert optimizer.steps == 1
    state = optimizer.module_states[model]
    assert state['a_factor'] is not None
    assert state['g_factor'] is not None
    assert state['inv_a'] is not None
    assert state['inv_g'] is not None
    
def test_saber_conv_step():
    model = nn.Conv2d(3, 6, kernel_size=3, padding=1)
    optimizer = SaberKFAC(model, lr=0.1, update_freq=1)
    
    x = torch.randn(2, 3, 8, 8)
    y = torch.randn(2, 6, 8, 8)
    
    output = model(x)
    loss = nn.MSELoss()(output, y)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    assert optimizer.steps == 1
    state = optimizer.module_states[model]
    assert state['a_factor'] is not None
    assert state['g_factor'] is not None


def test_saber_embedding_layernorm_step():
    class TinyLM(nn.Module):
        def __init__(self, vocab=17, d_model=8):
            super().__init__()
            self.emb = nn.Embedding(vocab, d_model)
            self.ln = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab, bias=False)
            self.head.weight = self.emb.weight  # tied weights

        def forward(self, idx):
            x = self.emb(idx)
            x = self.ln(x)
            return self.head(x)

    torch.manual_seed(0)
    model = TinyLM()
    optimizer = SaberKFAC(model, lr=0.01, update_freq=1, max_full_factor_dim=16)

    idx = torch.randint(0, 17, (4, 5))
    target = torch.randint(0, 17, (4, 5))

    logits = model(idx)
    loss = nn.CrossEntropyLoss()(logits.view(-1, logits.size(-1)), target.view(-1))

    optimizer.zero_grad()
    loss.backward()
    before = model.emb.weight.detach().clone()
    optimizer.step()

    assert optimizer.steps == 1
    assert not torch.allclose(before, model.emb.weight)

    emb_state = optimizer.module_states[model.emb]
    ln_state = optimizer.module_states[model.ln]
    assert emb_state["a_factor"] is not None
    assert emb_state["g_factor"] is not None
    assert ln_state["a_factor"] is not None
    assert ln_state["g_factor"] is not None

