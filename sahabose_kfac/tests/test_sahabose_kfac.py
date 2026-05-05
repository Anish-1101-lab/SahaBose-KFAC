import torch
import torch.nn as nn


def test_sahabose_kfac_linear_step_populates_factors(sahabose_kfac_module):
    SahaboseKFAC = sahabose_kfac_module.SahaboseKFAC

    model = nn.Linear(10, 2)
    optimizer = SahaboseKFAC(model, lr=0.1, update_freq=1)

    x = torch.randn(5, 10)
    y = torch.randn(5, 2)

    output = model(x)
    loss = nn.MSELoss()(output, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    assert optimizer.steps == 1
    state = optimizer.module_states[model]
    assert state["a_factor"] is not None
    assert state["g_factor"] is not None
    assert state["inv_a"] is not None
    assert state["inv_g"] is not None


def test_sahabose_kfac_conv_step_populates_factors(sahabose_kfac_module):
    SahaboseKFAC = sahabose_kfac_module.SahaboseKFAC

    model = nn.Conv2d(3, 6, kernel_size=3, padding=1)
    optimizer = SahaboseKFAC(model, lr=0.1, update_freq=1)

    x = torch.randn(2, 3, 8, 8)
    y = torch.randn(2, 6, 8, 8)

    output = model(x)
    loss = nn.MSELoss()(output, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    state = optimizer.module_states[model]
    assert state["a_factor"] is not None
    assert state["g_factor"] is not None


def test_sahabose_kfac_embedding_layernorm_tied_weights(sahabose_kfac_module):
    SahaboseKFAC = sahabose_kfac_module.SahaboseKFAC

    class TinyLM(nn.Module):
        def __init__(self, vocab=17, d_model=8):
            super().__init__()
            self.emb = nn.Embedding(vocab, d_model)
            self.ln = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab, bias=False)
            self.head.weight = self.emb.weight

        def forward(self, idx):
            x = self.emb(idx)
            x = self.ln(x)
            return self.head(x)

    model = TinyLM()
    optimizer = SahaboseKFAC(model, lr=0.01, update_freq=1, max_full_factor_dim=16)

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


def test_sahabose_kfac_positional_embeddings_step(sahabose_kfac_module):
    SahaboseKFAC = sahabose_kfac_module.SahaboseKFAC

    class TinyVisionBackbone(nn.Module):
        def __init__(self, seq_len=4, hidden=8):
            super().__init__()
            self.embeddings = TinyVisionEmbeddings(seq_len=seq_len, hidden=hidden)
            self.head = nn.Linear(hidden, 2)

        def forward(self, x):
            x = self.embeddings(x)
            return self.head(x.mean(dim=1))

    class TinyVisionEmbeddings(nn.Module):
        def __init__(self, seq_len=4, hidden=8):
            super().__init__()
            self.class_embedding = nn.Parameter(torch.randn(1, 1, hidden))
            self.position_embedding = nn.Parameter(torch.randn(1, seq_len, hidden))

        def forward(self, x):
            bsz = x.size(0)
            cls = self.class_embedding.expand(bsz, -1, -1)
            pos = self.position_embedding.expand(bsz, -1, -1)
            return torch.cat([cls, x + pos], dim=1)

    model = TinyVisionBackbone()
    optimizer = SahaboseKFAC(model, lr=0.01, update_freq=1, max_full_factor_dim=16)

    x = torch.randn(3, 4, 8)
    y = torch.randn(3, 2)

    out = model(x)
    loss = nn.MSELoss()(out, y)

    optimizer.zero_grad()
    loss.backward()

    before_class = model.embeddings.class_embedding.detach().clone()
    before_pos = model.embeddings.position_embedding.detach().clone()

    optimizer.step()

    assert optimizer.steps == 1
    assert not torch.allclose(before_class, model.embeddings.class_embedding)
    assert not torch.allclose(before_pos, model.embeddings.position_embedding)

    emb_state = optimizer.module_states[model.embeddings]
    assert emb_state["a_factor"] is not None
    assert emb_state["g_factor"] is not None
