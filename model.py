import torch
from torch import nn


class ToyModel(nn.Module):
    def __init__(self, n_feats: int, hidden_dim: int):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_feats, hidden_dim))
        self.b = nn.Parameter(torch.zeros(n_feats))
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x @ self.W @ self.W.T + self.b)


class SAE(nn.Module):
    def __init__(self, n_sae_feats: int, hidden_dim: int):
        super().__init__()
        self.W_enc = nn.Parameter(torch.randn(hidden_dim, n_sae_feats))
        self.b_enc = nn.Parameter(torch.zeros(n_sae_feats))
        self.W_dec = nn.Parameter(torch.randn(n_sae_feats, hidden_dim))
        self.b_dec = nn.Parameter(torch.zeros(hidden_dim))
        self.relu = nn.ReLU()

    def forward(self, x):
        z = self.relu(x @ self.W_enc + self.b_enc)
        h_hat = z @ self.W_dec + self.b_dec
        return z, h_hat
