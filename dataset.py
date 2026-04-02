import random

import torch
from numpy import dtype
from torch.utils.data import DataLoader, Dataset


class AEDataset(Dataset):
    def __init__(self, feats: int, c: float, alpha: float, size: int):
        self.feats = feats
        self.c = c
        self.alpha = alpha
        self.size = size

    def _sample_vector(self):
        feat_idx = torch.arange(1, self.feats + 1, dtype=torch.float32)
        probs = self.c * (feat_idx**-self.alpha)
        mask = (torch.rand(self.feats) < probs).float()
        values = torch.rand(self.feats)
        return mask * values

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return self._sample_vector()


class SAEDataset(Dataset):
    def __init__(self, feats: int, c: float, alpha: float, W: torch.Tensor, size: int):
        self.feats = feats
        self.c = c
        self.alpha = alpha
        self.W = W
        self.size = size

    def _sample_vector(self):
        feat_idx = torch.arange(1, self.feats + 1, dtype=torch.float32)
        probs = self.c * (feat_idx**-self.alpha)
        mask = (torch.rand(self.feats) < probs).float()
        values = torch.rand(self.feats)
        return self.W.T @ (mask * values)

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return self._sample_vector()


def build_ae_dataloader(
    feats: int,
    c: float,
    alpha: float,
    size: int,
    batch_size: int,
    shuffle: bool,
):
    dataset = AEDataset(feats, c, alpha, size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def build_sae_dataloader(
    feats: int,
    c: float,
    alpha: float,
    W: torch.Tensor,
    size: int,
    batch_size: int,
    shuffle: bool,
):
    dataset = SAEDataset(feats, c, alpha, W, size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
