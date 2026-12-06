"""A sparse autoencoder over the residual stream.

It rewrites each activation vector as a sparse, non-negative mix of learned
directions ("features"), which are often easier to name than the raw
coordinates. ``labels.label_features`` then names each feature by the book
quantity it tracks, and flags the ones nothing explains.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class SparseAutoencoder(nn.Module):
    def __init__(self, d: int, n_features: int):
        super().__init__()
        self.enc = nn.Linear(d, n_features)
        self.dec = nn.Linear(n_features, d)
        with torch.no_grad():
            self.dec.weight.copy_(self.enc.weight.t())
            self._normalise()

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.enc(h - self.dec.bias))

    def forward(self, h: torch.Tensor):
        z = self.encode(h)
        return self.dec(z), z

    @torch.no_grad()
    def _normalise(self):
        # Unit-norm decoder directions, so the L1 penalty can't be dodged by scaling.
        self.dec.weight /= self.dec.weight.norm(dim=0, keepdim=True).clamp_min(1e-8)


def train_sae(acts: np.ndarray, expansion: int = 4, l1: float = 3e-3, epochs: int = 30,
              batch: int = 1024, lr: float = 1e-3, seed: int = 0) -> dict:
    """Fit on ``acts`` (n, d). Returns the codes, fit quality and sparsity."""
    torch.manual_seed(seed)
    a = np.asarray(acts, dtype=np.float32)
    mu = a.mean(0)
    scale = float(np.linalg.norm(a - mu, axis=1).mean()) or 1.0
    x = torch.from_numpy((a - mu) / scale)
    sae = SparseAutoencoder(a.shape[1], expansion * a.shape[1])
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    n = x.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            xb = x[perm[i:i + batch]]
            rec, z = sae(xb)
            loss = ((rec - xb) ** 2).sum(1).mean() + l1 * z.abs().sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sae._normalise()
    with torch.no_grad():
        rec, z = sae(x)
        fve = 1 - ((rec - x) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()
    codes = z.numpy()
    return {"codes": codes, "fraction_variance_explained": float(fve),
            "mean_active_features": float((codes > 0).sum(1).mean()),
            "n_features": int(codes.shape[1]), "model": sae}
