"""A small pre-norm transformer over a window of order-book samples.

The prediction is read from the last position. The forward pass can return
the last position's residual stream after the embedding and after every
block, and can edit it in place (``patch``), which is all that probing,
ablation and activation patching need.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import torch
from torch import nn


@dataclass
class ModelConfig:
    n_features: int
    window: int = 64
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_mlp: int = 128
    dropout: float = 0.1


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = nn.MultiheadAttention(cfg.d_model, cfg.n_heads, dropout=cfg.dropout,
                                          batch_first=True)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_mlp), nn.GELU(),
                                 nn.Linear(cfg.d_mlp, cfg.d_model))
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        a = self.ln1(h)
        h = h + self.drop(self.attn(a, a, a, attn_mask=mask, need_weights=False)[0])
        return h + self.drop(self.mlp(self.ln2(h)))


Patch = Callable[[torch.Tensor], torch.Tensor]


class BookTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Linear(cfg.n_features, cfg.d_model)
        self.pos = nn.Parameter(torch.randn(1, cfg.window, cfg.d_model) * 0.02)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, 1)
        # True above the diagonal: position i attends to positions <= i only.
        causal = torch.triu(torch.ones(cfg.window, cfg.window, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal", causal, persistent=False)

    def forward(self, x: torch.Tensor, return_resid: bool = False,
                patch: dict[int, Patch] | None = None):
        """x: (batch, window, n_features). Returns logits of P(next mid move is up).

        ``patch`` maps a layer (0 = after the embedding, k = after block k) to a
        function applied to the last position's residual vector there.
        With ``return_resid`` also returns that vector after every layer,
        shape (batch, n_layers + 1, d_model), after any patch.
        """
        L = x.shape[1]
        h = self.embed(x) + self.pos[:, :L]
        resid = []
        for layer in range(self.cfg.n_layers + 1):
            if layer > 0:
                h = self.blocks[layer - 1](h, self.causal[:L, :L])
            if patch and layer in patch:
                last = patch[layer](h[:, -1])
                h = torch.cat([h[:, :-1], last.unsqueeze(1)], dim=1)
            resid.append(h[:, -1])
        logit = self.head(self.ln_f(h[:, -1])).squeeze(-1)
        if return_resid:
            return logit, torch.stack(resid, dim=1)
        return logit


def save(model: BookTransformer, path, **extra) -> None:
    torch.save({"config": asdict(model.cfg), "state_dict": model.state_dict(), **extra}, path)


def load(path, map_location="cpu") -> tuple[BookTransformer, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = BookTransformer(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
