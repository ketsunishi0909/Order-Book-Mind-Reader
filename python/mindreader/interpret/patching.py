"""Does the model use a direction, or does it only store it?

Two tests, both run on the last position's residual stream after a layer:

- Directional ablation: remove the component along a probe's direction and
  measure how much the model's predictions get worse. Compare with random
  directions, which set the floor.
- Activation patching: for pairs of inputs that differ in one quantity (high
  against low imbalance, same spread), run the "low" input but copy in the
  "high" input's component along the direction. If the prediction moves most
  of the way to the "high" one, the model reads that direction.

The maths is here in NumPy so it can be tested without PyTorch; the model
code calls these functions on tensors converted to arrays.
"""

from __future__ import annotations

import numpy as np


def remove_direction(h: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """h - (h . u) u for unit u. Works on (..., d)."""
    u = direction / np.linalg.norm(direction)
    return h - (h @ u)[..., None] * u


def replace_component(h_target: np.ndarray, h_source: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Give h_target the source's component along the direction, keep the rest."""
    u = direction / np.linalg.norm(direction)
    return h_target + ((h_source - h_target) @ u)[..., None] * u


def restoration(logit_patched: np.ndarray, logit_low: np.ndarray, logit_high: np.ndarray,
                min_gap: float = 0.1) -> float:
    """Share of the high-minus-low logit gap that patching recovers (1 = all of it).

    Pairs whose gap is below ``min_gap`` say nothing and are left out.
    """
    gap = logit_high - logit_low
    keep = np.abs(gap) > min_gap
    if not keep.any():
        return float("nan")
    return float(np.mean((logit_patched[keep] - logit_low[keep]) / gap[keep]))


def matched_pairs(imbalance: np.ndarray, spread_ticks: np.ndarray, n_pairs: int,
                  low=(0.0, 0.3), high=(0.7, 1.0), seed: int = 0) -> np.ndarray:
    """Pairs (high-imbalance index, low-imbalance index) with the same spread."""
    rng = np.random.default_rng(seed)
    s = np.rint(spread_ticks).astype(int)
    pairs = []
    for spread in np.unique(s):
        hi = np.flatnonzero((s == spread) & (imbalance >= high[0]) & (imbalance <= high[1]))
        lo = np.flatnonzero((s == spread) & (imbalance >= low[0]) & (imbalance <= low[1]))
        k = min(hi.size, lo.size)
        if k:
            pairs.append(np.stack([rng.choice(hi, k, replace=False), rng.choice(lo, k, replace=False)], 1))
    if not pairs:
        return np.empty((0, 2), dtype=int)
    allp = np.concatenate(pairs)
    return allp[rng.permutation(len(allp))[:n_pairs]]


def random_unit_directions(d: int, n: int, seed: int = 0) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal((n, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)
