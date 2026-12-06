"""Chronological splits and fixed-length windows of past samples."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Split:
    train: np.ndarray  # indices of the last sample of each window
    val: np.ndarray
    test: np.ndarray


def chronological_split(ts: np.ndarray, wait: np.ndarray, label: np.ndarray, window: int,
                        fractions=(0.7, 0.15, 0.15)) -> Split:
    """Split labelled samples by time with an embargo between parts.

    A window covers ``window`` samples and a label looks ahead until the next
    mid move, so the next part starts only after the previous part's last
    window has ended and its last label has settled. No sample's inputs or
    label can then reach across a boundary.
    """
    if abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must sum to 1")
    n = ts.size
    usable = np.flatnonzero((label >= 0) & (np.arange(n) >= window - 1))
    if usable.size < 10:
        raise ValueError("not enough labelled samples")
    cuts = (np.cumsum(fractions)[:-1] * usable.size).astype(int)
    parts = np.split(usable, cuts)

    settle = ts + np.where(label >= 0, wait, 0)
    out = [parts[0]]
    for part in parts[1:]:
        prev = out[-1]
        if prev.size == 0 or part.size == 0:
            out.append(part)
            continue
        last = prev[-1]
        last_settle = settle[prev].max()
        keep = (part >= last + window) & (ts[part] > last_settle)
        out.append(part[keep])
    return Split(*out)


def standardise(x: np.ndarray, train_idx: np.ndarray, window: int) -> tuple[np.ndarray, dict]:
    """Scale features by statistics of the rows the training windows cover."""
    rows = np.unique((train_idx[:, None] + np.arange(-window + 1, 1)).ravel())
    mu = x[rows].mean(axis=0)
    sd = x[rows].std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return ((x - mu) / sd).astype(np.float32), {"mean": mu.tolist(), "std": sd.tolist()}


def gather(x: np.ndarray, idx: np.ndarray, window: int) -> np.ndarray:
    """Windows ending at ``idx``: shape (len(idx), window, n_features)."""
    return x[idx[:, None] + np.arange(-window + 1, 1)]


def model_columns(names: list[str], ts_ms: np.ndarray, min_days: float = 7.0) -> list[int]:
    """Feature columns to model on.

    Time of day is only a feature when the data covers many days. Over a few
    hours it is a clock that runs one way, so a model would learn the date of
    the training part and extrapolate it into the test part.
    """
    span_days = (ts_ms[-1] - ts_ms[0]) / 86_400_000 if ts_ms.size else 0.0
    keep_tod = span_days >= min_days
    return [i for i, n in enumerate(names) if keep_tod or not n.startswith("tod_")]


def history_features(x: np.ndarray, names: list[str], idx: np.ndarray, lags=(5, 20)) -> dict:
    """Quantities a person might name that need history, for probing.

    Changes in imbalance and queue sizes over the last k samples, and the net
    mid move over them. These are what order flow looks like in the book.
    """
    col = {n: i for i, n in enumerate(names)}
    out = {}
    for k in lags:
        past = np.maximum(idx - k, 0)
        out[f"d_imbalance_{k}"] = x[idx, col["imbalance"]] - x[past, col["imbalance"]]
        out[f"d_log_ask_qty_{k}"] = x[idx, col["log_ask_qty"]] - x[past, col["log_ask_qty"]]
        out[f"d_log_bid_qty_{k}"] = x[idx, col["log_bid_qty"]] - x[past, col["log_bid_qty"]]
        cum = np.concatenate([[0.0], np.cumsum(x[:, col["dmid_ticks"]])])
        out[f"mid_move_{k}"] = cum[idx + 1] - cum[past + 1]
    return out
