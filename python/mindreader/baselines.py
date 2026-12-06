"""What a network has to beat before it is worth opening.

1. Imbalance deciles: share of next mid moves that are up, by top-of-book
   imbalance I = Q_bid / (Q_bid + Q_ask). The weighted mid implies P(up) = I.
2. Micro-price (Stoikov, 2018): the expected mid change at the next mid move,
   given the imbalance and spread buckets, is the first term (G1) of the
   micro-price adjustment. Estimated on the training part only.
3. Logistic regression on the current sample's features (no history).
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def imbalance_deciles(imbalance: np.ndarray, label: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Up-move share per imbalance decile with 95% Wilson intervals."""
    edges = np.quantile(imbalance, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-9
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (imbalance >= lo) & (imbalance < hi)
        n = int(sel.sum())
        k = int(label[sel].sum())
        lo_ci, hi_ci = wilson(k, n)
        rows.append({"imbalance_lo": float(lo), "imbalance_hi": float(hi),
                     "imbalance_mean": float(imbalance[sel].mean()) if n else float("nan"),
                     "n": n, "share_up": k / n if n else float("nan"),
                     "ci_lo": lo_ci, "ci_hi": hi_ci})
    return rows


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return float(c - h), float(c + h)


class MicroPrice:
    """Bucketed micro-price: P(up) and G1 = E[next mid move] per (imbalance, spread) state."""

    def __init__(self, n_imbalance: int = 10, max_spread: int = 3, prior: float = 1.0):
        self.n_imb = n_imbalance
        self.max_spread = max_spread
        self.prior = prior

    def _state(self, imbalance, spread_ticks):
        i = np.clip((np.asarray(imbalance) * self.n_imb).astype(int), 0, self.n_imb - 1)
        s = np.clip(np.rint(spread_ticks).astype(int), 1, self.max_spread) - 1
        return s * self.n_imb + i

    def fit(self, imbalance, spread_ticks, label, move_ticks) -> "MicroPrice":
        s = self._state(imbalance, spread_ticks)
        m = self.n_imb * self.max_spread
        n = np.bincount(s, minlength=m).astype(float)
        up = np.bincount(s, weights=label, minlength=m)
        mv = np.bincount(s, weights=move_ticks, minlength=m)
        base = float(np.mean(label))
        self.p_up_ = (up + self.prior * base) / (n + self.prior)
        self.g1_ticks_ = np.where(n > 0, mv / np.maximum(n, 1), 0.0)
        self.counts_ = n
        return self

    def predict_proba(self, imbalance, spread_ticks):
        return self.p_up_[self._state(imbalance, spread_ticks)]

    def g1(self, imbalance, spread_ticks):
        """Micro-price adjustment in ticks: micro-price = mid + G1 * tick."""
        return self.g1_ticks_[self._state(imbalance, spread_ticks)]


def logistic_current(x_train, y_train) -> object:
    """Logistic regression on one sample's features, with imbalance as a spline-like basis."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    model.fit(_expand(x_train), y_train)
    return model


def logistic_predict(model, x) -> np.ndarray:
    return model.predict_proba(_expand(x))[:, 1]


def _expand(x):
    # imbalance is column 0; add bumps so a linear model can bend with it
    imb = x[:, :1]
    bumps = [np.maximum(imb - k, 0) for k in (0.2, 0.4, 0.6, 0.8)]
    return np.hstack([x] + bumps)


def binomial_test_extremes(rows: list[dict]) -> dict:
    """Are the outer deciles different from a coin flip? (two-sided binomial tests)"""
    first, last = rows[0], rows[-1]
    return {
        "low_decile_p": float(stats.binomtest(round(first["share_up"] * first["n"]), first["n"]).pvalue),
        "high_decile_p": float(stats.binomtest(round(last["share_up"] * last["n"]), last["n"]).pvalue),
    }
