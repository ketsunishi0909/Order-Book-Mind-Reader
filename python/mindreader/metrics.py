"""Classification scores and the economic check."""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import log_loss, roc_auc_score


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(y)
    return {
        "n": int(y.size),
        "accuracy": float(((p > 0.5) == (y == 1)).mean()),
        "auc": float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan"),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(np.mean((p - y) ** 2)),
    }


def paired_logloss_test(y: np.ndarray, p_model: np.ndarray, p_base: np.ndarray,
                        block: int = 500) -> dict:
    """Is the model's log loss lower than the baseline's, beyond noise?

    Per-sample log-loss differences are autocorrelated (windows overlap), so
    the standard error comes from means over non-overlapping blocks.
    """
    def ll(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    d = ll(p_base) - ll(p_model)  # positive: the model is better
    nb = d.size // block
    if nb < 5:
        return {"mean_improvement": float(d.mean()), "t": float("nan"), "p_value": float("nan"),
                "blocks": int(nb)}
    m = d[: nb * block].reshape(nb, block).mean(axis=1)
    t = m.mean() / (m.std(ddof=1) / np.sqrt(nb))
    return {"mean_improvement": float(d.mean()), "t": float(t),
            "p_value": float(stats.t.sf(t, nb - 1)), "blocks": int(nb)}


def edge_vs_half_spread(p: np.ndarray, move_ticks: np.ndarray, spread_ticks: np.ndarray,
                        mid: np.ndarray, tick: float, thresholds=(0.0, 0.1, 0.2, 0.3)) -> list[dict]:
    """Average signed next mid move when following the prediction, against half the spread.

    Trading on a prediction by crossing the spread costs half the spread to
    get in. A signal is only worth money to a taker if the move it predicts
    is bigger than that, before fees.
    """
    p = np.asarray(p)
    side = np.sign(p - 0.5)
    out = []
    for th in thresholds:
        sel = np.abs(p - 0.5) > th / 2
        if sel.sum() == 0:
            out.append({"threshold": th, "n": 0})
            continue
        edge = side[sel] * move_ticks[sel]
        half = spread_ticks[sel] / 2
        bp = tick / mid[sel] * 1e4
        out.append({
            "threshold": th,
            "n": int(sel.sum()),
            "share_traded": float(sel.mean()),
            "edge_ticks": float(edge.mean()),
            "half_spread_ticks": float(half.mean()),
            "edge_bp": float((edge * bp).mean()),
            "half_spread_bp": float((half * bp).mean()),
            "net_bp_after_half_spread": float(((edge - half) * bp).mean()),
        })
    return out
