"""Is a result real, or time of day or tick size in disguise?

Scores are recomputed inside time-of-day buckets and inside spread buckets.
A model whose gain over the baseline vanishes within buckets has learned the
bucket, not the book.
"""

from __future__ import annotations

import numpy as np

from .metrics import scores


def by_bucket(y, p_model, p_base, bucket: np.ndarray, names: dict | None = None,
              min_n: int = 200) -> list[dict]:
    rows = []
    for b in np.unique(bucket):
        sel = bucket == b
        if sel.sum() < min_n or y[sel].min() == y[sel].max():
            continue
        m, base = scores(y[sel], p_model[sel]), scores(y[sel], p_base[sel])
        rows.append({
            "bucket": names.get(b, str(b)) if names else str(b),
            "n": int(sel.sum()),
            "auc_model": m["auc"], "auc_baseline": base["auc"],
            "log_loss_model": m["log_loss"], "log_loss_baseline": base["log_loss"],
        })
    return rows


def hour_of_day(ts_ms: np.ndarray, hours_per_bucket: int = 4) -> np.ndarray:
    h = (ts_ms // 3_600_000) % 24
    return (h // hours_per_bucket) * hours_per_bucket


def spread_bucket(spread_ticks: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(spread_ticks).astype(int), 1, 3)


SPREAD_NAMES = {1: "1 tick", 2: "2 ticks", 3: "3+ ticks"}
