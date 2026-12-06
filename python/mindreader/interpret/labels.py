"""Name a learned feature by the book quantity it tracks most closely."""

from __future__ import annotations

import numpy as np


def label_features(codes: np.ndarray, quantities: dict[str, np.ndarray],
                   named_threshold: float = 0.5, min_active: float = 0.001) -> list[dict]:
    """For each feature (column of ``codes``) find the best-correlated quantity.

    A feature whose best absolute correlation is below ``named_threshold`` is
    flagged as unnamed: a candidate for something the hand-made features
    miss. Features active on fewer than ``min_active`` of samples are dead.
    """
    codes = np.asarray(codes, dtype=float)
    names = list(quantities)
    Q = np.column_stack([np.asarray(quantities[k], dtype=float) for k in names])
    Qz = (Q - Q.mean(0)) / np.where(Q.std(0) > 0, Q.std(0), 1)
    out = []
    for j in range(codes.shape[1]):
        c = codes[:, j]
        active = float((c > 0).mean())
        if active < min_active or c.std() == 0:
            out.append({"feature": j, "active": active, "status": "dead"})
            continue
        cz = (c - c.mean()) / c.std()
        corr = cz @ Qz / len(cz)
        k = int(np.argmax(np.abs(corr)))
        out.append({
            "feature": j,
            "active": active,
            "best_match": names[k],
            "corr": float(corr[k]),
            "status": "named" if abs(corr[k]) >= named_threshold else "unnamed",
        })
    return out
