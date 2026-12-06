"""Linear probes: can a quantity be read out of the activations?

A high probe score says the information is there. It does not say the model
uses it; that takes patching. Every probe is also fitted on a randomly
initialised network of the same shape, because random features of the input
can make a probe look good on their own.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler


def fit_probe(acts: np.ndarray, target: np.ndarray, train_frac: float = 0.7) -> dict:
    """Ridge probe, chronological split. Returns held-out R^2 and the unit direction.

    The direction is in the activations' own coordinates, so it can be
    ablated or patched in the model.
    """
    a = np.asarray(acts, dtype=float)
    t = np.asarray(target, dtype=float)
    n = int(train_frac * len(t))
    scaler = StandardScaler().fit(a[:n])
    model = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(scaler.transform(a[:n]), t[:n])
    r2 = r2_score(t[n:], model.predict(scaler.transform(a[n:])))
    w = model.coef_ / scaler.scale_          # back to raw activation coordinates
    norm = np.linalg.norm(w)
    return {"r2": float(r2), "alpha": float(model.alpha_),
            "direction": (w / norm if norm > 0 else w).astype(np.float32)}


def probe_table(acts_by_layer: np.ndarray, targets: dict[str, np.ndarray],
                control_by_layer: np.ndarray | None = None) -> list[dict]:
    """Probe every target at every layer.

    ``acts_by_layer`` has shape (n, n_layers + 1, d): the last position's
    residual stream after the embedding and after each block.
    """
    rows = []
    for name, t in targets.items():
        if np.std(t) == 0:
            continue
        for layer in range(acts_by_layer.shape[1]):
            r = fit_probe(acts_by_layer[:, layer], t)
            row = {"target": name, "layer": layer, "r2": r["r2"]}
            if control_by_layer is not None:
                row["r2_random_net"] = fit_probe(control_by_layer[:, layer], t)["r2"]
            rows.append(row)
    return rows
