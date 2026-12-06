"""Steps that need only NumPy and scikit-learn: baselines and their figure."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import baselines, metrics
from .features import load_features
from .windows import chronological_split, history_features, model_columns

MAX_FIT = 1_000_000  # cap on rows used to fit the logistic baselines


def run_baselines(feature_dir: str | Path, out_dir: str | Path, window: int = 64,
                  figure: str | Path | None = None, seed: int = 0) -> dict:
    d = load_features(feature_dir)
    names = d["meta"]["feature_names"]
    col = {n: i for i, n in enumerate(names)}
    x, y = d["x"].astype(np.float64), d["label"].astype(int)
    split = chronological_split(d["ts"], d["wait"], d["label"], window)
    tr, te = split.train, split.test
    rng = np.random.default_rng(seed)
    fit_idx = tr if tr.size <= MAX_FIT else np.sort(rng.choice(tr, MAX_FIT, replace=False))

    imb, spr = x[:, col["imbalance"]], x[:, col["spread_ticks"]]
    preds = {"weighted_mid": np.clip(imb[te], 1e-4, 1 - 1e-4)}

    mp = baselines.MicroPrice().fit(imb[tr], spr[tr], y[tr], d["move"][tr])
    preds["micro_price"] = mp.predict_proba(imb[te], spr[te])

    cols = model_columns(names, d["ts"])
    lr = baselines.logistic_current(x[fit_idx][:, cols], y[fit_idx])
    preds["logistic_current"] = baselines.logistic_predict(lr, x[te][:, cols])

    def with_history(idx):
        h = history_features(x, names, idx)
        return np.column_stack([x[idx][:, cols]] + [h[k] for k in sorted(h)])

    lh = baselines.logistic_current(with_history(fit_idx), y[fit_idx])
    preds["logistic_history"] = baselines.logistic_predict(lh, with_history(te))

    deciles = baselines.imbalance_deciles(imb[te], y[te])
    best = min(preds, key=lambda k: metrics.scores(y[te], preds[k])["log_loss"])
    result = {
        "samples": int(y.size),
        "split": {"train": int(tr.size), "val": int(split.val.size), "test": int(te.size)},
        "test_period_ms": [int(d["ts"][te[0]]), int(d["ts"][te[-1]])],
        "tick": d["meta"]["tick"],
        "features_used": [names[i] for i in cols],
        "share_up_test": float(y[te].mean()),
        "scores": {k: metrics.scores(y[te], p) for k, p in preds.items()},
        "best_baseline": best,
        "imbalance_deciles_test": deciles,
        "extreme_deciles_vs_coin_flip": baselines.binomial_test_extremes(deciles),
        "best_baseline_edge": metrics.edge_vs_half_spread(
            preds[best], d["move"][te], spr[te], d["mid"][te], d["meta"]["tick"]),
        "micro_price_g1_ticks": {
            f"spread{s}": mp.g1_ticks_[(s - 1) * mp.n_imb:s * mp.n_imb].round(4).tolist()
            for s in range(1, mp.max_spread + 1)},
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "baselines.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(out / "baseline_preds.npz", test_idx=te, **preds)
    if figure:
        plot_deciles(deciles, figure, title=f"{te.size:,} test samples")
    return result


def plot_deciles(rows: list[dict], path: str | Path, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = np.array([r["imbalance_mean"] for r in rows])
    s = np.array([r["share_up"] for r in rows])
    lo = np.array([r["ci_lo"] for r in rows])
    hi = np.array([r["ci_hi"] for r in rows])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], ls="--", color="#999", label="weighted mid: P(up) = I")
    ax.errorbar(m, s, yerr=[s - lo, hi - s], fmt="o", color="#08519c", capsize=3,
                label="observed, 95% CI")
    ax.set_xlabel("top-of-book imbalance  I = Q_bid / (Q_bid + Q_ask)")
    ax.set_ylabel("share of next mid moves that are up")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(f"Imbalance deciles. {title}", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
