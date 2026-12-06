"""Train the transformer and score it against the baselines on the same test samples."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import controls, metrics
from .features import load_features
from .model import BookTransformer, ModelConfig, device, save
from .windows import chronological_split, gather, model_columns, standardise


def prepare(feature_dir, window: int, norm: dict | None = None, cols: list[int] | None = None):
    """Features scaled as in training, the split, and everything scoring needs."""
    d = load_features(feature_dir)
    names = d["meta"]["feature_names"]
    if cols is None:
        cols = model_columns(names, d["ts"])
    split = chronological_split(d["ts"], d["wait"], d["label"], window)
    x = d["x"][:, cols]
    if norm is None:
        xs, norm = standardise(x, split.train, window)
    else:
        xs = ((x - np.asarray(norm["mean"])) / np.asarray(norm["std"])).astype(np.float32)
    return d, xs, split, cols, norm


@torch.no_grad()
def predict_logits(model: BookTransformer, xs: np.ndarray, idx: np.ndarray, window: int,
                   batch: int = 2048) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, idx.size, batch):
        xb = torch.from_numpy(gather(xs, idx[i:i + batch], window)).to(dev)
        out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def train(feature_dir, out_dir, window: int = 64, epochs: int = 10, batch: int = 512,
          lr: float = 3e-4, weight_decay: float = 0.01, patience: int = 2,
          max_steps_per_epoch: int | None = None, baselines_dir=None, seed: int = 0,
          **model_kw) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    d, xs, split, cols, norm = prepare(feature_dir, window)
    y = d["label"].astype(np.float32)
    dev = device()
    cfg = ModelConfig(n_features=len(cols), window=window, **model_kw)
    model = BookTransformer(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    names = [d["meta"]["feature_names"][i] for i in cols]
    print(f"device {dev}; features {names}; train {split.train.size:,} "
          f"val {split.val.size:,} test {split.test.size:,}")

    history, best, bad = [], np.inf, 0
    ckpt = out / "model.pt"
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        order = rng.permutation(split.train)
        steps = order.size // batch
        if max_steps_per_epoch:
            steps = min(steps, max_steps_per_epoch)
        total = 0.0
        for s in range(steps):
            idx = order[s * batch:(s + 1) * batch]
            xb = torch.from_numpy(gather(xs, idx, window)).to(dev)
            yb = torch.from_numpy(y[idx]).to(dev)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
        p_val = sigmoid(predict_logits(model, xs, split.val, window))
        val = metrics.scores(y[split.val], p_val)
        history.append({"epoch": epoch, "train_loss": total / max(steps, 1),
                        "val_log_loss": val["log_loss"], "val_auc": val["auc"],
                        "seconds": time.time() - t0})
        print(json.dumps(history[-1]))
        if val["log_loss"] < best - 1e-5:
            best, bad = val["log_loss"], 0
            save(model, ckpt, norm=norm, cols=cols, feature_names=names, feature_dir=str(feature_dir))
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)["state_dict"])
    te = split.test
    p = sigmoid(predict_logits(model, xs, te, window))
    np.savez_compressed(out / "test_preds.npz", test_idx=te, p=p)

    raw = d["x"]
    col = {n: i for i, n in enumerate(d["meta"]["feature_names"])}
    spread = raw[te, col["spread_ticks"]]
    result = {
        "config": cfg.__dict__,
        "features": names,
        "history": history,
        "test": metrics.scores(y[te], p),
        "edge": metrics.edge_vs_half_spread(p, d["move"][te], spread, d["mid"][te], d["meta"]["tick"]),
    }

    bl = Path(baselines_dir) / "baseline_preds.npz" if baselines_dir else None
    if bl and bl.exists():
        b = np.load(bl)
        if np.array_equal(b["test_idx"], te):
            name = json.loads((bl.parent / "baselines.json").read_text())["best_baseline"]
            result["best_baseline"] = name
            result["baseline_test"] = metrics.scores(y[te], b[name])
            result["vs_baseline"] = metrics.paired_logloss_test(y[te], p, b[name])
            result["controls_hour"] = controls.by_bucket(
                y[te], p, b[name], controls.hour_of_day(d["ts"][te]))
            result["controls_spread"] = controls.by_bucket(
                y[te], p, b[name], controls.spread_bucket(spread), controls.SPREAD_NAMES)
        else:
            result["vs_baseline"] = "skipped: baselines were run with another window or data"
    (out / "train.json").write_text(json.dumps(result, indent=2))
    return result
