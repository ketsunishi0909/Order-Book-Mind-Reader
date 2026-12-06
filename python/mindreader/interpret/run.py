"""Open a trained model: probes, sparse autoencoder, ablation and patching."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .. import metrics
from ..baselines import MicroPrice
from ..model import BookTransformer, ModelConfig, load
from ..train import prepare, sigmoid
from ..windows import gather, history_features
from . import labels, patching, probes
from .sae import train_sae


@torch.no_grad()
def residuals(model: BookTransformer, xs, idx, window, batch=2048):
    model.eval()
    dev = next(model.parameters()).device
    logits, resid = [], []
    for i in range(0, idx.size, batch):
        xb = torch.from_numpy(gather(xs, idx[i:i + batch], window)).to(dev)
        lg, r = model(xb, return_resid=True)
        logits.append(lg.cpu().numpy())
        resid.append(r.cpu().numpy())
    return np.concatenate(logits), np.concatenate(resid)


@torch.no_grad()
def patched_logits(model, xs, idx, window, layer, fn, batch=2048):
    dev = next(model.parameters()).device
    out = []
    for i in range(0, idx.size, batch):
        xb = torch.from_numpy(gather(xs, idx[i:i + batch], window)).to(dev)
        out.append(model(xb, patch={layer: fn(i, i + xb.shape[0])}).cpu().numpy())
    return np.concatenate(out)


def interpret(run_dir, n: int = 50_000, n_pairs: int = 5_000, n_random: int = 10,
              seed: int = 0) -> dict:
    run_dir = Path(run_dir)
    model, ckpt = load(run_dir / "model.pt")
    cfg = model.cfg
    W = cfg.window
    d, xs, split, cols, _ = prepare(ckpt["feature_dir"], W, ckpt["norm"], ckpt["cols"])
    names_all = d["meta"]["feature_names"]
    col = {k: i for i, k in enumerate(names_all)}
    raw = d["x"].astype(np.float64)
    y = d["label"].astype(int)
    idx = split.test[:n]

    # What the book looks like at each sample: the quantities to look for.
    mp = MicroPrice().fit(raw[split.train, col["imbalance"]], raw[split.train, col["spread_ticks"]],
                          y[split.train], d["move"][split.train])
    q = {k: raw[idx, col[k]] for k in ("imbalance", "spread_ticks", "log_bid_qty", "log_ask_qty",
                                       "dmid_ticks", "log_dt_ms", "last_move_sign")}
    q["micro_price_g1"] = mp.g1(q["imbalance"], q["spread_ticks"])
    q.update(history_features(raw, names_all, idx))

    logit, acts = residuals(model, xs, idx, W)
    torch.manual_seed(seed + 1)
    random_net = BookTransformer(ModelConfig(**cfg.__dict__)).to(next(model.parameters()).device)
    _, acts_random = residuals(random_net, xs, idx, W)

    result: dict = {"n_samples": int(idx.size), "layers": cfg.n_layers + 1,
                    "test": metrics.scores(y[idx], sigmoid(logit))}

    # 1. Probes: what can be read out, at which layer, against a random network.
    result["probes"] = probes.probe_table(acts, q, acts_random)

    # 2. Sparse autoencoder on the last layer, each feature named if it can be.
    sae = train_sae(acts[:, -1], seed=seed)
    feats = labels.label_features(sae["codes"], q)
    result["sae"] = {k: v for k, v in sae.items() if k not in ("codes", "model")}
    result["sae"]["features"] = sorted((f for f in feats if f["status"] != "dead"),
                                       key=lambda f: -f["active"])
    result["sae"]["n_unnamed"] = sum(f["status"] == "unnamed" for f in feats)

    # 3. Directional ablation: remove a probe direction and see what breaks.
    dev = next(model.parameters()).device
    base_ll = metrics.scores(y[idx], sigmoid(logit))["log_loss"]
    ablation = []
    for target in ("imbalance", "micro_price_g1", "d_imbalance_20", "last_move_sign"):
        for layer in range(cfg.n_layers + 1):
            u = probes.fit_probe(acts[:, layer], q[target])["direction"]
            ut = torch.from_numpy(u).to(dev)
            fn = lambda a, b, ut=ut: (lambda h: h - (h @ ut)[:, None] * ut)
            ll = metrics.scores(y[idx], sigmoid(patched_logits(model, xs, idx, W, layer, fn)))["log_loss"]
            rnd = []
            for v in patching.random_unit_directions(cfg.d_model, n_random, seed + layer):
                vt = torch.from_numpy(v.astype(np.float32)).to(dev)
                fr = lambda a, b, vt=vt: (lambda h: h - (h @ vt)[:, None] * vt)
                rnd.append(metrics.scores(y[idx], sigmoid(patched_logits(model, xs, idx, W, layer, fr)))["log_loss"])
            ablation.append({"target": target, "layer": layer,
                             "log_loss_increase": ll - base_ll,
                             "random_direction_increase_mean": float(np.mean(rnd) - base_ll),
                             "random_direction_increase_max": float(np.max(rnd) - base_ll)})
    result["ablation"] = ablation

    # 4. Activation patching on high/low imbalance pairs with the same spread.
    pairs = patching.matched_pairs(q["imbalance"], q["spread_ticks"], n_pairs, seed=seed)
    if len(pairs):
        hi, lo = idx[pairs[:, 0]], idx[pairs[:, 1]]
        l_hi, r_hi = residuals(model, xs, hi, W)
        l_lo, _ = residuals(model, xs, lo, W)
        patch_rows = []
        for layer in range(cfg.n_layers + 1):
            src = torch.from_numpy(r_hi[:, layer]).to(dev)
            full = lambda a, b, s=src: (lambda h: s[a:b])
            u = torch.from_numpy(probes.fit_probe(acts[:, layer], q["imbalance"])["direction"]).to(dev)
            along = lambda a, b, s=src, u=u: (lambda h: h + ((s[a:b] - h) @ u)[:, None] * u)
            patch_rows.append({
                "layer": layer,
                "restored_full_residual": patching.restoration(
                    patched_logits(model, xs, lo, W, layer, full), l_lo, l_hi),
                "restored_imbalance_direction_only": patching.restoration(
                    patched_logits(model, xs, lo, W, layer, along), l_lo, l_hi),
            })
        result["patching"] = {"n_pairs": int(len(pairs)), "rows": patch_rows}

    (run_dir / "interpret.json").write_text(json.dumps(result, indent=2, default=float))
    plot_probes(result["probes"], run_dir / "probes.png")
    return result


def plot_probes(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    targets = sorted({r["target"] for r in rows})
    layers = sorted({r["layer"] for r in rows})
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(targets) + 1.5))
    m = np.full((len(targets), len(layers)), np.nan)
    for r in rows:
        m[targets.index(r["target"]), layers.index(r["layer"])] = r["r2"] - r.get("r2_random_net", 0)
    im = ax.imshow(m, aspect="auto", cmap="Blues", vmin=0, vmax=max(0.1, np.nanmax(m)))
    ax.set_yticks(range(len(targets)), targets, fontsize=8)
    ax.set_xticks(range(len(layers)), ["embed"] + [f"block {k}" for k in layers[1:]])
    ax.set_title("Probe R² above a random network, by layer", fontsize=10)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
