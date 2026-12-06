"""Command line: python -m mindreader <command> --help"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="mindreader")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synthetic", help="toy book with a known hidden order-flow signal")
    s.add_argument("--events", type=int, default=1_000_000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="data/synthetic.csv")

    b = sub.add_parser("download-binance", help="Binance USD-M bookTicker daily zips")
    b.add_argument("--symbol", default="BTCUSDT")
    b.add_argument("--start", required=True, help="YYYY-MM-DD")
    b.add_argument("--end", required=True, help="YYYY-MM-DD")
    b.add_argument("--out", default="data/raw")

    r = sub.add_parser("record-hyperliquid", help="record Hyperliquid's live top of book")
    r.add_argument("--coin", default="BTC")
    r.add_argument("--minutes", type=float, default=60)
    r.add_argument("--out", default="data/hyperliquid_btc.csv")

    f = sub.add_parser("features", help="C++ replay into features and labels")
    f.add_argument("inputs", nargs="+", help="CSV files or Binance zips, oldest first")
    f.add_argument("--out", default="data/features")
    f.add_argument("--stride", type=int, default=1, help="keep every Nth book change")
    f.add_argument("--tick", type=float)

    bl = sub.add_parser("baselines", help="imbalance deciles, micro-price, logistic baselines")
    bl.add_argument("--features", default="data/features")
    bl.add_argument("--out", default="results")
    bl.add_argument("--window", type=int, default=64)
    bl.add_argument("--figure", default="figures/imbalance_deciles.png")

    t = sub.add_parser("train", help="train the transformer (needs PyTorch)")
    t.add_argument("--features", default="data/features")
    t.add_argument("--out", default="runs/model")
    t.add_argument("--baselines", default="results")
    t.add_argument("--window", type=int, default=64)
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--d-model", type=int, default=64)
    t.add_argument("--layers", type=int, default=2)
    t.add_argument("--heads", type=int, default=4)
    t.add_argument("--max-steps", type=int, help="cap on steps per epoch")
    t.add_argument("--seed", type=int, default=0)

    i = sub.add_parser("interpret", help="probes, sparse autoencoder, patching (needs PyTorch)")
    i.add_argument("--run", default="runs/model")
    i.add_argument("--samples", type=int, default=50_000)

    a = ap.parse_args(argv)
    if a.cmd == "synthetic":
        from .synthetic import simulate, write_book_ticker
        print(write_book_ticker(a.out, simulate(a.events, seed=a.seed)))
    elif a.cmd == "download-binance":
        from .sources import download_binance
        files = download_binance(a.symbol, a.start, a.end, a.out)
        print(f"{len(files)} files in {a.out}")
    elif a.cmd == "record-hyperliquid":
        from .sources import record_hyperliquid
        record_hyperliquid(a.coin, a.minutes, a.out)
    elif a.cmd == "features":
        from .features import build_features
        inputs = sorted(a.inputs) if all(Path(p).suffix == ".zip" for p in a.inputs) else a.inputs
        print(json.dumps(build_features(inputs, a.out, a.stride, a.tick), indent=2))
    elif a.cmd == "baselines":
        from .pipeline import run_baselines
        res = run_baselines(a.features, a.out, a.window, a.figure)
        print(json.dumps({k: res[k] for k in ("split", "scores", "best_baseline")}, indent=2))
    elif a.cmd == "train":
        from .train import train
        res = train(a.features, a.out, window=a.window, epochs=a.epochs, batch=a.batch, lr=a.lr,
                    max_steps_per_epoch=a.max_steps, baselines_dir=a.baselines, seed=a.seed,
                    d_model=a.d_model, n_layers=a.layers, n_heads=a.heads)
        print(json.dumps({k: res.get(k) for k in ("test", "baseline_test", "vs_baseline")}, indent=2))
    elif a.cmd == "interpret":
        from .interpret.run import interpret
        res = interpret(a.run, n=a.samples)
        print(json.dumps({k: res.get(k) for k in ("test", "patching")}, indent=2, default=float))


if __name__ == "__main__":
    main()
