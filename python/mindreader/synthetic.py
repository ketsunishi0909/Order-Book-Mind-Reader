"""A toy limit order book with a known answer, for tests and dry runs.

Only the best bid and ask queues are modelled. Each event removes or adds
size at one of them. When a queue empties, the price moves: an empty ask
queue moves the mid up, an empty bid queue moves it down.

A hidden order-flow pressure f (an AR(1) process) tilts market orders toward
one side. The current imbalance already predicts the next move, because the
thinner queue is closer to emptying. Pressure adds information that only
shows in the recent history of queue changes, so a sequence model can beat
the imbalance baseline, and we know which feature it should find.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def simulate(n_events: int, tick: float = 0.1, start_price: float = 40000.0,
             pressure_ar: float = 0.995, pressure_vol: float = 0.07, pressure_weight: float = 0.45,
             cancel_decay: float = 0.97, start_ms: int = 1_700_000_000_000,
             seed: int = 0) -> np.ndarray:
    """Return an (n_events, 5) array: ts_ms, bid, bid_qty, ask, ask_qty."""
    rng = np.random.default_rng(seed)
    bid = round(start_price / tick) * tick
    ask = bid + tick
    qb, qa = 5.0, 5.0
    f = 0.0
    ts = start_ms
    out = np.empty((n_events, 5))
    for i in range(n_events):
        f = pressure_ar * f + pressure_vol * rng.standard_normal()
        f = float(np.clip(f, -1, 1))
        ts += int(rng.exponential(40)) + 1
        u = rng.random()
        size = rng.exponential(1.0)
        if u < 0.5:  # market order or cancel: removes size
            p_ask = 0.5 + pressure_weight * f
            if rng.random() < p_ask:
                qa -= size
            else:
                qb -= size
        else:        # new limit order: adds size, slightly more on the side being hit
            if rng.random() < 0.5 - 0.1 * f:
                qa += size
            else:
                qb += size
        qb *= cancel_decay              # resting orders are cancelled over time,
        qa *= cancel_decay              # which keeps queue sizes bounded
        if qa <= 0:                     # ask queue gone: mid moves up
            gap = 2 if rng.random() < 0.2 else 1
            bid, ask = ask, ask + gap * tick
            qb, qa = rng.exponential(1.0) + 0.1, rng.exponential(5.0) + 0.5
        elif qb <= 0:                   # bid queue gone: mid moves down
            gap = 2 if rng.random() < 0.2 else 1
            bid, ask = bid - gap * tick, bid
            qb, qa = rng.exponential(5.0) + 0.5, rng.exponential(1.0) + 0.1
        elif ask - bid > tick * 1.5 and rng.random() < 0.3:  # a wide spread fills in
            if rng.random() < 0.5:
                bid += tick
                qb = rng.exponential(1.0) + 0.1
            else:
                ask -= tick
                qa = rng.exponential(1.0) + 0.1
        out[i] = (ts, bid, qb, ask, qa)
    return out


def write_book_ticker(path: str | Path, quotes: np.ndarray) -> Path:
    """Write quotes in Binance bookTicker CSV layout."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["update_id", "best_bid_price", "best_bid_qty", "best_ask_price",
                    "best_ask_qty", "transaction_time", "event_time"])
        for i, (ts, b, qb, a, qa) in enumerate(quotes):
            w.writerow([i, f"{b:.1f}", f"{qb:.4f}", f"{a:.1f}", f"{qa:.4f}", int(ts), int(ts)])
    return path
