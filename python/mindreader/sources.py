"""Where the quotes come from. Both write Binance's bookTicker CSV layout.

Binance USD-M futures bookTicker archive (every top-of-book change, free):
    https://data.binance.vision/data/futures/um/daily/bookTicker/BTCUSDT/BTCUSDT-bookTicker-YYYY-MM-DD.zip
Daily files exist for roughly May 2023 to March 2024; days outside that are
skipped.

Hyperliquid live book (free, no key), recorded from its WebSocket:
    wss://api.hyperliquid.xyz/ws, subscription {"type": "l2Book", "coin": "BTC"}
"""

from __future__ import annotations

import asyncio
import csv
import datetime as dt
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

BINANCE = "https://data.binance.vision/data/futures/um/daily/bookTicker"
HYPERLIQUID_WS = "wss://api.hyperliquid.xyz/ws"
HEADER = ["update_id", "best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty",
          "transaction_time", "event_time"]


def download_binance(symbol: str, start: str, end: str, out_dir: str | Path) -> list[Path]:
    """Download daily zips for dates start..end (YYYY-MM-DD). Already-present files are kept."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    day, last = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    files = []
    while day <= last:
        name = f"{symbol}-bookTicker-{day.isoformat()}.zip"
        path = out / name
        if not path.exists():
            url = f"{BINANCE}/{symbol}/{name}"
            try:
                tmp = path.with_suffix(".part")
                with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                tmp.rename(path)
                print(f"got {name}")
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
                print(f"skip {name}: not in the archive")
                day += dt.timedelta(days=1)
                continue
        files.append(path)
        day += dt.timedelta(days=1)
    return files


def record_hyperliquid(coin: str, minutes: float, out_csv: str | Path) -> Path:
    """Record the top of Hyperliquid's book for ``coin`` for ``minutes``. Needs `websockets`."""
    return asyncio.run(_record(coin, minutes, Path(out_csv)))


async def _record(coin: str, minutes: float, out_csv: Path) -> Path:
    import websockets  # optional dependency, only for recording

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + minutes * 60
    n = 0
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        while time.time() < deadline:
            try:
                async with websockets.connect(HYPERLIQUID_WS, ping_interval=20) as ws:
                    await ws.send(json.dumps({"method": "subscribe",
                                              "subscription": {"type": "l2Book", "coin": coin}}))
                    while time.time() < deadline:
                        msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                        row = top_of_book(msg)
                        if row is None:
                            continue
                        w.writerow([n, *row])
                        n += 1
                        if n % 1000 == 0:
                            f.flush()
                            print(f"{n} updates")
            except (asyncio.TimeoutError, OSError) as e:  # reconnect on a dropped socket
                print(f"reconnecting after {type(e).__name__}")
                await asyncio.sleep(1)
    print(f"wrote {n} updates to {out_csv}")
    return out_csv


def top_of_book(msg: dict):
    """Best bid/ask from an l2Book message, as bookTicker fields after update_id."""
    if msg.get("channel") != "l2Book":
        return None
    data = msg.get("data", {})
    levels = data.get("levels")
    if not levels or len(levels) < 2 or not levels[0] or not levels[1]:
        return None
    bid, ask = levels[0][0], levels[1][0]
    t = int(data["time"])
    return [bid["px"], bid["sz"], ask["px"], ask["sz"], t, t]
