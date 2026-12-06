"""Run the C++ replay engine and load what it writes."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENGINE = REPO_ROOT / "cpp" / "build" / "bookfeat"
FIELDS = ("x", "ts", "mid", "label", "move", "wait")


def find_engine(engine: str | os.PathLike | None = None) -> Path:
    for c in (engine, os.environ.get("MINDREADER_BOOKFEAT"), DEFAULT_ENGINE, shutil.which("bookfeat")):
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return Path(c)
    raise FileNotFoundError(
        "bookfeat not built. Run: cmake -S cpp -B cpp/build && cmake --build cpp/build -j")


def build_features(inputs: list[str | Path], out_dir: str | Path, stride: int = 1,
                   tick: float | None = None, engine: str | None = None) -> dict:
    """Replay quote files (CSV or Binance daily zips, in time order) into feature chunks.

    Zips are streamed into the engine without unpacking them to disk.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("chunk_*.npy"):
        old.unlink()
    cmd = [str(find_engine(engine)), "--out", str(out_dir), "--stride", str(stride)]
    if tick:
        cmd += ["--tick", repr(float(tick))]
    paths = [Path(p) for p in inputs]
    if not any(p.suffix == ".zip" for p in paths):
        subprocess.run(cmd + [str(p) for p in paths], check=True)
    else:
        proc = subprocess.Popen(cmd + ["-"], stdin=subprocess.PIPE)
        try:
            for p in paths:
                if p.suffix == ".zip":
                    with zipfile.ZipFile(p) as zf, zf.open(zf.namelist()[0]) as f:
                        shutil.copyfileobj(f, proc.stdin, 1 << 20)
                else:
                    with p.open("rb") as f:
                        shutil.copyfileobj(f, proc.stdin, 1 << 20)
                print(f"fed {p.name}")
        finally:
            proc.stdin.close()
        if proc.wait() != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    return json.loads((out_dir / "meta.json").read_text())


def load_features(feature_dir: str | Path) -> dict:
    """All chunks concatenated in time order, plus ``meta``."""
    d = Path(feature_dir)
    meta = json.loads((d / "meta.json").read_text())
    data = {}
    for field in FIELDS:
        parts = [np.load(d / f"chunk_{i:05d}_{field}.npy") for i in range(meta["chunks"])]
        data[field] = np.concatenate(parts) if parts else np.empty(0)
    data["meta"] = meta
    return data
