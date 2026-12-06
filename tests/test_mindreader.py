import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from mindreader import baselines, controls, features, metrics, pipeline, sources, synthetic, windows  # noqa: E402
from mindreader.interpret import labels, patching, probes  # noqa: E402

try:
    features.find_engine()
    ENGINE = True
except FileNotFoundError:
    ENGINE = False

needs_engine = pytest.mark.skipif(not ENGINE, reason="C++ engine not built")


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("synth")
    csv = synthetic.write_book_ticker(tmp / "quotes.csv", synthetic.simulate(120_000, seed=3))
    return tmp, csv


# --- C++ replay through Python ---------------------------------------------

@needs_engine
def test_features_and_labels_are_consistent(synth):
    tmp, csv = synth
    meta = features.build_features([csv], tmp / "feat")
    d = features.load_features(tmp / "feat")
    assert meta["tick"] == pytest.approx(0.1)
    assert d["x"].shape == (meta["samples"], 9)
    assert np.all(np.diff(d["ts"]) >= 0)
    # A sample's label is the sign of the next non-zero mid change after it.
    mid = d["mid"]
    labelled = np.flatnonzero(d["label"] >= 0)
    for i in np.random.default_rng(0).choice(labelled, 300, replace=False):
        j = i + 1
        while mid[j] == mid[i]:
            j += 1
        assert d["label"][i] == int(mid[j] > mid[i])
        assert d["move"][i] == pytest.approx((mid[j] - mid[i]) / 0.1, abs=1e-3)


@needs_engine
def test_zip_input_matches_csv(synth):
    tmp, csv = synth
    z = tmp / "day.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.write(csv, "day.csv")
    features.build_features([csv], tmp / "a")
    features.build_features([z], tmp / "b")
    a, b = features.load_features(tmp / "a"), features.load_features(tmp / "b")
    np.testing.assert_array_equal(a["x"], b["x"])
    np.testing.assert_array_equal(a["label"], b["label"])


@needs_engine
def test_baselines_end_to_end(synth, tmp_path):
    tmp, csv = synth
    features.build_features([csv], tmp / "feat2")
    res = pipeline.run_baselines(tmp / "feat2", tmp_path / "res", window=32,
                                 figure=tmp_path / "dec.png")
    assert (tmp_path / "dec.png").exists()
    for name in ("weighted_mid", "micro_price", "logistic_current", "logistic_history"):
        assert res["scores"][name]["auc"] > 0.6          # imbalance is informative here
    assert res["features_used"][-1] == "last_move_sign"  # a few hours: no time of day
    shares = [r["share_up"] for r in res["imbalance_deciles_test"]]
    assert shares[-1] > shares[0] + 0.3
    p = np.load(tmp_path / "res" / "baseline_preds.npz")
    assert p["test_idx"].size == res["split"]["test"]


# --- splits and windows ----------------------------------------------------

def test_split_embargo():
    n = 5000
    ts = np.arange(n) * 10
    wait = np.full(n, 35.0)            # labels settle 35 ms (3.5 samples) later
    label = np.ones(n, dtype=np.int8)
    s = windows.chronological_split(ts, wait, label, window=20)
    for a, b in ((s.train, s.val), (s.val, s.test)):
        assert b[0] >= a[-1] + 20                 # no window spans the boundary
        assert ts[b[0]] > ts[a[-1]] + 35          # the last label settled first
    assert s.train[0] == 19                        # first full window


def test_standardise_uses_training_rows_only():
    x = np.concatenate([np.zeros((100, 2)), np.full((100, 2), 50.0)])
    xs, norm = windows.standardise(x, np.arange(10, 90), window=5)
    assert norm["mean"] == [0.0, 0.0]


def test_model_columns_drop_time_of_day_on_short_data():
    names = ["imbalance", "tod_sin", "tod_cos"]
    assert windows.model_columns(names, np.array([0, 3_600_000])) == [0]
    assert windows.model_columns(names, np.array([0, 30 * 86_400_000])) == [0, 1, 2]


def test_gather_shapes():
    x = np.arange(20, dtype=float).reshape(10, 2)
    w = windows.gather(x, np.array([4, 9]), 3)
    assert w.shape == (2, 3, 2)
    np.testing.assert_array_equal(w[0, -1], x[4])


# --- baselines and metrics ---------------------------------------------------

def test_micro_price_learns_states():
    rng = np.random.default_rng(1)
    imb = rng.random(20000)
    spread = rng.choice([1, 2], 20000)
    y = (rng.random(20000) < imb).astype(int)
    move = np.where(y == 1, 1.0, -1.0)
    mp = baselines.MicroPrice().fit(imb, spread, y, move)
    p = mp.predict_proba(np.array([0.05, 0.95]), np.array([1, 1]))
    assert p[0] < 0.15 and p[1] > 0.85
    assert mp.g1(np.array([0.95]), np.array([1]))[0] > 0.7


def test_deciles_and_wilson():
    rng = np.random.default_rng(2)
    imb = rng.random(5000)
    y = (rng.random(5000) < imb).astype(int)
    rows = baselines.imbalance_deciles(imb, y)
    assert sum(r["n"] for r in rows) == 5000
    for r in rows:
        assert r["ci_lo"] <= r["share_up"] <= r["ci_hi"]


def test_edge_of_a_perfect_predictor():
    move = np.array([1.0, -1.0, 2.0, -1.0])
    p = np.where(move > 0, 0.9, 0.1)
    e = metrics.edge_vs_half_spread(p, move, np.ones(4), np.full(4, 100.0), 0.1, thresholds=(0.0,))[0]
    assert e["edge_ticks"] == pytest.approx(np.abs(move).mean())
    assert e["half_spread_ticks"] == pytest.approx(0.5)


def test_paired_test_detects_a_better_model():
    rng = np.random.default_rng(3)
    p_true = rng.random(20000)
    y = (rng.random(20000) < p_true).astype(int)
    r = metrics.paired_logloss_test(y, p_true, np.full(20000, 0.5))
    assert r["t"] > 5 and r["p_value"] < 1e-4


def test_controls_by_bucket():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 4000)
    rows = controls.by_bucket(y, rng.random(4000), rng.random(4000), np.repeat([1, 2], 2000),
                              controls.SPREAD_NAMES)
    assert [r["bucket"] for r in rows] == ["1 tick", "2 ticks"]


# --- interpretability maths ------------------------------------------------------

def test_probe_finds_a_linear_feature_and_not_noise():
    rng = np.random.default_rng(5)
    t = rng.standard_normal(4000)
    w = rng.standard_normal(32)
    acts = np.outer(t, w) + 0.1 * rng.standard_normal((4000, 32))
    r = probes.fit_probe(acts, t)
    assert r["r2"] > 0.95
    assert abs(r["direction"] @ (w / np.linalg.norm(w))) > 0.95
    assert probes.fit_probe(rng.standard_normal((4000, 32)), t)["r2"] < 0.05


def test_probe_table_has_controls():
    rng = np.random.default_rng(6)
    acts = rng.standard_normal((1000, 3, 8))
    rows = probes.probe_table(acts, {"a": acts[:, 1, 0]}, rng.standard_normal((1000, 3, 8)))
    assert len(rows) == 3 and all("r2_random_net" in r for r in rows)
    assert rows[1]["r2"] > 0.99


def test_patching_maths():
    rng = np.random.default_rng(7)
    h, src, u = rng.standard_normal((50, 16)), rng.standard_normal((50, 16)), rng.standard_normal(16)
    un = u / np.linalg.norm(u)
    np.testing.assert_allclose(patching.remove_direction(h, u) @ un, 0, atol=1e-12)
    r = patching.replace_component(h, src, u)
    np.testing.assert_allclose(r @ un, src @ un)
    np.testing.assert_allclose(r - (r @ un)[:, None] * un, h - (h @ un)[:, None] * un, atol=1e-12)
    lo, hi = np.zeros(10), np.ones(10)
    assert patching.restoration(hi, lo, hi) == pytest.approx(1.0)
    assert patching.restoration(lo, lo, hi) == pytest.approx(0.0)


def test_matched_pairs_share_spread():
    rng = np.random.default_rng(8)
    imb, spread = rng.random(2000), rng.choice([1, 2], 2000)
    pairs = patching.matched_pairs(imb, spread, 300)
    assert len(pairs) == 300
    assert np.all(spread[pairs[:, 0]] == spread[pairs[:, 1]])
    assert np.all(imb[pairs[:, 0]] >= 0.7) and np.all(imb[pairs[:, 1]] <= 0.3)


def test_feature_labelling():
    rng = np.random.default_rng(9)
    q = {"imbalance": rng.random(3000), "spread": rng.random(3000)}
    codes = np.column_stack([np.maximum(q["imbalance"] - 0.2, 0), np.maximum(rng.standard_normal(3000), 0),
                             np.zeros(3000)])
    out = labels.label_features(codes, q)
    assert out[0]["best_match"] == "imbalance" and out[0]["status"] == "named"
    assert out[1]["status"] == "unnamed"
    assert out[2]["status"] == "dead"


# --- data sources ----------------------------------------------------------------

def test_hyperliquid_message_parsing():
    msg = {"channel": "l2Book", "data": {"coin": "BTC", "time": 1700000000123, "levels": [
        [{"px": "97000.0", "sz": "1.5", "n": 3}], [{"px": "97001.0", "sz": "0.2", "n": 1}]]}}
    assert sources.top_of_book(msg) == ["97000.0", "1.5", "97001.0", "0.2", 1700000000123, 1700000000123]
    assert sources.top_of_book({"channel": "subscriptionResponse"}) is None


# --- PyTorch parts (run where torch is installed) --------------------------------

def _torch():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


needs_torch = pytest.mark.skipif(not _torch(), reason="PyTorch not installed")


@needs_torch
def test_model_shapes_and_patch_identity():
    import torch
    from mindreader.model import BookTransformer, ModelConfig

    m = BookTransformer(ModelConfig(n_features=7, window=16, d_model=32, n_layers=2)).eval()
    x = torch.randn(5, 16, 7)
    logit, resid = m(x, return_resid=True)
    assert logit.shape == (5,) and resid.shape == (5, 3, 32)
    same = m(x, patch={1: lambda h: h})
    torch.testing.assert_close(same, logit)
    # The embedding is per position, so an early change leaves the last
    # position's layer-0 vector alone, but attention carries it into block 1.
    x2 = x.clone()
    x2[:, 0] += 10
    _, r2 = m(x2, return_resid=True)
    torch.testing.assert_close(r2[:, 0], resid[:, 0])
    assert not torch.allclose(r2[:, 1], resid[:, 1])
    # Causal: changing the last position cannot change what earlier positions see,
    # so patching the last position at layer 2 equals patching nothing upstream.
    zero = m(x, patch={2: lambda h: torch.zeros_like(h)})
    assert zero.shape == (5,)


@needs_torch
@needs_engine
def test_train_and_interpret_smoke(synth, tmp_path):
    from mindreader.interpret.run import interpret
    from mindreader.train import train

    tmp, csv = synth
    features.build_features([csv], tmp_path / "feat")
    pipeline.run_baselines(tmp_path / "feat", tmp_path / "res", window=16)
    res = train(tmp_path / "feat", tmp_path / "run", window=16, epochs=1, batch=256,
                max_steps_per_epoch=50, baselines_dir=tmp_path / "res", d_model=32)
    assert 0 < res["test"]["auc"] < 1
    assert "vs_baseline" in res
    out = interpret(tmp_path / "run", n=3000, n_pairs=300, n_random=2)
    assert out["probes"] and out["ablation"] and "patching" in out
