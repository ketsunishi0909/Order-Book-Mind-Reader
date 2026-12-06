# Order Book Mind Reader

**Train a small transformer on Bitcoin's order book to predict the next price
move. Then open it up and find out what it actually learned.**

The obvious thing for it to learn is the book's imbalance. With Q_b and Q_a
the sizes at the best bid and ask,

$$I = \frac{Q_b}{Q_b + Q_a}, \qquad P_w = I\,P_a + (1 - I)\,P_b$$

P_w is the weighted mid: a heavy bid pulls fair value toward the ask.
Stoikov's micro-price (*Quantitative Finance*, 2018) is the careful version.
Did the network rediscover something like it, find order flow in the book's
recent history, or learn a feature nobody has named?

- **C++17** replay engine: streams raw top-of-book files (tens of millions of
  rows a day) into features and labels
- **Python**: baselines, the transformer (PyTorch), and interpretability:
  linear probes, a sparse autoencoder, directional ablation and activation patching

## The bar comes first

A network is only worth opening if it beats the baselines **out of sample**,
on the same test samples, by more than noise:

| Baseline | What it is |
|---|---|
| Weighted mid | P(next move up) = I |
| Micro-price | P(up) and expected next move per imbalance-and-spread state, fitted on the training period (the G¹ term of Stoikov's micro-price) |
| Logistic, current book | the current sample's features |
| Logistic, with history | plus hand-made order-flow features: changes in imbalance, queue sizes and mid over the last 5 and 20 samples |

The last one is stricter than comparing with imbalance alone: if the
transformer can't beat a person's obvious order-flow features, it has learned
nothing new. The comparison uses a paired log-loss test with block standard
errors, since overlapping windows make neighbouring samples dependent.

Then two more checks:

- **Is the gain worth money?** Following the prediction means crossing the
  spread. The average next mid move in the predicted direction is compared
  with half the spread, in ticks and basis points.
- **Is it the book, or the clock?** Scores are recomputed within time-of-day
  buckets and within spread buckets (1, 2, 3+ ticks). On data shorter than a
  week, time of day is dropped as a feature, because over a few hours it is a
  clock that runs one way.

## Opening the model

| Question | Method | Why it's needed |
|---|---|---|
| What information is in the model? | Linear probes at every layer, for imbalance, spread, queue sizes, micro-price adjustment and order-flow features | A probe only shows the information is there. Each probe is also fitted on a random network of the same shape, which sets the floor |
| What has it split its activations into? | Sparse autoencoder on the last layer; each feature named by the book quantity it correlates with best | Features no quantity explains (correlation under 0.5) are the candidates for something new |
| Does it **use** a direction? | Directional ablation: remove the probe direction, measure the rise in test log loss, compare with 10 random directions | Stronger than "it's in there somewhere" |
| Which layer does the work? | Activation patching on high/low-imbalance pairs with the same spread: copy the high input's residual (or only its imbalance component) into the low run | Shows where the decision is made, and whether the imbalance direction alone carries it |

## Status

| Part | State |
|---|---|
| C++ replay engine and its tests | built and passing |
| Baselines, splits, metrics, controls | built and passing |
| Probe, ablation, patching and feature-naming maths | built and passing (NumPy) |
| Transformer, training, sparse autoencoder, interpretability run | written; their tests run where PyTorch is installed |
| Results on real data | to run |

### Dry run on a synthetic book

`mindreader synthetic` simulates a book with a known answer: imbalance
predicts the next move, and a hidden order-flow pressure adds information
that only shows in the recent history of queue changes. On 1,000,000 events,
the baselines find what was planted (test set of 149,925 samples):

| Baseline | AUC | Log loss |
|---|---:|---:|
| Weighted mid | 0.659 | 0.726 |
| Micro-price | 0.658 | 0.654 |
| Logistic, current book | 0.710 | 0.621 |
| Logistic, with history | **0.739** | **0.601** |

These are synthetic numbers that check the pipeline, not market results.
`results/synthetic/baselines.json`, `figures/synthetic_imbalance_deciles.png`.

## Run it

```bash
# C++ engine
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build -j
cpp/build/test_bookfeat

# Python (PyTorch for train/interpret; websockets for recording)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt torch websockets
pytest -q                     # all tests, including the PyTorch ones

export PYTHONPATH=python
```

**Data, option A: Binance USD-M futures top of book, free archive** (every
top-of-book change; daily files exist for about May 2023 to March 2024)

```bash
python -m mindreader download-binance --start 2023-06-01 --end 2023-06-30
python -m mindreader features data/raw/*.zip --out data/features --stride 10
```

A busy day has tens of millions of book changes. `--stride 10` keeps every
tenth as a sample. Labels still look at every change, so they stay exact.

**Data, option B: Hyperliquid's live BTC book** (free API, no key)

```bash
python -m mindreader record-hyperliquid --coin BTC --minutes 240
python -m mindreader features data/hyperliquid_btc.csv --out data/features
```

**Then:**

```bash
python -m mindreader baselines --features data/features --window 64
python -m mindreader train     --features data/features --window 64 --epochs 10
python -m mindreader interpret --run runs/model
```

Outputs: `results/baselines.json`, `figures/imbalance_deciles.png`,
`runs/model/train.json` (scores, paired test against the best baseline, edge
against half the spread, time-of-day and spread controls),
`runs/model/interpret.json` and `runs/model/probes.png`.

## Design choices worth defending

- **Labels.** The direction of the next change in the mid price, however long
  it takes, as in Stoikov's G¹. Samples with no later move are dropped.
- **No leakage across splits.** Train, validation and test are consecutive
  periods. Each part starts only after the previous part's last window has
  ended and its last label has settled.
- **Features at a sample use that update and earlier ones only.** The C++
  tests check this, and that striding leaves labels unchanged.
- **Causal attention** within each window, and the prediction is read from
  the last position, so every interpretability tool looks at one vector per
  layer.

## Layout

```
cpp/src/bookfeat.{hpp,cpp}     replay: parsing, tick inference, features, labels, .npy writer
cpp/src/main.cpp               CLI: CSV files or stdin in, chunked .npy out
python/mindreader/sources.py   Binance archive download, Hyperliquid recorder
python/mindreader/windows.py   embargoed chronological split, windows, history features
python/mindreader/baselines.py imbalance deciles, micro-price, logistic baselines
python/mindreader/metrics.py   scores, paired log-loss test, edge vs half spread
python/mindreader/controls.py  time-of-day and spread buckets
python/mindreader/model.py     the transformer, with residual read-out and patching hooks
python/mindreader/train.py     training with early stopping, test scoring
python/mindreader/interpret/   probes, sparse autoencoder, ablation and patching
```

## Limits

- Top of book only. Deeper levels and trades would add information this model
  can't see.
- One instrument and one venue at a time.
- A probe or a sparse-autoencoder feature that correlates with a quantity is
  a hypothesis. The ablation and patching results are the evidence.

## References

- Stoikov, S. (2018). The micro-price: a high-frequency estimator of future prices. *Quantitative Finance* 18(12).
- Cartea, Á., Jaimungal, S. and Penalva, J. (2015). *Algorithmic and High-Frequency Trading*. Cambridge University Press.
- Bricken, T. et al. (2023). Towards Monosemanticity: Decomposing Language Models With Dictionary Learning. *Transformer Circuits Thread*.
- Meng, K. et al. (2022). Locating and Editing Factual Associations in GPT. *NeurIPS*. (activation patching)
