"""Order Book Mind Reader: train a small transformer on top-of-book data, then
open it up and ask what it learned.

Pipeline
--------
record / download  raw top-of-book quotes (Hyperliquid live, Binance archive)
features           C++ replay into features and next-mid-move labels
baselines          imbalance deciles, micro-price, logistic regression
train              the transformer (PyTorch)
interpret          linear probes, sparse autoencoder, activation patching
controls           time-of-day and spread checks on every result
"""

__version__ = "0.1.0"
