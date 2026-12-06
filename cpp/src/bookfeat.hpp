// Top-of-book replay: turns a stream of best bid/ask updates into model
// features and next-mid-move labels.
//
// Input rows follow Binance's bookTicker layout
//   update_id, best_bid_price, best_bid_qty, best_ask_price, best_ask_qty,
//   transaction_time, event_time            (times in ms since the epoch)
// and the Hyperliquid recorder in python/ writes the same layout.
//
// For every update whose top of book changed, one sample is emitted. Its
// features use that update and earlier ones only. Its label is the direction
// of the next change in the mid price, which lies in the future.
#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace mr {

struct Quote {
    int64_t ts_ms = 0;
    double bid = 0, bid_qty = 0, ask = 0, ask_qty = 0;
};

inline constexpr int kNumFeatures = 9;
inline const std::array<const char*, kNumFeatures> kFeatureNames = {
    "imbalance",        // bid_qty / (bid_qty + ask_qty)
    "spread_ticks",     // (ask - bid) / tick
    "log_bid_qty",      // log1p(bid_qty)
    "log_ask_qty",      // log1p(ask_qty)
    "dmid_ticks",       // mid change since the previous sample, in ticks
    "log_dt_ms",        // log1p(ms since the previous sample)
    "last_move_sign",   // sign of the most recent non-zero mid change (0 before any)
    "tod_sin",          // time of day (UTC), sin
    "tod_cos",          // time of day (UTC), cos
};

// A finished sample: features plus what happened next.
struct Sample {
    int64_t ts_ms;
    double mid;
    std::array<float, kNumFeatures> x;
    int8_t label;          // 1 next mid move is up, 0 down, -1 no later move in the data
    float next_move_ticks; // size of that move, signed (0 if label is -1)
    float wait_ms;         // time until that move (0 if label is -1)
};

// Parse one CSV line. Returns false for a header, blank or malformed line.
bool parse_book_ticker(const std::string& line, Quote& q);

// Smallest positive price step seen, rounded to a clean decimal (e.g. 0.1).
double infer_tick(const std::vector<Quote>& quotes);

class Replayer {
public:
    // Every `stride`-th top-of-book change becomes a sample. "Since the
    // previous sample" features are measured from the previous emitted sample,
    // so they keep their meaning at any stride. Labels always look at every
    // update, sampled or not.
    explicit Replayer(double tick, int stride = 1) : tick_(tick), stride_(stride < 1 ? 1 : stride) {}

    // Feed quotes in time order. Finished samples are appended to `out`.
    void push(const Quote& q, std::vector<Sample>& out);
    // Flush samples still waiting for a mid move; they get label -1.
    void finish(std::vector<Sample>& out);

    long long n_skipped() const { return skipped_; }

private:
    double tick_;
    int stride_;
    long long n_changes_ = 0;
    bool have_prev_ = false;
    Quote prev_{};
    double prev_mid_ = 0;
    int last_move_sign_ = 0;
    bool have_emitted_ = false;
    int64_t emitted_ts_ = 0;
    double emitted_mid_ = 0;
    std::deque<Sample> pending_;  // samples whose next mid move has not happened yet
    long long skipped_ = 0;
};

// Write a C-order .npy array. `shape` is (rows) or (rows, cols).
void write_npy(const std::string& path, const char* descr, const void* data, size_t item_bytes,
               const std::vector<size_t>& shape);

}  // namespace mr
