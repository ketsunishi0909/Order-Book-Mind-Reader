#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "../src/bookfeat.hpp"

static int failures = 0;
#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);       \
            ++failures;                                                                \
        }                                                                              \
    } while (0)

static bool near(double a, double b, double tol = 1e-5) { return std::fabs(a - b) <= tol; }

static mr::Quote Q(int64_t ts, double bid, double bq, double ask, double aq) {
    mr::Quote q;
    q.ts_ms = ts;
    q.bid = bid;
    q.bid_qty = bq;
    q.ask = ask;
    q.ask_qty = aq;
    return q;
}

static void test_parse() {
    mr::Quote q;
    CHECK(!mr::parse_book_ticker(
        "update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,transaction_time,event_time", q));
    CHECK(mr::parse_book_ticker("123,42000.1,3.5,42000.2,1.25,1700000000123,1700000000125", q));
    CHECK(near(q.bid, 42000.1) && near(q.bid_qty, 3.5) && near(q.ask, 42000.2) && near(q.ask_qty, 1.25));
    CHECK(q.ts_ms == 1700000000123LL);
    CHECK(mr::parse_book_ticker("7,1.5,2,1.6,3,1700000000000,1700000000001\r", q));
    CHECK(!mr::parse_book_ticker("", q));
    CHECK(!mr::parse_book_ticker("1,2,3", q));
}

static void test_infer_tick() {
    std::vector<mr::Quote> qs{Q(0, 100.0, 1, 100.1, 1), Q(1, 100.1, 1, 100.3, 1), Q(2, 99.8, 1, 100.0, 1)};
    CHECK(near(mr::infer_tick(qs), 0.1, 1e-12));
}

// Labels are the direction of the next mid change; features come from the past.
static void test_labels_and_features() {
    mr::Replayer r(0.1);
    std::vector<mr::Sample> out;
    r.push(Q(1000, 100.0, 3, 100.1, 1), out);  // A: mid 100.05, imbalance .75
    r.push(Q(1005, 100.0, 1, 100.1, 1), out);  // B: same mid, qty change
    CHECK(out.empty());                         // nothing settled yet
    r.push(Q(1010, 100.1, 2, 100.2, 2), out);  // C: mid up one tick -> settles A and B
    CHECK(out.size() == 2);
    CHECK(out[0].label == 1 && out[1].label == 1);
    CHECK(near(out[0].next_move_ticks, 1.0) && near(out[0].wait_ms, 10.0));
    CHECK(near(out[0].x[0], 0.75));         // imbalance
    CHECK(near(out[0].x[1], 1.0));          // spread in ticks
    CHECK(near(out[0].x[6], 0.0));          // no move seen yet at A
    CHECK(near(out[1].x[5], std::log1p(5.0)));
    r.push(Q(1020, 100.0, 2, 100.1, 2), out);  // D: mid down -> settles C
    CHECK(out.size() == 3 && out[2].label == 0);
    CHECK(near(out[2].x[6], 1.0));          // at C, the last move was up
    CHECK(near(out[2].x[4], 1.0));          // C's mid is one tick above B's
    r.finish(out);
    CHECK(out.size() == 4 && out[3].label == -1);
}

static void test_duplicates_and_bad_quotes_are_ignored() {
    mr::Replayer r(0.1);
    std::vector<mr::Sample> out;
    r.push(Q(1, 100.0, 1, 100.1, 1), out);
    r.push(Q(2, 100.0, 1, 100.1, 1), out);  // unchanged
    r.push(Q(3, 100.2, 1, 100.1, 1), out);  // crossed
    r.finish(out);
    CHECK(out.size() == 1);
    CHECK(r.n_skipped() == 1);
}

static void test_stride_keeps_labels_exact() {
    mr::Replayer full(1.0), strided(1.0, 3);
    std::vector<mr::Sample> a, b;
    double bid = 100;
    for (int t = 0; t < 300; ++t) {
        bid += (t * 7 % 5 == 0) ? 1 : ((t * 3 % 7 == 0) ? -1 : 0);
        const auto q = Q(t, bid, 1 + t % 4, bid + 1, 1 + t % 3);
        full.push(q, a);
        strided.push(q, b);
    }
    full.finish(a);
    strided.finish(b);
    CHECK(b.size() == (a.size() + 2) / 3);
    for (size_t i = 0; i < b.size(); ++i) {
        CHECK(b[i].ts_ms == a[3 * i].ts_ms);
        CHECK(b[i].label == a[3 * i].label);
    }
}

// Changing later quotes may change labels, never features.
static void test_features_ignore_the_future() {
    std::vector<mr::Quote> qs;
    double bid = 100;
    for (int t = 0; t < 200; ++t) {
        bid += (t % 7 == 0) ? 1 : ((t % 11 == 0) ? -1 : 0);
        qs.push_back(Q(t * 10, bid, 1 + t % 5, bid + 1, 1 + t % 3));
    }
    auto run = [](const std::vector<mr::Quote>& in) {
        mr::Replayer r(1.0);
        std::vector<mr::Sample> out;
        for (const auto& q : in) r.push(q, out);
        r.finish(out);
        return out;
    };
    auto shocked = qs;
    for (size_t i = 150; i < shocked.size(); ++i) { shocked[i].bid += 5; shocked[i].ask += 5; }
    const auto a = run(qs), b = run(shocked);
    for (size_t i = 0; i < a.size() && a[i].ts_ms < 150 * 10; ++i)
        for (int j = 0; j < mr::kNumFeatures; ++j) CHECK(a[i].x[j] == b[i].x[j]);
}

int main() {
    test_features_ignore_the_future();
    test_parse();
    test_infer_tick();
    test_labels_and_features();
    test_duplicates_and_bad_quotes_are_ignored();
    test_stride_keeps_labels_exact();
    if (failures) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::puts("all C++ tests passed");
    return 0;
}
