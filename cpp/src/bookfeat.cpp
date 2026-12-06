#include "bookfeat.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace mr {

namespace {

constexpr double kTwoPi = 6.283185307179586;
constexpr double kMsPerDay = 86'400'000.0;

// strtod/strtoll over a comma-separated line without allocating.
bool next_field(const char*& p, double& v) {
    char* end = nullptr;
    errno = 0;
    v = std::strtod(p, &end);
    if (end == p || errno == ERANGE) return false;
    p = end;
    if (*p == ',') ++p;
    return true;
}

int sign_of(double v) { return (v > 0) - (v < 0); }

}  // namespace

bool parse_book_ticker(const std::string& line, Quote& q) {
    const char* p = line.c_str();
    while (*p == ' ') ++p;
    if (*p == '\0' || !(std::isdigit(static_cast<unsigned char>(*p)) || *p == '-')) return false;
    double f[7];
    int n = 0;
    while (n < 7 && *p != '\0' && *p != '\r' && *p != '\n') {
        if (!next_field(p, f[n])) return false;
        ++n;
    }
    if (n < 6) return false;
    q.bid = f[1];
    q.bid_qty = f[2];
    q.ask = f[3];
    q.ask_qty = f[4];
    q.ts_ms = static_cast<int64_t>(f[5] > 0 ? f[5] : (n > 6 ? f[6] : 0));
    return true;
}

double infer_tick(const std::vector<Quote>& quotes) {
    double best = 0;
    for (size_t i = 1; i < quotes.size(); ++i) {
        for (double d : {std::fabs(quotes[i].bid - quotes[i - 1].bid),
                         std::fabs(quotes[i].ask - quotes[i - 1].ask),
                         std::fabs(quotes[i].ask - quotes[i].bid)}) {
            if (d > 1e-12 && (best == 0 || d < best)) best = d;
        }
    }
    if (best == 0) throw std::runtime_error("cannot infer tick: prices never change");
    // Snap to a clean decimal such as 0.01, 0.1, 0.5 or 1.
    const double p = std::pow(10.0, std::floor(std::log10(best)));
    const double m = std::round(best / p);
    return m * p;
}

void Replayer::push(const Quote& q, std::vector<Sample>& out) {
    if (!(q.bid > 0) || !(q.ask > q.bid) || !(q.bid_qty > 0) || !(q.ask_qty > 0)) {
        ++skipped_;
        return;
    }
    if (have_prev_ && q.bid == prev_.bid && q.ask == prev_.ask && q.bid_qty == prev_.bid_qty &&
        q.ask_qty == prev_.ask_qty)
        return;  // nothing at the top of the book changed

    const double mid = 0.5 * (q.bid + q.ask);

    // A mid move settles every sample still waiting for one.
    if (have_prev_) {
        const double move = (mid - prev_mid_) / tick_;
        if (std::fabs(move) > 1e-6) {
            for (Sample& s : pending_) {
                s.label = move > 0 ? 1 : 0;
                s.next_move_ticks = static_cast<float>(move);
                s.wait_ms = static_cast<float>(q.ts_ms - s.ts_ms);
                out.push_back(s);
            }
            pending_.clear();
            last_move_sign_ = sign_of(move);
        }
    }

    if (n_changes_++ % stride_ == 0) {
        Sample s{};
        s.ts_ms = q.ts_ms;
        s.mid = mid;
        s.label = -1;
        const double tod = std::fmod(static_cast<double>(q.ts_ms), kMsPerDay) / kMsPerDay;
        s.x = {
            static_cast<float>(q.bid_qty / (q.bid_qty + q.ask_qty)),
            static_cast<float>((q.ask - q.bid) / tick_),
            static_cast<float>(std::log1p(q.bid_qty)),
            static_cast<float>(std::log1p(q.ask_qty)),
            static_cast<float>(have_emitted_ ? (mid - emitted_mid_) / tick_ : 0.0),
            static_cast<float>(have_emitted_ ? std::log1p(std::max<int64_t>(0, q.ts_ms - emitted_ts_)) : 0.0),
            static_cast<float>(last_move_sign_),
            static_cast<float>(std::sin(kTwoPi * tod)),
            static_cast<float>(std::cos(kTwoPi * tod)),
        };
        pending_.push_back(s);
        have_emitted_ = true;
        emitted_ts_ = q.ts_ms;
        emitted_mid_ = mid;
    }

    prev_ = q;
    prev_mid_ = mid;
    have_prev_ = true;
}

void Replayer::finish(std::vector<Sample>& out) {
    for (Sample& s : pending_) out.push_back(s);
    pending_.clear();
}

void write_npy(const std::string& path, const char* descr, const void* data, size_t item_bytes,
               const std::vector<size_t>& shape) {
    std::string dims;
    size_t count = 1;
    for (size_t d : shape) {
        dims += std::to_string(d) + ",";
        count *= d;
    }
    if (shape.size() > 1) dims.pop_back();  // (n,) for 1-D, (n,m) for 2-D
    std::string header = std::string("{'descr': '") + descr +
                         "', 'fortran_order': False, 'shape': (" + dims + "), }";
    const size_t total = 10 + header.size() + 1;
    header.append((64 - total % 64) % 64, ' ');
    header.push_back('\n');

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    const unsigned char magic[] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    const uint16_t hlen = static_cast<uint16_t>(header.size());
    std::fwrite(magic, 1, sizeof magic, f);
    std::fwrite(&hlen, 2, 1, f);  // little-endian on every platform this targets
    std::fwrite(header.data(), 1, header.size(), f);
    if (count) std::fwrite(data, item_bytes, count, f);
    std::fclose(f);
}

}  // namespace mr
