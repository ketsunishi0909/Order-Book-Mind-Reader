// bookfeat: replay top-of-book CSV files into feature/label chunks for Python.
//
//   bookfeat --out DIR [--tick T] [--stride N] [--chunk N] FILE [FILE ...]
//
// FILE may be "-" for stdin, e.g.  unzip -p day.zip | bookfeat --out d -
// Files are read in the order given and treated as one continuous stream.
//
// DIR receives chunk_00000_{x,ts,mid,label,move,wait}.npy, ... and meta.json.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <climits>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "bookfeat.hpp"

namespace {

struct Writer {
    std::string dir;
    int chunk_index = 0;
    long long rows = 0, labelled = 0, up = 0;

    void flush(std::vector<mr::Sample>& s) {
        if (s.empty()) return;
        const size_t n = s.size();
        std::vector<float> x(n * mr::kNumFeatures), move(n), wait(n);
        std::vector<int64_t> ts(n);
        std::vector<double> mid(n);
        std::vector<int8_t> label(n);
        for (size_t i = 0; i < n; ++i) {
            for (int j = 0; j < mr::kNumFeatures; ++j) x[i * mr::kNumFeatures + j] = s[i].x[j];
            ts[i] = s[i].ts_ms;
            mid[i] = s[i].mid;
            label[i] = s[i].label;
            move[i] = s[i].next_move_ticks;
            wait[i] = s[i].wait_ms;
            labelled += s[i].label >= 0;
            up += s[i].label == 1;
        }
        char name[32];
        std::snprintf(name, sizeof name, "chunk_%05d_", chunk_index++);
        const std::string base = dir + "/" + name;
        mr::write_npy(base + "x.npy", "<f4", x.data(), 4, {n, static_cast<size_t>(mr::kNumFeatures)});
        mr::write_npy(base + "ts.npy", "<i8", ts.data(), 8, {n});
        mr::write_npy(base + "mid.npy", "<f8", mid.data(), 8, {n});
        mr::write_npy(base + "label.npy", "|i1", label.data(), 1, {n});
        mr::write_npy(base + "move.npy", "<f4", move.data(), 4, {n});
        mr::write_npy(base + "wait.npy", "<f4", wait.data(), 4, {n});
        rows += static_cast<long long>(n);
        s.clear();
    }
};

void usage() {
    std::cerr << "usage: bookfeat --out DIR [--tick T] [--stride N] [--chunk N] FILE [FILE ...]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::string out_dir;
    double tick = 0;
    int stride = 1;
    size_t chunk = 2'000'000;
    std::vector<std::string> inputs;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); std::exit(2); }
            return argv[++i];
        };
        if (a == "--out") out_dir = next();
        else if (a == "--tick") tick = std::stod(next());
        else if (a == "--stride") stride = std::stoi(next());
        else if (a == "--chunk") chunk = std::stoul(next());
        else if (a.size() > 1 && a[0] == '-' && a[1] == '-') { usage(); return 2; }
        else inputs.push_back(a);
    }
    if (out_dir.empty() || inputs.empty() || stride < 1 || chunk < 1) {
        usage();
        return 2;
    }

    try {
        const auto t0 = std::chrono::steady_clock::now();
        Writer w{out_dir};
        std::vector<mr::Sample> done;
        std::vector<mr::Quote> warmup;  // held back until the tick is known
        mr::Replayer* rp = nullptr;
        std::unique_ptr<mr::Replayer> owner;
        long long lines = 0, bad = 0, out_of_order = 0;
        int64_t last_ts = INT64_MIN;

        auto start_replay = [&]() {
            if (tick <= 0) tick = mr::infer_tick(warmup);
            owner = std::make_unique<mr::Replayer>(tick, stride);
            rp = owner.get();
            for (const auto& q : warmup) rp->push(q, done);
            warmup.clear();
        };

        for (const std::string& path : inputs) {
            std::ifstream file;
            std::istream* in = &std::cin;
            if (path != "-") {
                file.open(path);
                if (!file) throw std::runtime_error("cannot open " + path);
                in = &file;
            }
            std::string line;
            mr::Quote q;
            while (std::getline(*in, line)) {
                ++lines;
                if (!mr::parse_book_ticker(line, q)) { ++bad; continue; }
                if (q.ts_ms < last_ts) { ++out_of_order; continue; }
                last_ts = q.ts_ms;
                if (!rp) {
                    warmup.push_back(q);
                    if (tick > 0 || warmup.size() >= 200'000) start_replay();
                    continue;
                }
                rp->push(q, done);
                if (done.size() >= chunk) w.flush(done);
            }
        }
        if (!rp) start_replay();
        rp->finish(done);
        w.flush(done);

        const double secs =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::ofstream meta(out_dir + "/meta.json");
        meta << "{\n  \"feature_names\": [";
        for (int j = 0; j < mr::kNumFeatures; ++j)
            meta << (j ? ", " : "") << '"' << mr::kFeatureNames[j] << '"';
        meta << "],\n  \"tick\": " << tick << ",\n  \"stride\": " << stride
             << ",\n  \"chunks\": " << w.chunk_index << ",\n  \"samples\": " << w.rows
             << ",\n  \"labelled\": " << w.labelled << ",\n  \"up\": " << w.up
             << ",\n  \"lines_read\": " << lines << ",\n  \"lines_unparsed\": " << bad
             << ",\n  \"lines_out_of_order\": " << out_of_order
             << ",\n  \"quotes_invalid\": " << rp->n_skipped() << ",\n  \"seconds\": " << secs
             << "\n}\n";
        std::cerr << "bookfeat: " << lines << " lines -> " << w.rows << " samples (" << w.labelled
                  << " labelled) in " << secs << " s, tick " << tick << "\n";
    } catch (const std::exception& e) {
        std::cerr << "bookfeat: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
