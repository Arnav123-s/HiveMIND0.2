// Linux synthetic preflight. No external inputs, fitting or loss calculation.
#include "counter.hpp"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <numeric>
#include <omp.h>
#include <sched.h>
#include <sys/resource.h>
#include <vector>

namespace {
using namespace k29;
using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

std::array<int, 4> workers() {
    std::array<int, 4> cpus{-1, -1, -1, -1};
#pragma omp parallel
    {
        cpu_set_t mask;
        if (omp_get_num_threads() == 4 && sched_getaffinity(0, sizeof(mask), &mask) == 0
            && CPU_COUNT(&mask) == 1)
            cpus[omp_get_thread_num()] = sched_getcpu();
    }
    std::sort(cpus.begin(), cpus.end());
    check(cpus[0] >= 0 && std::adjacent_find(cpus.begin(), cpus.end()) == cpus.end(),
          "need four individually pinned CPU workers");
    return cpus;
}

Logits synthetic_base(uint32_t prefix) {
    Logits z{};
    for (unsigned b = 0; b < 256; ++b)
        z[b] = (int((prefix + b * 73) & 255) - 128) / 16.0;
    return z;
}

// Independent slow oracle. Scan only bytes already consumed by the score callback.
Counts reference(const Bytes& prefix) {
    Counts rows{};
    for (size_t k = 2; k <= 6 && k < prefix.size(); ++k) {
        for (size_t i = k; i < prefix.size(); ++i) {
            if (!std::memcmp(prefix.data()+i-k, prefix.data()+prefix.size()-k, k))
                ++rows[k-2][prefix[i]];
        }
    }
    return rows;
}

struct Frame {
    Prediction prediction;
    Counts rows;
};
static_assert(sizeof(Frame) == 256 * (2 * sizeof(double) + 5 * sizeof(uint64_t)));

struct Checks {
    double logit_error = 0, probability_error = 0;
    size_t zero_frames = 0, changed = 0, replayed = 0, consumed = 0;

    // The file is a scratch trace produced by this process. Compare exact
    // predictions and all count rows, including the commitment at EOF.
    void verify(Counter& c, const Bytes& doc, FILE* file, bool freeze, size_t compare = 0) {
        Bytes prefix;
        uint32_t state = 29;
        enum { next, committed, read } phase = next;
        Frame before{};
        const auto base = [&] {
            check(phase == next, "predict before prior score");
            return synthetic_base(state);
        };
        c.document(base, [&](const Prediction& p) {
            check(phase == next, "duplicate commit");
            before = {p, c.counts()};
            check(before.rows == (freeze ? Counts{} : reference(prefix)), "integer counts");
            const auto& q = p.probability;
            check(std::abs(std::accumulate(q.begin(), q.end(), 0.0) - 1) < 1e-12,
                  "normalization");
            const auto z = synthetic_base(state);
            if (freeze) {
                check(c.records() == 0, "frozen writes");
                const double peak = *std::max_element(z.begin(), z.end());
                double total = 0;
                for (double x : z) total += std::exp(x - peak);
                for (unsigned b = 0; b < 256; ++b) {
                    const double want = std::exp(z[b] - peak) / total;
                    logit_error = std::max(logit_error, std::abs(z[b] - p.logits[b]));
                    probability_error = std::max(probability_error, std::abs(want - q[b]));
                }
                ++zero_frames;
            } else {
                if (p.logits != z) ++changed;
                if (!compare) {
                    check(std::fwrite(&before, sizeof(Frame), 1, file) == 1, "trace write");
                } else if (prefix.size() < compare) {
                    Frame expected;
                    check(std::fread(&expected, sizeof(Frame), 1, file) == 1, "trace read");
                    check(!std::memcmp(&before, &expected, sizeof(Frame)), "prefix replay");
                    ++replayed;
                }
            }
            phase = committed;
        }, [&]() -> int {
            check(phase == committed, "read before commit");
            if (prefix.size() == doc.size()) return -1;
            phase = read;
            return doc[prefix.size()];
        }, [&](uint8_t b, double q) {
            check(phase == read && before.prediction.probability[b] == q && q > 0,
                  "uncommitted probability");
            check(before.rows == c.counts(), "update before score");
            prefix.push_back(b);
            state = state * 257 + b;
            phase = next;
            ++consumed;
        }, freeze);
        check(phase == committed && prefix == doc, "missing or extra bytes");
        check(!c.records() && c.counts() == Counts{}, "document reset");
    }
};

long peak_rss() {
    rusage usage{};
    check(getrusage(RUSAGE_SELF, &usage) == 0, "getrusage");
    return usage.ru_maxrss * 1024L;  // Linux KiB
}

}  // namespace

int main() {
    const auto cpus = workers();
    Counter counter;
    // A single causal stream. Time base creation, normalized commitments,
    // deterministic byte generation, probability consumption, updates and resets.
    constexpr unsigned length = 32768, documents = 4;
    unsigned decoded = 0;
    const auto start = Clock::now();
    for (unsigned d = 0; d < documents; ++d) {
        uint32_t prefix = 29, rng = 29 + d, pos = 0;
        Logits committed{};
        counter.document([&] { return synthetic_base(prefix); },
                         [&](const Prediction& p) { committed = p.probability; },
                         [&]() -> int {
            if (pos == length) return -1;
            rng = rng * 1664525u + 1013904223u;
            return (pos & 128) ? pos % 17 : rng >> 24;
        }, [&](uint8_t b, double q) {
            check(q == committed[b] && q > 0, "timed commit");
            prefix = prefix * 257 + b;
            ++pos;
            ++decoded;
        });
    }
    const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    const long decode_rss = peak_rss();
    check(decoded == length * documents && seconds > 0 && decoded / seconds >= 40, "speed");

    std::vector<Bytes> docs{{}, {255}, {0, 1}, {9,79,1,0,175,2,9,79,3,0,175},
                            Bytes(300, 0), Bytes(512), Bytes(769)};
    std::iota(docs[5].begin(), docs[5].end(), 0);
    for (size_t i = 0; i < docs[6].size(); ++i) docs[6][i] = uint8_t((i % 19) * 47);
    Checks checks;
    FILE* file = std::fopen("trace.bin", "w+bx");
    check(file, "create scratch trace");
    std::vector<long> offsets;
    size_t frames = 0;
    for (const auto& doc : docs) {
        offsets.push_back(std::ftell(file));
        checks.verify(counter, doc, file, false);
        frames += doc.size() + 1;
    }
    // Replay after document-order permutation, with a different thread count.
    omp_set_num_threads(1);
    for (size_t i = docs.size(); i-- > 0;) {
        check(!std::fseek(file, offsets[i], SEEK_SET), "seek replay");
        checks.verify(counter, docs[i], file, false, docs[i].size()+1);
        checks.verify(counter, docs[i], file, true);
    }
    check(checks.replayed == frames && checks.zero_frames == frames && checks.changed > 0,
          "incomplete replay or inert live counter");
    check(checks.logit_error == 0 && checks.probability_error == 0, "zero parity");

    // Compare through the first differing byte's commitment, including tails.
    for (int mode = 0; mode < 3; ++mode) {
        auto modified = docs.back();
        size_t prefix = 320;
        if (mode == 0) modified.resize(prefix);
        if (mode == 1) std::fill(modified.begin()+prefix, modified.end(), 255);
        if (mode == 2) {
            prefix = modified.size();
            modified.insert(modified.end(), {5, 3, 1});
        }
        check(!std::fseek(file, offsets.back(), SEEK_SET), "seek suffix");
        const size_t old = checks.replayed;
        checks.verify(counter, modified, file, false, prefix + 1);
        check(checks.replayed - old == prefix + 1, "incomplete suffix comparison");
    }
    check(!std::fclose(file), "close trace");
    std::printf(
        "{\"worker_cpus\":[%d,%d,%d,%d],\"decoded_bytes\":%u,\"decode_seconds\":%.9f,"
        "\"decode_B_per_s\":%.6f,\"decode_peak_rss_bytes\":%ld,\"peak_rss_bytes\":%ld,"
        "\"table_bytes\":%zu,\"counter_object_bytes\":%zu,\"distribution_buffer_bytes\":%zu,"
        "\"replay_frames\":%zu,\"suffix_frames\":%zu,\"verified_bytes\":%zu,"
        "\"frozen_frames\":%zu,\"max_abs_logit_error\":%.17g,\"max_abs_probability_error\":%.17g,"
        "\"live_changed_frames\":%zu,\"cpu_seconds\":%.6f}\n",
        cpus[0], cpus[1], cpus[2], cpus[3], decoded, seconds, decoded / seconds,
        decode_rss, peak_rss(), Counter::table_bytes, sizeof(counter),
        sizeof(Counts) + sizeof(Logits) + sizeof(Prediction), frames, checks.replayed-frames,
        checks.consumed, checks.zero_frames, checks.logit_error, checks.probability_error,
        checks.changed, double(std::clock()) / CLOCKS_PER_SEC);
}
