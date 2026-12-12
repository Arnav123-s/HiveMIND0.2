#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

namespace k29 {

constexpr unsigned first_order = 2, last_order = 6;
constexpr unsigned orders = last_order - first_order + 1;
constexpr unsigned slots = 1u << 22;
constexpr unsigned capacity = 1'000'000;  // shared distinct (order, context, byte) records
using Row = std::array<uint64_t, 256>;
using Counts = std::array<Row, orders>;
using Logits = std::array<double, 256>;

struct Prediction {
    Logits logits;
    Logits probability;
};

// Fixed, untrained log-linear mix for exercising the interface. Add-one
// smoothing constants cancel in softmax. Preserve even signed zeros on misses.
inline Prediction mix(Logits base, const Counts& counts) {
    for (double x : base)
        if (!std::isfinite(x)) throw std::invalid_argument("nonfinite base logit");
    // Each output is independent. Normalize serially in byte order for replay.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (unsigned b = 0; b < 256; ++b) {
        for (const Row& row : counts)
            if (row[b]) base[b] += std::log1p(double(row[b])) / orders;
    }
    Prediction result{base, {}};
    double peak = *std::max_element(base.begin(), base.end()), sum = 0;
    for (unsigned b = 0; b < 256; ++b)
        sum += result.probability[b] = std::exp(base[b] - peak);
    for (double& p : result.probability) p /= sum;
    return result;
}

// SplitMix64 with a fixed increment. The context packs the most recent byte
// in the low octet. Separate directories distinguish orders and leading zeros.
inline unsigned slot(uint64_t context) {
    uint64_t x = context + UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return unsigned((x ^ (x >> 31)) & (slots - 1));
}

namespace detail {

// One presence bit per address. Blocks of 128 slots share a chain for the
// sparse rows. Full tags disambiguate both block neighbours and hash collisions.
// Links are one-based, zero terminates the chain.
struct Directory {
    uint64_t occupied[slots / 64];
    uint32_t heads[slots / 128];

    uint32_t find(unsigned s) const {
        return (occupied[s / 64] >> (s % 64)) & 1 ? heads[s / 128] : 0;
    }
    void insert(unsigned s, uint32_t record, uint32_t& next) {
        occupied[s / 64] |= UINT64_C(1) << (s % 64);
        next = heads[s / 128];
        heads[s / 128] = record;
    }
};

struct Tables {
    Directory index[orders];
    uint64_t tag[capacity];  // up to 48 context bits and the next byte
    uint64_t count[capacity];
    uint32_t link[capacity];
};

}  // namespace detail

// One stream per instance. Only document() can mutate the prefix or tables.
// The reader returns a byte in [0,255] or -1 at EOF. The final speculative
// commitment is discarded at EOF, without a score or update.
class Counter {
    std::unique_ptr<detail::Tables> tables = std::make_unique<detail::Tables>();
    uint64_t history = 0;
    unsigned available = 0;
    uint32_t used = 0;
    bool active = false;

    unsigned eligible() const { return available < first_order ? 0 : available - first_order + 1; }
    uint64_t context(unsigned i) const {
        return history & ((UINT64_C(1) << (8 * (i + first_order))) - 1);
    }

    void learn(uint8_t byte) {
        // Resolve every write before making any changes. No eviction, truncation
        // or partial multi-order write if a count or the record pool is full.
        auto& t = *tables;
        uint32_t hit[orders]{}, missing = 0;
        for (unsigned i = 0; i < eligible(); ++i) {
            const uint64_t c = context(i), key = (c << 8) | byte;
            uint32_t r = t.index[i].find(slot(c));
            while (r && t.tag[r-1] != key) r = t.link[r-1];
            if (!r) ++missing;
            else if (t.count[r-1] == std::numeric_limits<uint64_t>::max())
                throw std::overflow_error("K29 count exhausted");
            hit[i] = r;
        }
        if (missing > capacity - used) throw std::length_error("K29 record pool exhausted");
        for (unsigned i = 0; i < eligible(); ++i) {
            if (hit[i]) {
                ++t.count[hit[i]-1];
            } else {
                const uint64_t c = context(i);
                t.tag[used] = (c << 8) | byte;
                t.count[used] = 1;
                t.index[i].insert(slot(c), used + 1, t.link[used]);
                ++used;
            }
        }
    }

    void clear() noexcept {
        // Unreachable records are also erased. No prefix survives an exception.
        std::memset(tables.get(), 0, sizeof(*tables));
        history = available = used = 0;
        active = false;
    }

public:
    static constexpr std::size_t table_bytes = sizeof(detail::Tables);

    Counter() = default;
    Counter(const Counter&) = delete;
    Counter& operator=(const Counter&) = delete;

    uint32_t records() const { return used; }

    Counts counts() const {
        Counts rows{};
        const auto& t = *tables;
        for (unsigned i = 0; i < eligible(); ++i) {
            const uint64_t c = context(i);
            for (uint32_t r = t.index[i].find(slot(c)); r; r = t.link[r-1]) {
                const uint64_t key = t.tag[r-1];
                if ((key >> 8) == c) rows[i][uint8_t(key)] = t.count[r-1];
            }
        }
        return rows;
    }

    template<class Base, class Commit, class Read, class Score>
    void document(Base base, Commit commit, Read read, Score score, bool freeze_counts = false) {
        if (active) throw std::logic_error("nested K29 document");
        active = true;
        struct Reset {
            Counter& counter;
            ~Reset() { counter.clear(); }
        } reset{*this};

        for (;;) {
            const Prediction p = mix(base(), counts());
            commit(p);
            const int b = read();
            if (b == -1) return;
            if (b < 0 || b > 255) throw std::out_of_range("non-byte input");
            score(uint8_t(b), p.probability[b]);
            if (!freeze_counts) learn(uint8_t(b));
            history = ((history << 8) | unsigned(b)) & UINT64_C(0xffffffffffff);
            if (available < last_order) ++available;
        }
    }
};

}  // namespace k29
