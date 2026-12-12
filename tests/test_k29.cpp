#include "training/experiments/k29/counter.hpp"

#include <cassert>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

#ifdef NDEBUG
#error "K29 tests require assertions"
#endif

using namespace k29;
using Bytes = std::vector<uint8_t>;

static Logits base() {
    Logits z{};
    for (int b = 0; b < 256; ++b) z[b] = (b - 125) / 32.0;
    z[4] = -0.0;
    return z;
}

static void discard(const Prediction&) {}
static void consume(uint8_t, double) {}

static void geometry_and_hash() {
    static_assert(first_order == 2 && last_order == 6 && orders == 5);
    static_assert(slots == 4'194'304);
    static_assert(sizeof(Counts) == 5 * 256 * 8);
    static_assert(Counter::table_bytes == 5 * (slots / 8 + slots / 128 * 4)
                                         + capacity * (8 + 8 + 4));
    static_assert(Counter::table_bytes == 23'276'800);
    assert(slot(0) == 1953199 && slot(0xffff) == 3693942 && slot(0xff123abc6dab) == 1617944);
}

// Reference uses complete variable-length byte strings, no rolling key or hash.
static void compare_every_prefix(const Bytes& input) {
    Counter counter;
    std::map<Bytes, Row> oracle;
    Bytes prefix;
    Counts before{};
    enum { predict, reveal, score } phase = predict;
    Logits probabilities{};
    size_t consumed = 0;
    counter.document([&] {
        assert(phase == predict);
        return base();
    }, [&](const Prediction& p) {
        assert(phase == predict);
        before = counter.counts();
        for (unsigned k = 2; k <= 6; ++k) {
            Row want{};
            if (prefix.size() >= k) want = oracle[Bytes(prefix.end()-k, prefix.end())];
            assert(before[k-2] == want);
        }
        phase = reveal;
        // Only the reveal callback can supply the next byte.
        probabilities = p.probability;
    }, [&]() -> int {
        assert(phase == reveal && counter.counts() == before);
        if (consumed == input.size()) return -1;
        phase = score;
        return input[consumed++];
    }, [&](uint8_t b, double p) {
        assert(phase == score && counter.counts() == before);
        assert(b == input[prefix.size()] && p > 0 && p == probabilities[b]);
        for (unsigned k = 2; k <= 6 && k <= prefix.size(); ++k)
            ++oracle[Bytes(prefix.end()-k, prefix.end())][b];
        prefix.push_back(b);
        phase = predict;
    });
    assert(phase == reveal && prefix == input);
    assert(counter.records() == 0 && counter.counts() == Counts{});
}

static void all_followers_and_order() {
    Bytes data;
    for (int b = 0; b <= 255; ++b) {
        data.insert(data.end(), {0, 1, 2, 0, 254, 255, uint8_t(b)});
    }
    data.insert(data.end(), {0, 1, 2, 0, 254, 255});
    compare_every_prefix(data);
}

static void collision() {
    assert(slot(0x094f) == slot(0x00af));
    compare_every_prefix({9, 79, 1, 0, 175, 2, 9, 79, 1, 0, 175, 3, 9, 79, 0, 175});
}

static void large_counts() {
    Counter counter;
    int n = 0;
    counter.document(base, [&](const Prediction& p) {
        if (n < 3) assert(p.logits == base());
        else assert(p.logits[255] > base()[255]);
        if (n == 258 || n == 65542 || n == 70000) {
            const auto c = counter.counts();
            for (unsigned k = 2; k <= 6; ++k) assert(c[k-2][255] == n - k);
            assert(counter.records() == 5);
        }
    }, [&] { return n < 70000 ? 255 : -1; }, [&](uint8_t, double) { ++n; });
    assert(n == 70000);
}

static std::vector<Logits> trace(Counter& c, const Bytes& data, bool frozen = false) {
    std::vector<Logits> out;
    size_t pos = 0;
    c.document(base, [&](const Prediction& p) {
        if (frozen) {
            const auto z = base();
            assert(c.records() == 0 && c.counts() == Counts{});
            assert(std::memcmp(z.data(), p.logits.data(), sizeof(z)) == 0);
            long double sum = 0;
            for (double x : z) sum += std::exp((long double)x);
            for (unsigned b = 0; b < 256; ++b)
                assert(std::abs(p.probability[b] - std::exp((long double)z[b]) / sum) < 1e-15);
        }
        out.push_back(p.logits);
    }, [&] { return pos == data.size() ? -1 : int(data[pos++]); }, consume, frozen);
    assert(out.size() == data.size()+1 && c.records() == 0);
    return out;
}

static void zero_parity_and_live_control() {
    Counter counter;
    const Bytes repeated(512, 42);
    auto zero = trace(counter, repeated, true);
    assert(trace(counter, repeated) != zero);
    assert(trace(counter, repeated, true) == zero);
}

static void permutation_reset_and_suffix() {
    Counter counter;
    const Bytes a{1,2,1,2,1,2,1,2}, b{0,0,0,0,0,0,0,0,0};
    const auto first = trace(counter, a), second = trace(counter, b);
    assert(trace(counter, {}).front() == base());
    assert(trace(counter, b) == second && trace(counter, a) == first);
    auto extended = trace(counter, {1,2,1,2,1,2,1,2,0,255});
    assert(std::equal(first.begin(), first.end(), extended.begin()));
    auto changed = trace(counter, {1,2,1,2,1,2,3});
    assert(std::equal(first.begin(), first.begin()+7, changed.begin()));
}

static void failed_score_and_nested_use() {
    Counter c;
    int n = 0;
    try {
        c.document(base, discard, [] { return 7; }, [&](uint8_t, double) {
            if (++n == 8) {
                assert(c.counts()[0][7] == 5);
                try {
                    trace(c, {});
                    assert(false);
                } catch (const std::logic_error&) {}
                throw std::runtime_error("synthetic score failure");
            }
        });
        assert(false);
    } catch (const std::runtime_error&) {}
    assert(n == 8 && c.records() == 0 && c.counts() == Counts{});
    assert(trace(c, {7,7,7}).back()[7] > base()[7]);
}

static void invalid_inputs() {
    Counter c;
    for (int bad : {-2, 256}) {
        try {
            c.document(base, discard, [bad] { return bad; }, consume);
            assert(false);
        } catch (const std::out_of_range&) {}
    }
    auto z = base();
    z[255] = std::numeric_limits<double>::quiet_NaN();
    try {
        c.document([&] { return z; }, discard, [] { assert(false); return -1; }, consume);
        assert(false);
    } catch (const std::invalid_argument&) {}
}

static void full_pool_fails_closed() {
    Counter c;
    std::mt19937 rng(29);
    unsigned records = 0, steps = 0;
    try {
        c.document(base, discard, [&] { return ++steps < 205000 ? int(rng() & 255) : -1; },
                   [&](uint8_t, double) { records = c.records(); });
        assert(false);
    } catch (const std::length_error&) {}
    assert(records <= capacity && records > capacity - 5 && c.records() == 0);
    assert(trace(c, {1,2}).back() == base());
}

int main() {
    const std::pair<const char*, void(*)()> tests[] = {
        {"geometry_and_hash", geometry_and_hash},
        {"all_followers_and_order", all_followers_and_order},
        {"collision", collision},
        {"large_counts", large_counts},
        {"zero_parity_and_live_control", zero_parity_and_live_control},
        {"permutation_reset_and_suffix", permutation_reset_and_suffix},
        {"failed_score_and_nested_use", failed_score_and_nested_use},
        {"invalid_inputs", invalid_inputs},
        {"full_pool_fails_closed", full_pool_fails_closed},
    };
    for (const auto& [name, test] : tests) {
        test();
        std::printf("PASS %s\n", name);
    }
    std::printf("%zu K29 unit tests passed\n", std::size(tests));
}
