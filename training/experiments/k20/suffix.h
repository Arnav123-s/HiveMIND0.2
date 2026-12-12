#pragma once
#include <cstdint>

// Row-local diagonal matches. No table, stored examples, or persistent writes.
namespace k20 {
struct Evidence { int64_t byte; float bonus; };

inline Evidence find(const uint8_t* x, int t) {
    int best = 2, byte = 0;
    // Scan from nearest to farthest. A matching trigram qualifies. A longer
    // suffix wins up to length eight, after which the nearest wins any tie.
    for (int j = t - 128; j >= 2; --j) {
        if (x[j-2] != x[t-2] || x[j-1] != x[t-1] || x[j] != x[t]) continue;
        int n = 3;
        while (n < 8 && n <= j && x[j-n] == x[t-n]) ++n;
        if (n > best) {
            byte = x[j+1];
            best = n;
            if (best == 8) break;
        }
    }
    return {byte, (best - 2) * 0.5f};
}

inline void apply(const uint8_t* x, int len, int begin, float* logits) {
    for (int t = begin; t < len; ++t) {
        auto e = find(x, t);
        if (e.bonus) logits[(t-begin)*256 + e.byte] += e.bonus;
    }
}
}
