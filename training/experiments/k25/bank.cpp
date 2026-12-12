// Exact eight-byte addressing. Slots contain one-based offsets, never fingerprints.
// Private ABI, with the array shapes and types checked by bank.py.
#include <cstdint>
#include <cstring>

using U = std::uint64_t;
using Offset = std::uint32_t;

static U mix(U z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// SplitMix64 finalizer. An empty slot always exists (load <= 5/8).
static U locate(const Offset *index, U mask, const U *rows, U key) {
    U pos = mix(key) & mask;
    while (index[pos] && rows[2ULL * (index[pos] - 1)] != key)
        pos = (pos + 1) & mask;
    return pos;
}

// Completed minibatches only. Immutable first write, including duplicate keys
// in a single batch. No decay, replacement, or updates to neighboring values.
extern "C" U insert_rows(Offset *index, U slots, U *rows, U size,
                         const U *keys, const U *codes, U n) {
    for (U i = 0; i < n; ++i) {
        const U pos = locate(index, slots - 1, rows, keys[i]);
        if (index[pos]) continue;
        rows[2 * size] = keys[i];
        // F passes no gradients. One SplitMix64 draw starting at the key,
        // including its Weyl increment so key zero gets a random code too.
        rows[2 * size + 1] = codes ? codes[i] : mix(keys[i] + 0x9e3779b97f4a7c15ULL);
        index[pos] = static_cast<Offset>(++size);
    }
    return size;
}

extern "C" void read_rows(const Offset *index, U slots, const U *rows,
                          const U *keys, U batch, U width, float *out) {
    for (U b = 0; b < batch; ++b) {
        for (U j = 0; j < width; ++j, out += 64) {
            Offset id = 0;
            if (j >= 7)
                id = index[locate(index, slots - 1, rows, *keys++)];
            if (!id) {
                std::memset(out, 0, 64 * sizeof(float));
                continue;
            }
            const U code = rows[2ULL * (id - 1) + 1];
            for (unsigned bit = 0; bit < 64; ++bit)
                out[bit] = (code >> bit) & 1 ? 0.375f : -0.375f;
        }
    }
}
