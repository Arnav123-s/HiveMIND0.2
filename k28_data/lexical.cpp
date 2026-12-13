// Complete-recall prefilters only. Every emitted witness is checked on the
// original bytes or on exact sets of normalized Unicode character sequences.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using U = std::uint32_t;
using V = std::vector<U>;
using S = std::string_view;
struct Window { U begin, end; };
static_assert(sizeof(Window) == 8);

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T> T load(const fs::path& file) {
    auto bytes = fs::file_size(file);
    constexpr auto width = sizeof(typename T::value_type);
    require(bytes % width == 0 && bytes / width < UINT32_MAX, "bad index dimensions");
    T data;
    data.resize(bytes / width);
    std::ifstream in(file, std::ios::binary);
    require(bool(in.read(reinterpret_cast<char*>(data.data()), bytes)), "read index");
    return data;
}

static void save(const fs::path& file, const V& values) {
    std::ofstream out(file, std::ios::binary);
    out.write(reinterpret_cast<const char*>(values.data()), values.size()*sizeof(U));
    out.close();
    require(bool(out), "write index");
}

struct Docs {
    std::string bytes;
    V ends;
    Docs(const fs::path& dir, std::string name)
        : bytes(load<std::string>(dir/(name + ".bin"))), ends(load<V>(dir/(name + ".end"))) {
        require(!ends.empty() && ends.back() == bytes.size() &&
                std::is_sorted(ends.begin(), ends.end()), "document boundaries");
    }
    U start(U i) const { return i ? ends[i-1] : 0; }
};

// A bucket collision can only admit more candidates. Two-pass construction
// keeps the large arrays compact. Each bucket is in increasing target order.
struct Index {
    V offsets, posts;
    U mask;
    template<class Walk> static void build(const fs::path& dir, const std::string& name,
                                          size_t bytes, Walk walk) {
        U n = 4096;
        while (n < bytes/4) n *= 2;
        V offsets(n+1);
        std::uint64_t total = 0;
        walk(n-1, [&](U key, U) { ++offsets[key]; ++total; });
        require(total < UINT32_MAX, "posting overflow; shard index");
        U pos = 0;
        for (U& count : offsets) {
            U next = pos + count;
            count = pos;
            pos = next;
        }
        V posts(total);
        walk(n-1, [&](U key, U value) { posts[offsets[key]++] = value; });
        // Bucket cursors are now the exclusive ends.
        std::move_backward(offsets.begin(), offsets.end()-1, offsets.end());
        offsets[0] = 0;
        save(dir/(name + ".offsets"), offsets);
        save(dir/(name + ".posts"), posts);
    }
    Index(const fs::path& dir, const std::string& name)
        : offsets(load<V>(dir/(name + ".offsets"))),
          posts(load<V>(dir/(name + ".posts"))), mask(offsets.size()-2) {
        require(offsets.size() >= 2 && offsets.front() == 0 &&
                offsets.back() == posts.size() && std::is_sorted(offsets.begin(), offsets.end()),
                "posting boundaries");
    }
    U length(U key) const { return offsets[key+1] - offsets[key]; }
};

static U hash(S value) {
    // Stable 32-bit FNV-1a plus avalanche. No persisted std::hash results.
    U h = 2166136261U;
    for (unsigned char c : value) h = (h ^ c) * 16777619U;
    h ^= h >> 16;
    h *= 0x7feb352dU;
    return h ^ (h >> 15);
}

static void witness(U q, U t, const std::string& kind, U a, U b, U common=0, U all=0) {
    std::cout << q << ' ' << t << ' ' << kind << ' ' << a << ' ' << b
              << ' ' << common << ' ' << all << '\n';
}

// Any run of length >=32 contains a target-aligned 24-byte anchor at a
// multiple of 9 (offset 0..8 into the run). Query all byte starts, even those
// inside UTF-8 characters. Check both directions, bounded by document edges.
static constexpr U anchor = 24;
static void build_exact(const fs::path& dir, const std::string& name) {
    Docs d(dir, name);
    Index::build(dir, name, d.bytes.size(), [&](U mask, auto add) {
        for (U t = 0; t < d.ends.size(); ++t)
            for (size_t p = d.start(t); p + anchor <= d.ends[t]; p += 9)
                add(hash(S(d.bytes.data()+p, anchor)) & mask, p);
    });
}

static void exact(const fs::path& dir, const fs::path& queries,
                  const std::string& name, const std::string& label) {
    Docs t(dir, name), q(queries, name);
    Index index(dir, name);
    auto& posts = index.posts;
    for (size_t r : posts) require(r+anchor<=t.bytes.size(), "anchor offset");
    for (U i=0; i<q.ends.size(); ++i) {
        std::vector<unsigned char> found(t.ends.size());
        for (size_t p=q.start(i); p+anchor<=q.ends[i]; ++p) {
            const char* a = q.bytes.data()+p;
            U key = hash(S(a, anchor)) & index.mask;
            U hi = index.offsets[key+1];
            for (U k=index.offsets[key]; k<hi;) {
                U r = posts[k++];
                const char* b = t.bytes.data()+r;
                if (std::memcmp(a,b,anchor) != 0) continue;
                U j = std::upper_bound(t.ends.begin(), t.ends.end(), r) - t.ends.begin();
                if (found[j] == 3) {
                    // Dense repeated bytes, e.g. source indentation.
                    if (k < hi && posts[k] < t.ends[j])
                        k = std::lower_bound(posts.begin()+k, posts.begin()+hi, t.ends[j])
                            - posts.begin();
                    continue;
                }
                U left = 0, length = anchor;
                while (length<128 && p>q.start(i)+left && r>t.start(j)+left &&
                       *(a-left-1) == *(b-left-1)) { ++left; ++length; }
                while (length<128 && p+length-left<q.ends[i] && length-left<t.ends[j]-r &&
                       a[length-left] == b[length-left]) ++length;
                if (length>=32 && !found[j]) {
                    witness(i, j, label+"32", p-left-q.start(i), r-left-t.start(j));
                    found[j] = 1;
                }
                if (length>=128) {
                    witness(i, j, label+"128", p-left-q.start(i), r-left-t.start(j));
                    found[j] = 3;
                }
            }
        }
    }
}

// Unicode code points, never bytes, whitespace tokens or model tokens. For
// <5 characters use the whole short text as a singleton to test equality.
template<class Emit> static void grams(S s, Emit emit) {
    U ring[5] = {}, n=0;
    for (U i=0; i<s.size(); ++i) {
        if ((static_cast<unsigned char>(s[i]) & 192) == 128) continue;
        if (n >= 5) emit(s.substr(ring[n%5], i-ring[n%5]));
        ring[n++%5] = i;
    }
    emit(n >= 5 ? s.substr(ring[n%5]) : s);
}

struct Passages : Docs {
    std::vector<Window> spans;
    V limits;
    explicit Passages(const fs::path& dir)
        : Docs(dir, "folded"), spans(load<std::vector<Window>>(dir/"windows.bin")),
          limits(load<V>(dir/"windows.end")) {
        require(limits.size()==ends.size() && limits.back()==spans.size(), "window inventory");
        for (U i=0; i<limits.size(); ++i) {
            require(first(i)<limits[i] && limits[i]<=spans.size(), "window count");
            for (U w=first(i); w<limits[i]; ++w) {
                auto [a,b] = spans[w];
                require(start(i)<=a && a<=b && b<=ends[i] && b-a<=512, "window range");
            }
        }
    }
    U first(U i) const { return i ? limits[i-1] : 0; }
    S view(U w) const {
        auto [a,b] = spans[w];
        return S(bytes.data()+a, b-a);
    }
};

// Adjacent passages overlap heavily; index a conservative union by groups of
// eight consecutive windows. Avoid storing one posting per overlapping gram.
struct Tile { U doc, lo, hi; };
static std::vector<Tile> tiles(const Passages& d) {
    std::vector<Tile> result;
    for (U i=0; i<d.limits.size(); ++i)
        for (U w=d.first(i); w<d.limits[i]; w+=8)
            result.push_back({i, w, std::min(w+8,d.limits[i])});
    return result;
}

static void build_grams(const fs::path& dir) {
    Passages d(dir);
    auto ranges = tiles(d);
    // A lower bound on every window's cardinality within each tile. Bucket
    // collisions only lower the bound, never rejecting a legitimate match.
    V minimum(ranges.size(), UINT32_MAX);
    std::array<U,4096> seen_at;
    seen_at.fill(UINT32_MAX);
    for (U k=0; k<ranges.size(); ++k) {
        for (U w=ranges[k].lo; w<ranges[k].hi; ++w) {
            U unique=0;
            grams(d.view(w), [&](S g) {
                auto& slot = seen_at[hash(g) & 4095];
                if (slot!=w) { ++unique; slot=w; }
            });
            minimum[k] = std::min(minimum[k],unique);
        }
    }
    save(dir/"grams.minimum", minimum);
    Index::build(dir, "grams", d.bytes.size(), [&](U mask, auto add) {
        V seen(mask+1, UINT32_MAX);
        for (U k=0; k<ranges.size(); ++k) {
            auto [doc,lo,hi] = ranges[k];
            U begin=d.spans[lo].begin, end=d.spans[hi-1].end;
            auto insert = [&](S g) {
                U key = hash(g) & mask;
                if (seen[key] != k) { seen[key]=k; add(key, k); }
            };
            // A short document is a single tile. Every multi-window document
            // here has >=448 bytes per window, so no short singleton is lost.
            grams(S(d.bytes.data()+begin, end-begin), insert);
        }
    });
}

// At most 508 five-grams in a 512B window. Exact open addressing
// avoids allocating hundreds of tiny heap nodes for each passage.
struct Set {
    struct Entry { U key; S text; };
    std::array<std::uint16_t,1024> slots;
    std::vector<Entry> entries;
    size_t size() const { return entries.size(); }
    U locate(U key, S g) const {
        U i = key & 1023;
        while (slots[i] && entries[slots[i]-1].text != g) i=(i+1)&1023;
        return i;
    }
    void fill(S text) {
        slots.fill(0);
        entries.clear();
        grams(text,[&](S g) {
            U key = hash(g), i = locate(key, g);
            if (!slots[i]) {
                entries.push_back({key,g});
                slots[i] = entries.size();
            }
        });
    }
};

static void jaccard(const fs::path& dir, const fs::path& queries) {
    Passages t(dir), q(queries);
    auto ranges = tiles(t);
    Index index(dir, "grams");
    for (auto id : index.posts) require(id<ranges.size(), "gram posting");
    auto minimum = load<V>(dir/"grams.minimum");
    require(minimum.size()==ranges.size(), "tile lower bounds");
    std::vector<std::int16_t> counts(ranges.size());
    V candidates;
    Set a, b;
    std::vector<std::pair<U,U>> order;
    for (U i=0; i<q.ends.size(); ++i) {
        std::vector<unsigned char> found(t.ends.size());
        for (U w=q.first(i); w<q.limits[i]; ++w) {
            a.fill(q.view(w));
            order.clear();
            for (auto g : a.entries) {
                U key = g.key & index.mask;
                order.emplace_back(index.length(key),key);
            }
            // For J>=1/2, |A∩B|>=ceil(|A|/2). Omit r of the most common
            // grams: every qualifying tile still gets >=ceil(|A|/2)-r votes.
            // Count once per DISTINCT query gram even on a hash collision.
            U need = (a.size()+1)/2;
            U votes = std::min(need, std::max(2U, U(a.size()/10)));
            U probe = a.size() - need + votes;
            if (probe<order.size())
                std::nth_element(order.begin(), order.begin()+probe, order.end()); // rare first
            std::fill(counts.begin(), counts.end(), 0);
            candidates.clear();
            U omitted = a.size()-probe;
            for (U h=0; h<probe; ++h) {
                U key = order[h].second;
                for (U k=index.offsets[key]; k<index.offsets[key+1]; ++k) {
                    U id = index.posts[k];
                    int count = ++counts[id];
                    // J>=1/2 also implies 3*intersection >= |A|+|B|.
                    // Give all omitted grams the benefit of a match.
                    if (count < int(votes) || 3*(count+omitted)<a.size()+minimum[id]) continue;
                    candidates.push_back(id);
                    counts[id] = -1024;  // at most 508 votes remain
                }
            }
            // Canonical witness order, independent of standard library partitioning.
            std::sort(candidates.begin(), candidates.end());
            for (U id : candidates) {
                auto [j,lo,hi] = ranges[id];
                if (found[j]) continue;
                for (U v=lo; v<hi; ++v) {
                    b.fill(t.view(v));
                    if (2*a.size()<b.size() || 2*b.size()<a.size()) continue;
                    U common = 0;
                    for (auto g : b.entries) common += a.slots[a.locate(g.key,g.text)] != 0;
                    U all = a.size()+b.size()-common;
                    if (2*common >= all) {
                        witness(i, j, "jaccard", q.spans[w].begin-q.start(i),
                                t.spans[v].begin-t.start(j), common, all);
                        found[j] = 1;
                        break;
                    }
                }
            }
        }
    }
}

int main(int argc, char** argv) try {
    U one=1;
    require(*reinterpret_cast<unsigned char*>(&one)==1, "little endian CPU required");
    if (argc==3 && S(argv[1])=="build") {
        build_exact(argv[2],"raw");
        build_exact(argv[2],"folded");
        build_grams(argv[2]);
    } else if (argc==4 && S(argv[1])=="scan") {
        exact(argv[2],argv[3],"raw","raw");
        exact(argv[2],argv[3],"folded","fold");
        jaccard(argv[2],argv[3]);
        std::cout.flush();
        require(bool(std::cout), "write hits");
    } else throw std::runtime_error("usage: search build INDEX | search scan INDEX QUERIES");
    return 0;
} catch (const std::exception& e) {
    std::cerr << "lexical: " << e.what() << '\n';
    return 1;
}
