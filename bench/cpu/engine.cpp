#include "engine.h"
#include "engine_math.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include "native_platform.h"
#include <filesystem>
#if defined(_MSC_VER) && defined(_M_X64)
#include <immintrin.h>
#endif
#include <sstream>
#include <stdexcept>

namespace {

// Compact self-contained SHA-256 implementation for verifying p3_packed_weights.bin.
struct Sha256Ctx {
    std::uint32_t state[8];
    std::uint64_t bitlen = 0;
    std::uint8_t buf[64];
    std::size_t buflen = 0;

    static inline std::uint32_t rotr(std::uint32_t x, std::uint32_t n) {
        return (x >> n) | (x << (32 - n));
    }

    void init() {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
        bitlen = 0;
        buflen = 0;
    }

    void transform(const std::uint8_t data[64]) {
        static constexpr std::uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        std::uint32_t m[64];
        for (int i = 0; i < 16; ++i) {
            m[i] = (static_cast<std::uint32_t>(data[i * 4]) << 24) |
                   (static_cast<std::uint32_t>(data[i * 4 + 1]) << 16) |
                   (static_cast<std::uint32_t>(data[i * 4 + 2]) << 8) |
                   (static_cast<std::uint32_t>(data[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            std::uint32_t s0 = rotr(m[i - 15], 7) ^ rotr(m[i - 15], 18) ^ (m[i - 15] >> 3);
            std::uint32_t s1 = rotr(m[i - 2], 17) ^ rotr(m[i - 2], 19) ^ (m[i - 2] >> 10);
            m[i] = m[i - 16] + s0 + m[i - 7] + s1;
        }
        std::uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        std::uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            std::uint32_t ch = (e & f) ^ ((~e) & g);
            std::uint32_t temp1 = h + S1 + ch + k[i] + m[i];
            std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            std::uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const std::uint8_t* data, std::size_t len) {
        for (std::size_t i = 0; i < len; ++i) {
            buf[buflen++] = data[i];
            if (buflen == 64) {
                transform(buf);
                bitlen += 512;
                buflen = 0;
            }
        }
    }

    std::string final_hex() {
        std::size_t i = buflen;
        bitlen += buflen * 8;
        buf[i++] = 0x80;
        if (buflen < 56) {
            while (i < 56) buf[i++] = 0x00;
        } else {
            while (i < 64) buf[i++] = 0x00;
            transform(buf);
            std::memset(buf, 0, 56);
        }
        for (int j = 0; j < 8; ++j) {
            buf[63 - j] = static_cast<std::uint8_t>((bitlen >> (j * 8)) & 0xFFu);
        }
        transform(buf);
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (int s = 0; s < 8; ++s) {
            oss << std::setw(8) << state[s];
        }
        return oss.str();
    }
};

static std::array<std::uint8_t, 256> make_bit_reverse_table() {
    std::array<std::uint8_t, 256> tbl{};
    for (int v = 0; v < 256; ++v) {
        std::uint8_t r = 0;
        for (int b = 0; b < 8; ++b) {
            if ((v >> (7 - b)) & 1) r |= static_cast<std::uint8_t>(1u << b);
        }
        tbl[static_cast<std::size_t>(v)] = r;
    }
    return tbl;
}

// Fast minimal JSON field extractors tailored to p3_scales.json.
static std::size_t find_json_key(const std::string& js, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    std::size_t pos = js.find(needle);
    if (pos == std::string::npos) {
        throw std::runtime_error("Missing key in p3_scales.json: " + key);
    }
    pos = js.find(':', pos + needle.size());
    if (pos == std::string::npos) {
        throw std::runtime_error("Malformed key in p3_scales.json: " + key);
    }
    return pos + 1;
}

static std::vector<float> parse_json_float_array(const std::string& js, const std::string& key,
                                                  std::size_t count) {
    std::size_t pos = find_json_key(js, key);
    pos = js.find('[', pos);
    if (pos == std::string::npos) throw std::runtime_error("Expected '[' for " + key);
    ++pos;
    std::vector<float> out;
    out.reserve(count);
    const char* base = js.c_str();
    const char* p = base + pos;
    const char* end = base + js.size();
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',')) ++p;
        if (p >= end || *p == ']') break;
        char* next = nullptr;
        float val = std::strtof(p, &next);
        if (next == p) throw std::runtime_error("Invalid float in " + key);
        if (!std::isfinite(val)) throw std::runtime_error("Non-finite float in " + key);
        if (out.size() == count) throw std::runtime_error("Too many values in " + key);
        out.push_back(val);
        p = next;
    }
    if (out.size() != count || p >= end) throw std::runtime_error("Invalid length in " + key);
    return out;
}

static std::array<std::pair<std::size_t, std::size_t>, 4> projection_shapes(std::size_t d) {
    return {{{3*d, d}, {d, d}, {4*d, d}, {d, 4*d}}};
}

static std::string parse_json_string(const std::string& js, const std::string& key) {
    std::size_t pos = find_json_key(js, key);
    std::size_t q1 = js.find('"', pos);
    std::size_t q2 = js.find('"', q1 + 1);
    if (q1 == std::string::npos || q2 == std::string::npos || q2 - q1 - 1 > 64) {
        throw std::runtime_error("Expected string for " + key);
    }
    return js.substr(q1 + 1, q2 - q1 - 1);
}

static inline std::uint32_t popcnt64_portable(std::uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<std::uint32_t>((x * 0x0101010101010101ULL) >> 56);
}

// Stream-pack one N x K binary matrix directly from np.packbits (MSB-first) bytes
// into PR #36's NR=5, KB=512 tiled layout without allocating an unpacked byte matrix.
static void pack_weight_layer_from_p3_bytes(const std::uint8_t* raw_bytes,
                                            std::size_t rows, std::size_t k,
                                            BinaryLinearLayer& layer, bool decode_tables = false) {
    static const auto REV = make_bit_reverse_table();
    if (decode_tables && rows % LUT_ROWS) throw std::invalid_argument("Invalid decode tile");
    if (k % 64 != 0) {
        throw std::runtime_error("Expected QLinear in_features divisible by 64");
    }
    layer.out_features = rows;
    layer.in_features = k;
    const std::size_t blocks = (k + KB - 1) / KB;
    const std::size_t n_tiles = (rows + NR - 1) / NR;
    layer.packed_b.assign(n_tiles * blocks * NR * 8, 0ULL);
    layer.row_popcnt.assign(rows, 0u);
    if (decode_tables) layer.decode_words.resize(rows * (k / 32));

    const std::size_t row_bytes = k / 8;
    const std::size_t groups64 = k / 64;
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint8_t* rp = raw_bytes + r * row_bytes;
        std::uint32_t rpop = 0;
        for (std::size_t g = 0; g < groups64; ++g) {
            const std::uint8_t* gp = rp + g * 8;
            std::uint64_t word =
                (static_cast<std::uint64_t>(REV[gp[0]])      ) |
                (static_cast<std::uint64_t>(REV[gp[1]]) <<  8) |
                (static_cast<std::uint64_t>(REV[gp[2]]) << 16) |
                (static_cast<std::uint64_t>(REV[gp[3]]) << 24) |
                (static_cast<std::uint64_t>(REV[gp[4]]) << 32) |
                (static_cast<std::uint64_t>(REV[gp[5]]) << 40) |
                (static_cast<std::uint64_t>(REV[gp[6]]) << 48) |
                (static_cast<std::uint64_t>(REV[gp[7]]) << 56);
            rpop += popcnt64_portable(word);
            const std::size_t idx =
                ((r / NR) * blocks + (g / 8)) * NR * 8 + (r % NR) * 8 + (g % 8);
            layer.packed_b[idx] = word;
            if (decode_tables) {
                // Reuse the reversed MSB-first export bits. Adjacent lanes are rows.
                const auto base = (r / LUT_ROWS * (k / 32) + 2 * g) * LUT_ROWS + r % LUT_ROWS;
                layer.decode_words[base] = static_cast<std::uint32_t>(word);
                layer.decode_words[base + LUT_ROWS] = static_cast<std::uint32_t>(word >> 32);
            }
        }
        layer.row_popcnt[r] = rpop;
    }
}

} // namespace

std::string sha256_bytes(const std::uint8_t* data, std::size_t len) {
    Sha256Ctx ctx;
    ctx.init();
    ctx.update(data, len);
    return ctx.final_hex();
}

void BinaryTransformerEngine::activate(Choice choice) {
    kernels_ = select_backend(choice.backend);
    cfg_.num_threads = choice.threads;
}

void BinaryTransformerEngine::set_runtime(ExecBackend backend, int num_threads, int bitplanes) {
    if (bitplanes < 1 || bitplanes > MAX_BITPLANES)
        throw std::runtime_error("bitplanes must be between 1 and 24");
    // Fixed dispatch is also used by the weight-free kernel self-test.
    // Loaded engines keep the CPU limits used to size their workspace.
    if (blocks_.empty()) cpu_ = detect_cpu();
    if (num_threads < 0 || num_threads > cpu_.workers)
        throw std::runtime_error("Requested threads exceed the available CPU limit");
    // A positive ISA probe on just one core cannot authorize the whole team.
    if (!cpu_.avx512) {
        if (backend == ExecBackend::AVX512)
            throw std::runtime_error("Requested CPU backend unavailable: avx512_vpopcntdq");
        if (backend == ExecBackend::Auto && backend_available(ExecBackend::AVX512))
            backend = ExecBackend::Scalar;
    }
    const auto primary = select_backend(backend).backend;
    cfg_.backend = backend;
    cfg_.bitplanes = bitplanes;
    // Repack only on the first switch to the fused backend, outside inference.
    if ((backend == ExecBackend::AVX2 || (backend == ExecBackend::Auto &&
            backend_available(ExecBackend::AVX2) && (!num_threads || primary == ExecBackend::AVX2))) && bitplanes == 16) {
        prepare_xnor16();
    }
    if (num_threads) {
        plan_ = {};
        plan_.prefill = plan_.decode = {num_threads, primary};
    } else {
        if (blocks_.empty()) throw std::logic_error("Load weights before tuning");
        std::ostringstream key;
        key << packed_sha256_ << '/' << cfg_.ctx << '/' << cfg_.dim << '/' << cfg_.layers
            << '/' << cfg_.heads << '/' << bitplanes << '/' << budget_.cap() << '/' << cfg_.subset_sum;
        const auto tuner = cfg_.v1_tuning ? v1::tune : laptop::tune;
        plan_ = tuner(cpu_, backend, key.str(),
                      [this](Choice c, bool prefill) { probe(c, prefill); });
    }
    activate(plan_.decode);
}

void BinaryTransformerEngine::prepare_xnor16() {
    for (auto& block : blocks_) {
        for (auto* layer : {&block.qkv, &block.proj, &block.fc1, &block.fc2}) {
            if (layer->xnor16_weights.empty())
                layer->xnor16_weights = pack_xnor16_weights(layer->packed_b,
                    layer->out_features, layer->in_features);
        }
    }
}

void BinaryTransformerEngine::set_choices(Choice prefill, Choice decode) {
    for (const auto c : {prefill, decode}) {
        if (c.threads < 1 || c.threads > cpu_.workers || c.backend == ExecBackend::Auto ||
            (c.backend == ExecBackend::AVX512 && !cpu_.avx512) || !backend_available(c.backend))
            throw std::invalid_argument("Unsupported CPU plan");
    }
    if (cfg_.bitplanes == 16 &&
        (prefill.backend == ExecBackend::AVX2 || decode.backend == ExecBackend::AVX2))
        prepare_xnor16();
    budget_.check();
    plan_.prefill = prefill;
    plan_.decode = decode;
    activate(decode);
}

void BinaryTransformerEngine::probe(Choice choice, bool prefill) {
    activate(choice);
    budget_.check();
    if (!prefill) {
        // A representative cached step (midpoint of the 256-token benchmark).
        // Suppress writes so retuning cannot invalidate a live prefix.
        decode(84, std::min<std::size_t>(128, cfg_.ctx - 1), ws_logits_.data(), false);
        return;
    }
    // One full chunk of all four projection shapes, including reconstruction.
    const auto m = std::min(MAX_CHUNK_M, cfg_.ctx);
    const auto& block = blocks_.front();
    qlinear_forward(block.qkv, tok_weight_.data(), m, ws_qkv_.data());
    qlinear_forward(block.proj, tok_weight_.data(), m, ws_proj_.data());
    qlinear_forward(block.fc1, tok_weight_.data(), m, ws_mlp_.data());
    qlinear_forward(block.fc2, ws_mlp_.data(), m, ws_proj_.data());
}

void BinaryTransformerEngine::reserve_memory(std::uint64_t json_bytes) {
    const auto d = cfg_.dim, l = cfg_.layers, t = cfg_.ctx;
    if (!d || d % 64 || !l || !t || !cfg_.heads || d % cfg_.heads ||
        (d / cfg_.heads) % 2 || cfg_.vocab != 256)
        throw std::runtime_error("Invalid binary transformer dimensions");

    // Conservative sum (even mutually exclusive staging buffers). All sizes
    // depend on validated model dimensions, never on JSON-provided shapes.
    auto add = [&](std::initializer_list<std::uint64_t> factors) { budget_.reserve(factors); };
    add({l, 12, d, d / 8});  // raw packed checkpoint, also bounds d*d
    if (backend_available(ExecBackend::AVX2)) add({l, 12, d, d / 8}); // lazy XNOR16 copy
    if (cfg_.subset_sum && cpu_.avx512 && d % LUT_ROWS == 0) {
        add({l, 12, d, d / 8}); // W16 indices for four projections per block
    }
    add({json_bytes});
    add({l, sizeof(TransformerBlock) + 4 * sizeof(BinaryLinearLayer)});
    for (auto [rows, cols] : projection_shapes(d)) {
        add({l, (rows + NR - 1) / NR, (cols + KB - 1) / KB, NR, 8, sizeof(std::uint64_t)});
        add({l, rows, 2 * sizeof(float) + sizeof(std::uint32_t)});
    }
    add({cfg_.vocab, d, sizeof(float)});
    add({l, 4, d, sizeof(float)}); // block norms
    add({2, d, sizeof(float)});    // final norm
    add({t, d / cfg_.heads, sizeof(float)}); // both RoPE tables
    workspace_.reset();
    layout_workspace();
    add({workspace_.bytes()});
    const auto workers = static_cast<std::uint64_t>(cpu_.workers);
    // Page rounding, parser and thread runtime overhead, and bounded CLI I/O.
    add({4 * 1024 * 1024});
    add({l, 24, 4096});
    add({workers, 128 * 1024});
    if (budget_.reserved() > NativeWorkspace::payload_limit)
        throw std::runtime_error("RAM cap exceeded by concurrent native payload");
}

void BinaryTransformerEngine::load(const std::string& packed_weights_path,
                                   const std::string& scales_json_path,
                                   const std::string& shared_fp32_path,
                                   const EngineConfig& cfg) {
    configure(cfg);
    std::ifstream jf(std::filesystem::u8path(scales_json_path), std::ios::binary | std::ios::ate);
    if (!jf || jf.tellg() < 0) throw std::runtime_error("Failed to open scales JSON: " + scales_json_path);
    const auto json_bytes = static_cast<std::uint64_t>(jf.tellg());
    reserve_memory(json_bytes);

    // Read exactly the reserved extent, even if a file changes during import.
    jf.seekg(0);
    std::string js(json_bytes, '\0');
    if (!jf.read(js.data(), json_bytes)) throw std::runtime_error("Truncated scales JSON");
    std::ifstream bf(std::filesystem::u8path(packed_weights_path), std::ios::binary | std::ios::ate);
    if (!bf) throw std::runtime_error("Failed to open packed weights: " + packed_weights_path);
    const auto size = cfg_.layers * 12 * cfg_.dim * (cfg_.dim / 8);
    if (static_cast<std::uint64_t>(bf.tellg()) != size)
        throw std::runtime_error("Unexpected packed weights length");
    bf.seekg(0);
    std::vector<std::uint8_t> raw(size);
    if (!bf.read(reinterpret_cast<char*>(raw.data()), size))
        throw std::runtime_error("Failed reading packed weights");
    std::ifstream sf(std::filesystem::u8path(shared_fp32_path), std::ios::binary);
    if (!sf) throw std::runtime_error("Failed to open shared FP32 params: " + shared_fp32_path);
    import_weights(raw.data(), js, sf);
}

void BinaryTransformerEngine::configure(const EngineConfig& cfg) {
    cfg_ = cfg;
    budget_.start(cfg.ram_cap_bytes);
    cpu_ = detect_cpu();
    select_backend(cfg.backend);
    if (cfg.num_threads < 0 || cfg.num_threads > cpu_.workers)
        throw std::runtime_error("Requested threads exceed the available CPU limit");
    if (cfg.bitplanes < 1 || cfg.bitplanes > MAX_BITPLANES)
        throw std::runtime_error("bitplanes must be between 1 and 24");
}

void BinaryTransformerEngine::load_spans(const std::uint8_t* packed, std::size_t n,
                                        const char* scales, std::size_t m,
                                        const char* shared, std::size_t k, const EngineConfig& cfg) {
    if (!packed || !scales || !shared || !m || m > 8 * 1024 * 1024)
        throw std::invalid_argument("Invalid model spans");
    configure(cfg);
    // Validate shape products before computing or dereferencing any span end.
    reserve_memory(m);
    if (n != cfg.layers * 12 * cfg.dim * (cfg.dim / 8) ||
        k != 28 + (cfg.vocab + 4 * cfg.layers + 2) * cfg.dim * sizeof(float))
        throw std::invalid_argument("Invalid model spans");
    // In addition to the raw checkpoint and JSON already reserved, embedded
    // scales can fault in and the shared FP32 stream needs a bounded copy.
    budget_.reserve({m + 3 * k});
    if (budget_.reserved() > NativeWorkspace::payload_limit)
        throw std::runtime_error("RAM cap exceeded by concurrent native payload");
    std::istringstream sf(std::string(shared, k));
    import_weights(packed, std::string(scales, m), sf);
}

void BinaryTransformerEngine::import_weights(const std::uint8_t* raw, const std::string& js,
                                            std::istream& sf) {
    const bool decode_tables = cfg_.subset_sum && cpu_.avx512 && cfg_.dim % LUT_ROWS == 0;
    std::vector<BinaryLinearLayer> flat_layers(cfg_.layers * 4);
    std::string expected_sha;
    {
        expected_sha = parse_json_string(js, "packed_sha256");
        const auto shapes = projection_shapes(cfg_.dim);
        for (std::size_t i = 0; i < flat_layers.size(); ++i) {
            const std::string prefix = "layer_" + std::to_string(i) + "_";
            const auto [rows, cols] = shapes[i % 4];
            const auto shape = parse_json_float_array(js, prefix + "shape", 2);
            if (shape[0] != rows || shape[1] != cols)
                throw std::runtime_error("Wrong shape for " + prefix);
            flat_layers[i].out_features = rows;
            flat_layers[i].in_features = cols;
            flat_layers[i].alpha = parse_json_float_array(js, prefix + "alpha", rows);
            flat_layers[i].beta = parse_json_float_array(js, prefix + "beta", rows);
        }
    }

    // 2. Load p3_packed_weights.bin, verify SHA-256, and stream-pack into NR=5 Words.
    {
        const auto fsize = cfg_.layers * 12 * cfg_.dim * (cfg_.dim / 8);
        packed_sha256_ = sha256_bytes(raw, fsize);
        if (packed_sha256_ != expected_sha) {
            throw std::runtime_error("Packed weights SHA-256 mismatch: got " + packed_sha256_ +
                                     ", expected " + expected_sha);
        }

        std::size_t byte_offset = 0;
        for (std::size_t i = 0; i < flat_layers.size(); ++i) {
            const std::size_t rows = flat_layers[i].out_features;
            const std::size_t cols = flat_layers[i].in_features;
            const std::size_t nbytes = (rows * cols) / 8;
            if (nbytes > fsize - byte_offset) {
                throw std::runtime_error("Packed weights truncated at layer " + std::to_string(i));
            }
            pack_weight_layer_from_p3_bytes(raw + byte_offset, rows, cols, flat_layers[i],
                                            decode_tables);
            byte_offset += nbytes;
        }
        if (byte_offset != fsize) {
            throw std::runtime_error("Trailing bytes in p3_packed_weights.bin");
        }
    }

    blocks_.resize(cfg_.layers);
    for (std::size_t l = 0; l < cfg_.layers; ++l) {
        blocks_[l].qkv = std::move(flat_layers[l * 4 + 0]);
        blocks_[l].proj = std::move(flat_layers[l * 4 + 1]);
        blocks_[l].fc1 = std::move(flat_layers[l * 4 + 2]);
        blocks_[l].fc2 = std::move(flat_layers[l * 4 + 3]);
    }
    flat_layers.clear();
    flat_layers.shrink_to_fit();

    // 3. Load shared non-binary FP32 parameters (tok embedding/tied head + 25 LayerNorms).
    {
        char magic[8];
        sf.read(magic, 8);
        if (!sf || std::memcmp(magic, "HMP3SH01", 8) != 0) {
            throw std::runtime_error("Invalid shared FP32 header magic");
        }
        std::uint32_t hdr[5];
        sf.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!sf || hdr[0] != cfg_.vocab || hdr[1] != cfg_.dim || hdr[2] != cfg_.layers ||
            hdr[3] != cfg_.heads || hdr[4] != cfg_.ctx) {
            throw std::runtime_error("Shared FP32 header dimensions mismatch EngineConfig");
        }
        auto read_floats = [&](std::vector<float>& dst, std::size_t count) {
            dst.resize(count);
            if (!sf.read(reinterpret_cast<char*>(dst.data()),
                         static_cast<std::streamsize>(count * sizeof(float)))) {
                throw std::runtime_error("Unexpected EOF in shared FP32 params");
            }
            for (float f : dst) {
                if (!std::isfinite(f)) throw std::runtime_error("Nonfinite shared FP32 parameter");
            }
        };
        read_floats(tok_weight_, cfg_.vocab * cfg_.dim);
        for (std::size_t l = 0; l < cfg_.layers; ++l) {
            read_floats(blocks_[l].ln1.weight, cfg_.dim);
            read_floats(blocks_[l].ln1.bias, cfg_.dim);
            read_floats(blocks_[l].ln2.weight, cfg_.dim);
            read_floats(blocks_[l].ln2.bias, cfg_.dim);
        }
        read_floats(lnf_.weight, cfg_.dim);
        read_floats(lnf_.bias, cfg_.dim);
        if (sf.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Trailing shared FP32 parameters");
    }

    // 4. Precompute RoPE cos/sin tables matching train.py rotary_tables(T, head_dim, base=10000.0).
    const std::size_t head_dim = cfg_.dim / cfg_.heads;
    const std::size_t half = head_dim / 2;
    rope_cos_.resize(cfg_.ctx * half);
    rope_sin_.resize(cfg_.ctx * half);
    for (std::size_t k = 0; k < half; ++k) {
        const float inv = 1.0f / std::pow(10000.0f, static_cast<float>(k) / static_cast<float>(half));
        for (std::size_t t = 0; t < cfg_.ctx; ++t) {
            const float ang = static_cast<float>(t) * inv;
            engine_math::sincos(ang, rope_sin_[t * half + k], rope_cos_[t * half + k]);
        }
    }

    // 5. Preallocate KV cache and fixed-size inference scratch buffers.
    workspace_.allocate();
    layout_workspace();
    budget_.check();
    set_runtime(cfg_.backend, cfg_.num_threads, cfg_.bitplanes);
    budget_.check();
}

void BinaryTransformerEngine::layout_workspace() {
    const auto d = cfg_.dim, l = cfg_.layers, t = cfg_.ctx;
    constexpr std::size_t rows = MAX_CHUNK_M * MAX_BITPLANES;
    const bool tables = cfg_.subset_sum && cpu_.avx512 && d % LUT_ROWS == 0;
    workspace_.place(k_cache_, {l, t, d});
    workspace_.place(v_cache_, {l, t, d});
    workspace_.place(ws_h_, {t, d});
    workspace_.place(ws_ln_, {t, d});
    workspace_.place(ws_qkv_, {t, 3, d});
    workspace_.place(ws_attn_, {t, d});
    workspace_.place(ws_proj_, {t, d});
    workspace_.place(ws_mlp_, {t, 4, d});
    workspace_.place(ws_logits_, {t, cfg_.vocab});
    workspace_.place(ws_scores_, {t, static_cast<std::size_t>(cpu_.workers)});
    workspace_.place(ws_packed_a_, {rows, (4 * d + KB - 1) / KB, 8});
    workspace_.place(ws_gemm_c_, {rows, 4, d});
    workspace_.place(ws_meta_, {MAX_CHUNK_M});
    workspace_.place(ws_tables_, {tables ? 4 * d : 0, 4});
}

void BinaryTransformerEngine::swap_full(const std::uint8_t* packed, std::size_t bytes,
                                        const float* levels, std::size_t count) {
    if (!packed || !levels || blocks_.empty())
        throw std::invalid_argument("Missing full-model overlay or unloaded engine");
    // The engine reservation bounds a second set of blocks and repacking
    // scratch. Stage all layouts before changing either live weights or KV.
    budget_.check(budget_.reserved());
    auto next = blocks_;
    for (auto& b : next) {
        for (auto* layer : {&b.qkv, &b.proj, &b.fc1, &b.fc2}) {
            const auto n = layer->out_features, k = layer->in_features;
            const auto size = n * k / 8;
            if (bytes < size || count < 2*n)
                throw std::invalid_argument("Truncated full-model overlay");
            for (std::size_t i = 0; i < n; ++i) {
                const float a = levels[i], bias = levels[n+i];
                if (a <= 0 || bias < -2*a || bias > a || !std::isfinite(a + bias))
                    throw std::invalid_argument("Invalid full-model scales");
            }
            std::copy_n(levels, n, layer->alpha.begin());
            std::copy_n(levels+n, n, layer->beta.begin());
            pack_weight_layer_from_p3_bytes(packed, n, k, *layer, !layer->decode_words.empty());
            if (!layer->xnor16_weights.empty())
                layer->xnor16_weights = pack_xnor16_weights(layer->packed_b, n, k);
            packed += size;
            bytes -= size;
            levels += 2*n;
            count -= 2*n;
        }
    }
    if (bytes || count) throw std::invalid_argument("Trailing full-model overlay data");
    budget_.check();
    blocks_.swap(next);
    reset_kv_cache();
}

void BinaryTransformerEngine::reset_kv_cache() {
    std::fill(k_cache_.begin(), k_cache_.end(), 0.0f);
    std::fill(v_cache_.begin(), v_cache_.end(), 0.0f);
}

void BinaryTransformerEngine::layernorm_forward(const LayerNormParams& ln,
                                                const float* x, std::size_t m,
                                                float* y) const {
    const std::size_t d = cfg_.dim;
    auto norm_row = [&](std::size_t row) {
        const float* xr = x + row * d;
        float* yr = y + row * d;
        double sum = 0.0;
        for (std::size_t j = 0; j < d; ++j) sum += xr[j];
        const float mean = static_cast<float>(sum / static_cast<double>(d));
        double vsum = 0.0;
        for (std::size_t j = 0; j < d; ++j) {
            const float diff = xr[j] - mean;
            vsum += static_cast<double>(diff) * static_cast<double>(diff);
        }
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(vsum / static_cast<double>(d)) + 1e-5f);
        for (std::size_t j = 0; j < d; ++j) {
            yr[j] = (xr[j] - mean) * inv_std * ln.weight[j] + ln.bias[j];
        }
    };
    if (cfg_.num_threads > 1 && m >= 8) {
        #pragma omp parallel for schedule(static) num_threads(cfg_.num_threads)
        for (std::size_t r = 0; r < m; ++r) norm_row(r);
    } else {
        for (std::size_t r = 0; r < m; ++r) norm_row(r);
    }
}

bool BinaryTransformerEngine::using_subset_sum() const {
    // Use one policy for every projection, including the widest MLP input.
    return using_avx512() && !ws_tables_.empty() &&
           4 * cfg_.dim <= UINT32_MAX / ((1u << cfg_.bitplanes) - 1u);
}

void BinaryTransformerEngine::qlinear_decode(const BinaryLinearLayer& layer,
                                              const float* x, float* y) {
    if (!using_subset_sum()) {
        qlinear_forward(layer, x, 1, y);
        return;
    }
    // Reuse the GEMM output scratch for a single exact integer dot per row.
    const auto meta = subset_sum_avx512(x, layer.decode_words.data(), layer.in_features,
                                        layer.out_features, cfg_.bitplanes, ws_tables_.data(),
                                        ws_gemm_c_.data(), cfg_.num_threads);
    for (std::size_t r = 0; r < layer.out_features; ++r) {
        const double bx = double(meta.xmin) * layer.row_popcnt[r] +
                          double(meta.delta) * ws_gemm_c_[r];
        y[r] = static_cast<float>(double(layer.alpha[r]) * bx +
                                  double(layer.beta[r]) * meta.s_tilde);
    }
}

void BinaryTransformerEngine::qlinear_forward(const BinaryLinearLayer& layer,
                                              const float* x, std::size_t m,
                                              float* y) {
    const std::size_t n = layer.out_features;
    const std::size_t k = layer.in_features;
    const int P = cfg_.bitplanes;

    const bool fused = P == 16 && kernels_.xnor16 && !layer.xnor16_weights.empty();

    for (std::size_t m0 = 0; m0 < m; m0 += MAX_CHUNK_M) {
        const std::size_t mc = std::min<std::size_t>(MAX_CHUNK_M, m - m0);
        const float* xc = x + m0 * k;
        float* yc = y + m0 * n;
        const std::size_t rows_bp = mc * static_cast<std::size_t>(P);

        kernels_.pack(xc, mc, k, P, ws_packed_a_.data(), ws_meta_.data(), cfg_.num_threads);
        if (fused) {
            kernels_.xnor16(ws_packed_a_.data(), layer.xnor16_weights.data(), layer.row_popcnt.data(),
                            ws_gemm_c_.data(), mc, n, k, cfg_.num_threads);
        } else {
            kernels_.gemm(ws_packed_a_.data(), layer.packed_b.data(), ws_gemm_c_.data(),
                          rows_bp, n, k, cfg_.num_threads);
        }

        auto reconstruct_range = [&](std::size_t tok, std::size_t r_begin, std::size_t r_end) {
            const double xmin = ws_meta_[tok].xmin;
            const double delta = ws_meta_[tok].delta;
            const double s_tilde = ws_meta_[tok].s_tilde;
            const auto planes = fused ? 1 : P;
            const std::uint32_t* c_base = ws_gemm_c_.data() + tok * planes * n;
            float* yt = yc + tok * n;

            std::uint64_t q_acc[256];
            for (std::size_t r0 = r_begin; r0 < r_end; r0 += 256) {
                const std::size_t len = std::min<std::size_t>(256, r_end - r0);
                std::memset(q_acc, 0, len * sizeof(std::uint64_t));
                for (int b = 0; b < planes; ++b) {
                    const std::uint32_t* row = c_base + static_cast<std::size_t>(b) * n + r0;
                    for (std::size_t u = 0; u < len; ++u) {
                        q_acc[u] += static_cast<std::uint64_t>(row[u]) << b;
                    }
                }
                for (std::size_t u = 0; u < len; ++u) {
                    const std::size_t r = r0 + u;
                    const double bx = xmin * static_cast<double>(layer.row_popcnt[r]) +
                                      delta * static_cast<double>(q_acc[u]);
                    yt[r] = static_cast<float>(static_cast<double>(layer.alpha[r]) * bx +
                                               static_cast<double>(layer.beta[r]) * s_tilde);
                }
            }
        };

        if (cfg_.num_threads > 1 && mc >= 4) {
            #pragma omp parallel for schedule(static) num_threads(cfg_.num_threads)
            for (std::size_t tok = 0; tok < mc; ++tok) reconstruct_range(tok, 0, n);
        } else if (cfg_.num_threads > 1 && mc == 1 && n >= 512) {
            const int nt = cfg_.num_threads;
            #pragma omp parallel for schedule(static) num_threads(nt)
            for (int tid = 0; tid < nt; ++tid) {
                const std::size_t r_begin = (n * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(nt);
                const std::size_t r_end = (n * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(nt);
                reconstruct_range(0, r_begin, r_end);
            }
        } else {
            for (std::size_t tok = 0; tok < mc; ++tok) reconstruct_range(tok, 0, n);
        }
    }
}

void BinaryTransformerEngine::forward_step(std::uint8_t token, std::size_t pos, float* logits_out) {
    if (pos >= cfg_.ctx) {
        throw std::runtime_error("Position exceeds context window");
    }
    budget_.check();
    activate(plan_.decode);
    decode(token, pos, logits_out, true);
}

void BinaryTransformerEngine::decode(std::uint8_t token, std::size_t pos,
                                     float* logits_out, bool write_kv) {
    const std::size_t d = cfg_.dim;
    const std::size_t heads = cfg_.heads;
    const std::size_t hd = d / heads;
    const std::size_t half = hd / 2;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    // Token embedding lookup
    std::memcpy(ws_h_.data(), tok_weight_.data() + static_cast<std::size_t>(token) * d, d * sizeof(float));

    const float* cos_p = rope_cos_.data() + pos * half;
    const float* sin_p = rope_sin_.data() + pos * half;

    float* scores = ws_scores_.data();

    // One head advances by dim floats per position in B's cache. Bring
    // upcoming lines into L1 without repacking or reading past this prefix.
    // The value accumulation consumes rows faster than the FP64 key reduction,
    // so give it more lead time. These distances were measured on P3b.
    const bool prefetch = using_subset_sum() && hd == 64;
    auto prefetch_head = [&](const float* row, std::size_t s, std::size_t ahead) {
        if (prefetch && pos - s >= ahead) {
            for (std::size_t j = 0; j < 64; j += 64 / sizeof(float)) {
#if defined(_MSC_VER) && defined(_M_X64)
                _mm_prefetch(reinterpret_cast<const char*>(row + ahead * d + j), _MM_HINT_T0);
#else
                __builtin_prefetch(row + ahead * d + j);
#endif
            }
        }
    };

    for (std::size_t l = 0; l < cfg_.layers; ++l) {
        const auto& blk = blocks_[l];
        layernorm_forward(blk.ln1, ws_h_.data(), 1, ws_ln_.data());
        qlinear_decode(blk.qkv, ws_ln_.data(), ws_qkv_.data());

        float* q = ws_qkv_.data();
        float* k = ws_qkv_.data() + d;
        const float* v = ws_qkv_.data() + 2 * d;

        // Apply RoPE to Q and K across all heads
        for (std::size_t h = 0; h < heads; ++h) {
            float* qh = q + h * hd;
            float* kh = k + h * hd;
            for (std::size_t j = 0; j < half; ++j) {
                const float q1 = qh[j], q2 = qh[j + half];
                qh[j]        = q1 * cos_p[j] - q2 * sin_p[j];
                qh[j + half] = q1 * sin_p[j] + q2 * cos_p[j];

                const float k1 = kh[j], k2 = kh[j + half];
                kh[j]        = k1 * cos_p[j] - k2 * sin_p[j];
                kh[j + half] = k1 * sin_p[j] + k2 * cos_p[j];
            }
        }

        // Write K and V into KV cache at (l, pos)
        float* kc_layer = k_cache_.data() + l * cfg_.ctx * d;
        float* vc_layer = v_cache_.data() + l * cfg_.ctx * d;
        if (write_kv) {
            std::memcpy(kc_layer + pos * d, k, d * sizeof(float));
            std::memcpy(vc_layer + pos * d, v, d * sizeof(float));
        }

        // Causal attention over [0..pos]
        for (std::size_t h = 0; h < heads; ++h) {
            const float* qh = q + h * hd;
            float max_score = -1e30f;
            for (std::size_t s = 0; s <= pos; ++s) {
                const float* kh = kc_layer + s * d + h * hd;
                prefetch_head(kh, s, 8);
                double dot = 0.0;
                for (std::size_t j = 0; j < hd; ++j) {
                    dot += static_cast<double>(qh[j]) * static_cast<double>(kh[j]);
                }
                const float sc = static_cast<float>(dot) * attn_scale;
                scores[s] = sc;
                if (sc > max_score) max_score = sc;
            }
            double sum_exp = 0.0;
            for (std::size_t s = 0; s <= pos; ++s) {
                scores[s] = engine_math::exp(scores[s] - max_score);
                sum_exp += scores[s];
            }
            const float inv_sum = static_cast<float>(1.0 / sum_exp);
            float* out_h = ws_attn_.data() + h * hd;
            std::fill(out_h, out_h + hd, 0.0f);
            for (std::size_t s = 0; s <= pos; ++s) {
                const float p = scores[s] * inv_sum;
                const float* vh = vc_layer + s * d + h * hd;
                prefetch_head(vh, s, 32);
                for (std::size_t j = 0; j < hd; ++j) {
                    out_h[j] += p * vh[j];
                }
            }
        }

        qlinear_decode(blk.proj, ws_attn_.data(), ws_proj_.data());
        for (std::size_t j = 0; j < d; ++j) ws_h_[j] += ws_proj_[j];

        layernorm_forward(blk.ln2, ws_h_.data(), 1, ws_ln_.data());
        qlinear_decode(blk.fc1, ws_ln_.data(), ws_mlp_.data());

        // Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        constexpr float INV_SQRT2 = 0.70710678118654752440f;
        const std::size_t mlp_d = 4 * d;
        if (cfg_.num_threads > 1) {
            #pragma omp parallel for schedule(static) num_threads(cfg_.num_threads)
            for (std::size_t j = 0; j < mlp_d; ++j) {
                const float xv = ws_mlp_[j];
                ws_mlp_[j] = 0.5f * xv * (1.0f + engine_math::erff(xv * INV_SQRT2));
            }
        } else {
            for (std::size_t j = 0; j < mlp_d; ++j) {
                const float xv = ws_mlp_[j];
                ws_mlp_[j] = 0.5f * xv * (1.0f + engine_math::erff(xv * INV_SQRT2));
            }
        }

        qlinear_decode(blk.fc2, ws_mlp_.data(), ws_proj_.data());
        for (std::size_t j = 0; j < d; ++j) ws_h_[j] += ws_proj_[j];
    }

    layernorm_forward(lnf_, ws_h_.data(), 1, ws_ln_.data());

    // Tied FP32 byte output head: logits = lnf(h) @ tok.weight^T
    if (cfg_.num_threads > 1) {
        #pragma omp parallel for schedule(static) num_threads(cfg_.num_threads)
        for (std::size_t v = 0; v < cfg_.vocab; ++v) {
            const float* tw = tok_weight_.data() + v * d;
            double dot = 0.0;
            for (std::size_t j = 0; j < d; ++j) {
                dot += static_cast<double>(ws_ln_[j]) * static_cast<double>(tw[j]);
            }
            logits_out[v] = static_cast<float>(dot);
        }
    } else {
        for (std::size_t v = 0; v < cfg_.vocab; ++v) {
            const float* tw = tok_weight_.data() + v * d;
            double dot = 0.0;
            for (std::size_t j = 0; j < d; ++j) {
                dot += static_cast<double>(ws_ln_[j]) * static_cast<double>(tw[j]);
            }
            logits_out[v] = static_cast<float>(dot);
        }
    }
}

void BinaryTransformerEngine::forward_sequence(const std::uint8_t* tokens,
                                               std::size_t seq_len,
                                               float* all_logits_out, const float* last_block_input_delta) {
    if (!tokens || !all_logits_out || seq_len == 0 || seq_len > cfg_.ctx) {
        throw std::runtime_error("Invalid sequence length in forward_sequence");
    }
    budget_.check();
    activate(plan_.prefill);
    const std::size_t d = cfg_.dim;
    const std::size_t heads = cfg_.heads;
    const std::size_t hd = d / heads;
    const std::size_t half = hd / 2;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    for (std::size_t t = 0; t < seq_len; ++t) {
        std::memcpy(ws_h_.data() + t * d,
                    tok_weight_.data() + static_cast<std::size_t>(tokens[t]) * d,
                    d * sizeof(float));
    }

    for (std::size_t l = 0; l < cfg_.layers; ++l) {
        const auto& blk = blocks_[l];
        if (last_block_input_delta && l + 1 == cfg_.layers) {
            for (std::size_t i = 0; i < seq_len * d; ++i) ws_h_[i] += last_block_input_delta[i];
        }
        layernorm_forward(blk.ln1, ws_h_.data(), seq_len, ws_ln_.data());
        qlinear_forward(blk.qkv, ws_ln_.data(), seq_len, ws_qkv_.data());

        float* kc_layer = k_cache_.data() + l * cfg_.ctx * d;
        float* vc_layer = v_cache_.data() + l * cfg_.ctx * d;

        for (std::size_t t = 0; t < seq_len; ++t) {
            float* qt = ws_qkv_.data() + t * 3 * d;
            float* kt = qt + d;
            const float* vt = qt + 2 * d;
            const float* cos_p = rope_cos_.data() + t * half;
            const float* sin_p = rope_sin_.data() + t * half;

            for (std::size_t h = 0; h < heads; ++h) {
                float* qh = qt + h * hd;
                float* kh = kt + h * hd;
                for (std::size_t j = 0; j < half; ++j) {
                    const float q1 = qh[j], q2 = qh[j + half];
                    qh[j]        = q1 * cos_p[j] - q2 * sin_p[j];
                    qh[j + half] = q1 * sin_p[j] + q2 * cos_p[j];

                    const float k1 = kh[j], k2 = kh[j + half];
                    kh[j]        = k1 * cos_p[j] - k2 * sin_p[j];
                    kh[j + half] = k1 * sin_p[j] + k2 * cos_p[j];
                }
            }
            std::memcpy(kc_layer + t * d, kt, d * sizeof(float));
            std::memcpy(vc_layer + t * d, vt, d * sizeof(float));
        }

        // Parallelize causal multi-head attention across (t, h) pairs
        const std::size_t th_total = seq_len * heads;
        auto compute_head = [&](std::size_t th) {
            const std::size_t t = th / heads;
            const std::size_t h = th % heads;
            const float* qh = ws_qkv_.data() + t * 3 * d + h * hd;
            const auto worker = cfg_.num_threads > 1 && th_total >= 16 ? omp_get_thread_num() : 0;
            float* scores = ws_scores_.data() + worker * cfg_.ctx;
            float max_score = -1e30f;
            for (std::size_t s = 0; s <= t; ++s) {
                const float* kh = kc_layer + s * d + h * hd;
                double dot = 0.0;
                for (std::size_t j = 0; j < hd; ++j) {
                    dot += static_cast<double>(qh[j]) * static_cast<double>(kh[j]);
                }
                const float sc = static_cast<float>(dot) * attn_scale;
                scores[s] = sc;
                if (sc > max_score) max_score = sc;
            }
            double sum_exp = 0.0;
            for (std::size_t s = 0; s <= t; ++s) {
                scores[s] = engine_math::exp(scores[s] - max_score);
                sum_exp += scores[s];
            }
            const float inv_sum = static_cast<float>(1.0 / sum_exp);
            float* out_h = ws_attn_.data() + t * d + h * hd;
            std::fill(out_h, out_h + hd, 0.0f);
            for (std::size_t s = 0; s <= t; ++s) {
                const float p = scores[s] * inv_sum;
                const float* vh = vc_layer + s * d + h * hd;
                for (std::size_t j = 0; j < hd; ++j) {
                    out_h[j] += p * vh[j];
                }
            }
        };

        if (cfg_.num_threads > 1 && th_total >= 16) {
            #pragma omp parallel for schedule(dynamic, 4) num_threads(cfg_.num_threads)
            for (std::size_t th = 0; th < th_total; ++th) compute_head(th);
        } else {
            for (std::size_t th = 0; th < th_total; ++th) compute_head(th);
        }

        qlinear_forward(blk.proj, ws_attn_.data(), seq_len, ws_proj_.data());
        for (std::size_t j = 0; j < seq_len * d; ++j) ws_h_[j] += ws_proj_[j];

        layernorm_forward(blk.ln2, ws_h_.data(), seq_len, ws_ln_.data());
        qlinear_forward(blk.fc1, ws_ln_.data(), seq_len, ws_mlp_.data());

        constexpr float INV_SQRT2 = 0.70710678118654752440f;
        const std::size_t total_mlp = seq_len * 4 * d;
        if (cfg_.num_threads > 1 && seq_len >= 8) {
            #pragma omp parallel for schedule(static) num_threads(cfg_.num_threads)
            for (std::size_t j = 0; j < total_mlp; ++j) {
                const float xv = ws_mlp_[j];
                ws_mlp_[j] = 0.5f * xv * (1.0f + engine_math::erff(xv * INV_SQRT2));
            }
        } else {
            for (std::size_t j = 0; j < total_mlp; ++j) {
                const float xv = ws_mlp_[j];
                ws_mlp_[j] = 0.5f * xv * (1.0f + engine_math::erff(xv * INV_SQRT2));
            }
        }

        qlinear_forward(blk.fc2, ws_mlp_.data(), seq_len, ws_proj_.data());
        for (std::size_t j = 0; j < seq_len * d; ++j) ws_h_[j] += ws_proj_[j];
    }

    layernorm_forward(lnf_, ws_h_.data(), seq_len, ws_ln_.data());

    auto compute_head_row = [&](std::size_t t) {
        const float* hr = ws_ln_.data() + t * d;
        float* lr = all_logits_out + t * cfg_.vocab;
        for (std::size_t v = 0; v < cfg_.vocab; ++v) {
            const float* tw = tok_weight_.data() + v * d;
            double dot = 0.0;
            for (std::size_t j = 0; j < d; ++j) {
                dot += static_cast<double>(hr[j]) * static_cast<double>(tw[j]);
            }
            lr[v] = static_cast<float>(dot);
        }
    };

    if (cfg_.num_threads > 1 && seq_len >= 8) {
        #pragma omp parallel for schedule(static) num_threads(cfg_.num_threads)
        for (std::size_t t = 0; t < seq_len; ++t) compute_head_row(t);
    } else {
        for (std::size_t t = 0; t < seq_len; ++t) compute_head_row(t);
    }
}

double BinaryTransformerEngine::evaluate_bpb(const std::uint8_t* blocks_512,
                                             std::size_t n_blocks,
                                             double* total_nll_out, std::string* logits_sha) {
    return evaluate_blocks(blocks_512, nullptr, n_blocks, total_nll_out, logits_sha);
}

double BinaryTransformerEngine::evaluate_bpb(std::istream& input, std::size_t n_blocks,
                                            double* total_nll_out, std::string* logits_sha) {
    return evaluate_blocks(nullptr, &input, n_blocks, total_nll_out, logits_sha);
}

double BinaryTransformerEngine::evaluate_blocks(const std::uint8_t* blocks_512, std::istream* input,
                                                std::size_t n_blocks, double* total_nll_out,
                                                std::string* logits_sha) {
    const std::size_t T = cfg_.ctx; // 512
    if (!n_blocks || (!input && !blocks_512) || n_blocks > SIZE_MAX / T)
        throw std::runtime_error("Invalid evaluation range");
    std::array<std::uint8_t, 512> buffer;
    if (input && T != buffer.size()) throw std::runtime_error("Streaming requires 512-byte blocks");
    const std::size_t V = cfg_.vocab; // 256
    auto& logits = ws_logits_;
    Sha256Ctx digest;
    if (logits_sha) digest.init();
    double total_nll = 0.0;

    for (std::size_t b = 0; b < n_blocks; ++b) {
        if (input && !input->read(reinterpret_cast<char*>(buffer.data()), T))
            throw std::runtime_error("Truncated evaluation block");
        const std::uint8_t* blk = input ? buffer.data() : blocks_512 + b * T;
        forward_sequence(blk, T, logits.data());
        if (logits_sha) digest.update(reinterpret_cast<const std::uint8_t*>(logits.data()),
                                      (T - 1) * V * sizeof(float));
        for (std::size_t t = 0; t + 1 < T; ++t) {
            const float* row = logits.data() + t * V;
            float max_l = row[0];
            for (std::size_t v = 1; v < V; ++v) {
                if (row[v] > max_l) max_l = row[v];
            }
            double sum_exp = 0.0;
            for (std::size_t v = 0; v < V; ++v) {
                sum_exp += std::exp(static_cast<double>(row[v] - max_l));
            }
            const double lse = static_cast<double>(max_l) + std::log(sum_exp);
            const std::uint8_t target = blk[t + 1];
            total_nll += (lse - static_cast<double>(row[target]));
        }
    }

    if (logits_sha) *logits_sha = digest.final_hex();
    if (total_nll_out) *total_nll_out = total_nll;
    const double scored = static_cast<double>(n_blocks) * static_cast<double>(T - 1);
    return total_nll / (scored * std::log(2.0));
}
