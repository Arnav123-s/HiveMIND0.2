#include "engine.h"
#include "kernel.h"
#ifdef HM_EMBED_P3B
void load_embedded(BinaryTransformerEngine&, const EngineConfig&);
#endif
#include <algorithm>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include "native_platform.h"
#include <filesystem>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

static std::uint64_t unsigned_arg(const std::string& value) {
    std::uint64_t n;
    auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, n);
    if (parsed.ec != std::errc() || parsed.ptr != end)
        throw std::runtime_error("Expected unsigned decimal integer");
    return n;
}

static const char* backend_name(Choice c) {
    return backend_name(c.backend);
}

struct CpuInfo {
    std::string model_name = "unknown";
    std::string flags = "";
    std::string avx512_flags = "";
    int logical_cpus = 1;
    bool has_avx512_vpopcntdq = false;
};

#ifdef __linux__
static std::string trim(const std::string& s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    const auto e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}
#endif

static std::string json_escape(const std::string& s) {
    std::ostringstream oss;
    for (char c : s) {
        if (c == '"') oss << "\\\"";
        else if (c == '\\') oss << "\\\\";
        else if (c == '\n') oss << "\\n";
        else if (c == '\r') oss << "\\r";
        else if (c == '\t') oss << "\\t";
        else oss << c;
    }
    return oss.str();
}

static CpuInfo read_cpu_info() {
    CpuInfo info;
    info.logical_cpus = std::max(1u, std::thread::hardware_concurrency());
    info.has_avx512_vpopcntdq = cpu_has_avx512_vpopcntdq();

#ifdef __linux__
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    bool got_model = false, got_flags = false;
    while (std::getline(f, line)) {
        auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = trim(line.substr(0, colon));
        std::string val = trim(line.substr(colon + 1));
        if (!got_model && key == "model name") {
            info.model_name = val;
            got_model = true;
        } else if (!got_flags && key == "flags") {
            info.flags = val;
            got_flags = true;
            std::istringstream iss(val);
            std::string fl;
            std::ostringstream avx;
            bool first = true;
            while (iss >> fl) {
                if (fl.rfind("avx512", 0) == 0) {
                    if (!first) avx << ' ';
                    avx << fl;
                    first = false;
                }
            }
            info.avx512_flags = avx.str();
        }
        if (got_model && got_flags) break;
    }
#else
#ifdef _WIN32
    if (const auto* name = std::getenv("PROCESSOR_IDENTIFIER")) info.model_name = name;
#endif
    if (info.has_avx512_vpopcntdq) info.avx512_flags = "avx512f avx512_vpopcntdq";
    info.flags = info.avx512_flags;
    if (backend_available(ExecBackend::AVX2)) info.flags += info.flags.empty() ? "avx2" : " avx2";
    if (backend_available(ExecBackend::NEON)) info.flags = "neon";
#endif
    return info;
}

static double peak_rss_mb() {
#ifdef _WIN32
    return working_set_bytes(true) / (1024.0 * 1024.0);
#else
#ifdef __linux__
    // Prefer Linux VmHWM (true peak physical RSS in KiB); fall back to getrusage ru_maxrss.
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            long kib = 0;
            iss >> kib;
            if (kib > 0) return static_cast<double>(kib) / 1024.0;
        }
    }
#endif
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
#ifdef __APPLE__
        return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
#endif
    }
    return 0.0;
#endif
}

static Words reference_pack(const std::vector<std::uint8_t>& src, std::size_t rows,
                            std::size_t k, std::size_t tile) {
    const std::size_t blocks = (k + KB - 1) / KB;
    Words out(((rows + tile - 1) / tile) * blocks * tile * 8, 0);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t p = 0; p < k; ++p) {
            out[((r / tile) * blocks + p / KB) * tile * 8 + (r % tile) * 8 + (p % KB) / 64]
                |= std::uint64_t(src[r * k + p]) << (p % 64);
        }
    }
    return out;
}

static std::vector<std::uint32_t> reference_gemm(const std::vector<std::uint8_t>& a,
                                                 const std::vector<std::uint8_t>& b,
                                                 std::size_t m, std::size_t n, std::size_t k) {
    std::vector<std::uint32_t> c(m * n, 0);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            std::uint32_t sum = 0;
            for (std::size_t p = 0; p < k; ++p) sum += a[i * k + p] * b[j * k + p];
            c[i * n + j] = sum;
        }
    }
    return c;
}

// Compare each packer against independently quantized dense bit planes.
static bool test_activation_packing(const std::vector<KernelSet>& kernels) {
    constexpr std::size_t m = 5;
    std::mt19937 rng(8192);
    std::uniform_real_distribution<float> dist(-3.0f, 5.0f);
    for (std::size_t k : {1, 63, 64, 65, 513, 768, 3072}) {
        std::vector<float> x(m * k);
        for (float& v : x) v = dist(rng);
        std::fill_n(x.begin(), k, -1.25f);
        for (std::size_t j = 0; j < k; ++j) x[k+j] = (j % 3) * 0.5f;

        for (int p = 1; p <= 24; ++p) {
            const std::uint32_t limit = (1u << p) - 1;
            std::vector<std::uint8_t> dense(m * p * k);
            std::vector<TokenQuantMeta> expected(m);
            for (std::size_t t = 0; t < m; ++t) {
                const float* row = x.data() + t*k;
                const auto bounds = std::minmax_element(row, row + k);
                const float lo = *bounds.first, span = *bounds.second - lo;
                const float delta = span / limit;
                const float scale = span ? limit / span : 0.0f;
                std::uint64_t sum = 0;
                for (std::size_t j = 0; j < k; ++j) {
                    // Force a float rounding point in the oracle even on FMA hosts.
                    volatile float scaled = (row[j] - lo) * scale;
                    const auto q = std::min(limit, static_cast<std::uint32_t>(scaled + 0.5f));
                    sum += q;
                    for (int b = 0; b < p; ++b) dense[(t*p+b)*k+j] = (q >> b) & 1;
                }
                expected[t] = {lo, delta, static_cast<float>(double(lo)*k + double(delta)*sum)};
            }
            const Words reference = reference_pack(dense, m*p, k, MR);
            for (int threads : {1, 2}) {
                for (const auto& path : kernels) {
                    Words packed(reference.size(), UINT64_MAX);
                    std::vector<TokenQuantMeta> meta(m);
                    path.pack(x.data(), m, k, p, packed.data(), meta.data(), threads);
                    auto same = [](float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; };
                    bool ok = packed == reference;
                    for (std::size_t t = 0; t < m; ++t) {
                        ok &= same(meta[t].xmin, expected[t].xmin) &&
                              same(meta[t].delta, expected[t].delta) &&
                              same(meta[t].s_tilde, expected[t].s_tilde);
                    }
                    if (!ok) {
                        std::cerr << "FAIL: packer vs dense oracle, " << backend_name(path.backend)
                                  << " k=" << k << " planes=" << p << " threads=" << threads << "\n";
                        return false;
                    }
                }
            }
        }
    }
    std::cout << "PASS: bit-exact packed words and metadata, 1..24 planes\n";
    return true;
}

static bool run_self_tests() {
    std::cout << "=== Running Kernel & Bit-Plane Self-Tests ===\n";
    // 1. Verify SHA-256 implementation on standard NIST test vector ("abc")
    const std::string abc = "abc";
    const std::string abc_sha = sha256_bytes(reinterpret_cast<const std::uint8_t*>(abc.data()), abc.size());
    if (abc_sha != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
        std::cerr << "FAIL: SHA-256 test vector mismatch: " << abc_sha << "\n";
        return false;
    }

    std::vector<KernelSet> kernels;
    BinaryTransformerEngine engine;
    for (auto backend : {ExecBackend::AVX512, ExecBackend::AVX2, ExecBackend::NEON, ExecBackend::Scalar}) {
        if (!backend_available(backend)) {
            try {
                engine.set_runtime(backend, 1, 16);
                std::cerr << "FAIL: accepted unsupported " << backend_name(backend) << "\n";
                return false;
            } catch (const std::exception&) {
                std::cout << "SKIP: " << backend_name(backend) << " unavailable, forced request rejected\n";
            }
            continue;
        }
        engine.set_runtime(backend, 1, 16);
        if (engine.active_backend() != backend) {
            std::cerr << "FAIL: did not select forced " << backend_name(backend) << "\n";
            return false;
        }
        kernels.push_back(select_backend(backend));
    }
    engine.set_runtime(ExecBackend::Auto, 1, 16);
    if (kernels.empty() || engine.active_backend() != kernels.front().backend) {
        std::cerr << "FAIL: wrong automatic backend\n";
        return false;
    }
    std::cout << "PASS: dispatch, auto=" << backend_name(engine.active_backend()) << "\n";

    std::mt19937 rng(12345);
    const std::pair<std::size_t, std::size_t> shapes[] = {
        {1, 1}, {4, 5}, {7, 9}, {16, 67}, {67, 41}, {16, 768}, {24, 2304}, {48, 768}
    };
    const std::size_t ks[] = {1, 63, 64, 65, 255, 256, 257, 511, 512, 513, 768, 3072, 524289};
    std::size_t cases = 0;
    for (auto [m, n] : shapes) {
        for (std::size_t k : ks) {
            if (m * n * k > 4'000'000) continue;
            std::vector<std::uint8_t> a(m * k), b(n * k);
            for (auto& v : a) v = static_cast<std::uint8_t>(rng() & 1);
            for (auto& v : b) v = static_cast<std::uint8_t>(rng() & 1);
            // Zero/one rows exercise all four XNOR combinations, including K padding.
            for (auto* matrix : {&a, &b}) {
                if (matrix->size() >= 2 * k) {
                    std::fill_n(matrix->begin(), k, 0);
                    std::fill_n(matrix->begin() + k, k, 1);
                }
            }
            const auto expected = reference_gemm(a, b, m, n, k);
            const auto pa = reference_pack(a, m, k, MR);
            const auto pb = reference_pack(b, n, k, NR);
            for (int th : {1, 2, 4}) {
                for (const auto& path : kernels) {
                    std::vector<std::uint32_t> got(m * n, UINT32_MAX);
                    path.gemm(pa.data(), pb.data(), got.data(), m, n, k, th);
                    if (got != expected) {
                        std::cerr << "FAIL: " << backend_name(path.backend) << " GEMM mismatch at "
                                  << m << "x" << n << "x" << k << " threads=" << th << "\n";
                        return false;
                    }
                }
                ++cases;
            }
        }
    }
    for (const auto& path : kernels)
        std::cout << "PASS: " << backend_name(path.backend) << " GEMM vs dense, " << cases << " cases\n";

    // Keep the original 24-plane reproducer and check the entire supported range.
    if (!test_activation_packing(kernels)) return false;
    {
        const std::size_t m = 5, k = 768;
        const int P = 24;
        std::normal_distribution<float> dist(0.0f, 1.5f);
        std::vector<float> x(m * k);
        for (auto& v : x) v = dist(rng);

        const std::size_t rows = m * static_cast<std::size_t>(P);
        const std::size_t blocks = (k + KB - 1) / KB;
        Words packed_scalar(((rows + MR - 1) / MR) * blocks * MR * 8, 0ULL);
        std::vector<TokenQuantMeta> meta_scalar(m);
        pack_activations_scalar(x.data(), m, k, P, packed_scalar.data(), meta_scalar.data(), 2);

        for (const auto& path : kernels) {
            Words packed(packed_scalar.size());
            std::vector<TokenQuantMeta> meta(m);
            path.pack(x.data(), m, k, P, packed.data(), meta.data(), 2);
            if (packed != packed_scalar) {
                std::cerr << "FAIL: " << backend_name(path.backend) << " 24-plane packing mismatch\n";
                return false;
            }
        }

        // Check Route-A layer reconstruction error vs direct FP32 matmul
        const std::size_t n = 128;
        std::vector<std::uint8_t> b_bits(n * k);
        std::vector<std::uint32_t> row_pop(n, 0);
        std::vector<float> alpha(n), beta(n);
        for (std::size_t r = 0; r < n; ++r) {
            alpha[r] = 0.08f + 0.01f * static_cast<float>(r % 5);
            beta[r] = -0.5f * alpha[r] + 0.003f * static_cast<float>(static_cast<int>(r % 7) - 3);
            for (std::size_t c = 0; c < k; ++c) {
                std::uint8_t bit = static_cast<std::uint8_t>(rng() & 1);
                b_bits[r * k + c] = bit;
                row_pop[r] += bit;
            }
        }
        auto pb = reference_pack(b_bits, n, k, NR);
        std::vector<std::uint32_t> c_mat(rows * n, 0);
        gemm_scalar(packed_scalar.data(), pb.data(), c_mat.data(), rows, n, k, 2);

        float max_err = 0.0f;
        for (std::size_t tok = 0; tok < m; ++tok) {
            for (std::size_t r = 0; r < n; ++r) {
                double ref = 0.0;
                for (std::size_t col = 0; col < k; ++col) {
                    const double w = alpha[r] * static_cast<double>(b_bits[r * k + col]) + beta[r];
                    ref += w * static_cast<double>(x[tok * k + col]);
                }
                std::uint64_t q_dot = 0;
                for (int b = 0; b < P; ++b) {
                    q_dot += static_cast<std::uint64_t>(c_mat[(tok * P + b) * n + r]) << b;
                }
                const double bx = static_cast<double>(meta_scalar[tok].xmin) * row_pop[r] +
                                  static_cast<double>(meta_scalar[tok].delta) * static_cast<double>(q_dot);
                const float got = static_cast<float>(alpha[r] * bx + beta[r] * static_cast<double>(meta_scalar[tok].s_tilde));
                max_err = std::max(max_err, std::abs(got - static_cast<float>(ref)));
            }
        }
        std::cout << "PASS: Route-A 24-bitplane vs FP32 linear max abs err = " << max_err << "\n";
        if (max_err > 1e-4f) {
            std::cerr << "FAIL: Route-A reconstruction error too large\n";
            return false;
        }
    }

    std::cout << "PASS: All self-tests succeeded.\n";
    return true;
}

template <typename T>
static std::vector<T> read_binary_file(const std::string& path, std::size_t count, bool exact = true) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open file: " + path);
    const auto bytes = count * sizeof(T);
    if (f.tellg() < 0 || static_cast<std::size_t>(f.tellg()) < bytes ||
        (exact && static_cast<std::size_t>(f.tellg()) != bytes))
        throw std::runtime_error("Unexpected input length: " + path);
    f.seekg(0, std::ios::beg);
    std::vector<T> out(bytes / sizeof(T));
    if (!f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error("Failed reading file: " + path);
    }
    return out;
}

static std::uint8_t argmax256(const float* logits) {
    std::size_t best = 0;
    float best_v = logits[0];
    for (std::size_t i = 1; i < 256; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return static_cast<std::uint8_t>(best);
}

struct ParityMetrics {
    double tf_argmax_agreement_pct = 0.0;
    int tf_argmax_matches = 0;
    float tf_max_abs_logit_diff = 0.0f;
    float tf_kv_step_max_diff = 0.0f;

    double gen_argmax_agreement_pct = 0.0;
    int gen_argmax_matches = 0;
    float gen_max_abs_logit_diff = 0.0f;
};

static ParityMetrics run_parity_suite(BinaryTransformerEngine& engine,
                                      const std::string& held_path,
                                      const std::string& ref_tf_logits_path,
                                      const std::string& ref_gen_logits_path,
                                      const std::string& ref_gen_tokens_path) {
    ParityMetrics pm;
    auto held = read_binary_file<std::uint8_t>(held_path, 256, false);
    if (held.size() < 256) throw std::runtime_error("held file shorter than 256 bytes");
    auto ref_tf = read_binary_file<float>(ref_tf_logits_path, 256 * 256);
    if (ref_tf.size() != 256 * 256) throw std::runtime_error("ref_tf_logits must be 256x256 floats");

    // 1. 256-token teacher-forced sequence forward
    std::vector<float> seq_logits(256 * 256, 0.0f);
    engine.reset_kv_cache();
    engine.forward_sequence(held.data(), 256, seq_logits.data());

    // Also verify KV-cached single-token forward_step matches forward_sequence across all 256 tokens!
    std::vector<float> step_logits(256 * 256, 0.0f);
    engine.reset_kv_cache();
    for (std::size_t t = 0; t < 256; ++t) {
        engine.forward_step(held[t], t, step_logits.data() + t * 256);
    }

    for (std::size_t t = 0; t < 256; ++t) {
        const float* got_row = seq_logits.data() + t * 256;
        const float* step_row = step_logits.data() + t * 256;
        const float* ref_row = ref_tf.data() + t * 256;
        if (argmax256(got_row) == argmax256(ref_row)) {
            ++pm.tf_argmax_matches;
        }
        for (std::size_t v = 0; v < 256; ++v) {
            pm.tf_max_abs_logit_diff = std::max(pm.tf_max_abs_logit_diff,
                                                std::abs(got_row[v] - ref_row[v]));
            pm.tf_kv_step_max_diff = std::max(pm.tf_kv_step_max_diff,
                                              std::abs(got_row[v] - step_row[v]));
        }
    }
    pm.tf_argmax_agreement_pct = 100.0 * static_cast<double>(pm.tf_argmax_matches) / 256.0;

    // 2. 256-token KV-cached autoregressive greedy rollout from 16-byte prompt
    if (!ref_gen_logits_path.empty() && !ref_gen_tokens_path.empty()) {
        auto ref_gen_logits = read_binary_file<float>(ref_gen_logits_path, 256 * 256);
        auto ref_gen_tokens = read_binary_file<std::uint8_t>(ref_gen_tokens_path, 256);
        if (ref_gen_logits.size() != 256 * 256 || ref_gen_tokens.size() != 256) {
            throw std::runtime_error("Invalid ref_gen dimensions");
        }

        engine.reset_kv_cache();
        std::vector<float> prompt_logits(16 * 256);
        engine.forward_sequence(held.data(), 16, prompt_logits.data());

        std::vector<float> cur_logits(256);
        std::copy(prompt_logits.end() - 256, prompt_logits.end(), cur_logits.begin());

        for (std::size_t step = 0; step < 256; ++step) {
            const float* ref_row = ref_gen_logits.data() + step * 256;
            for (std::size_t v = 0; v < 256; ++v) {
                pm.gen_max_abs_logit_diff = std::max(pm.gen_max_abs_logit_diff,
                                                     std::abs(cur_logits[v] - ref_row[v]));
            }
            const std::uint8_t nxt = argmax256(cur_logits.data());
            if (nxt == ref_gen_tokens[step]) {
                ++pm.gen_argmax_matches;
            }
            if (step + 1 < 256) {
                engine.forward_step(nxt, 16 + step, cur_logits.data());
            }
        }
        pm.gen_argmax_agreement_pct = 100.0 * static_cast<double>(pm.gen_argmax_matches) / 256.0;
    }

    return pm;
}

// Match cpu_steal.snapshot. Keep /proc/stat reads outside the stopwatch.
// The Python runner computes deltas, percentages and eligibility for both
// these exact phase windows and the complete cold-process trial.
struct CpuTicks {
    std::uint64_t total = 0, steal = 0;
    bool valid = false;

    void read() {
#ifdef __linux__
        std::ifstream stat("/proc/stat");
        std::string cpu;
        if (!(stat >> cpu) || cpu != "cpu") return;
        for (int i = 0; i < 8; ++i) {
            if (!(stat >> steal)) return;
            total += steal;
        }
        valid = true;
#endif
    }

    friend std::ostream& operator<<(std::ostream& out, const CpuTicks& t) {
        if (!t.valid) return out << "null";
        return out << '[' << t.total << ',' << t.steal << ']';
    }
};

struct Trial {
    CpuTicks before, after;
    friend std::ostream& operator<<(std::ostream& out, const Trial& t) {
        return out << '[' << t.before << ',' << t.after << ']';
    }
};

static double benchmark_decode_tok_per_s(BinaryTransformerEngine& engine,
                                         ExecBackend backend,
                                         int threads,
                                         int bitplanes,
                                         std::size_t gen_tokens,
                                         int warmup_tokens, std::string* hash = nullptr, Trial* trial = nullptr) {
    if (threads) engine.set_runtime(backend, threads, bitplanes);
    std::vector<float> logits(256 * gen_tokens);

    // Warmup
    engine.reset_kv_cache();
    std::uint8_t tok = 65;
    for (int w = 0; w < warmup_tokens; ++w) {
        engine.forward_step(tok, static_cast<std::size_t>(w), logits.data());
        tok = argmax256(logits.data());
    }

    // Timed KV-cached autoregressive token generation
    engine.reset_kv_cache();
    tok = 84; // 'T'
    if (trial) trial->before.read();
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < gen_tokens; ++i) {
        float* row = logits.data() + i * 256;
        engine.forward_step(tok, i, row);
        tok = argmax256(row);
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (trial) trial->after.read();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    if (hash) *hash = sha256_bytes(reinterpret_cast<const std::uint8_t*>(logits.data()),
                                   logits.size() * sizeof(float));
    return static_cast<double>(gen_tokens) / secs;
}

static double benchmark_prefill_tok_per_s(BinaryTransformerEngine& engine,
                                          ExecBackend backend,
                                          int threads,
                                          int bitplanes,
                                          std::size_t seq_len,
                                          int runs, std::string* hash = nullptr, Trial* trial = nullptr) {
    if (threads) engine.set_runtime(backend, threads, bitplanes);
    std::vector<std::uint8_t> seq(seq_len);
    for (std::size_t i = 0; i < seq_len; ++i) seq[i] = static_cast<std::uint8_t>((i * 31 + 17) & 0xFF);
    std::vector<float> logits(seq_len * 256);

    // 1 warmup pass
    engine.forward_sequence(seq.data(), seq_len, logits.data());

    if (trial) trial->before.read();
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < runs; ++r) {
        engine.forward_sequence(seq.data(), seq_len, logits.data());
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (trial) trial->after.read();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    if (hash) *hash = sha256_bytes(reinterpret_cast<const std::uint8_t*>(logits.data()),
                                   logits.size() * sizeof(float));
    return static_cast<double>(seq_len * static_cast<std::size_t>(runs)) / secs;
}

} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** wide_argv) {
#else
int main(int argc, char** argv) {
#endif
    std::cout.setf(std::ios::unitbuf);
    try {
#ifdef _WIN32
        // Match the UTF-8 path convention at the Python ctypes boundary.
        std::vector<std::string> argv;
        for (int i = 0; i < argc; ++i)
            argv.push_back(std::filesystem::path(wide_argv[i]).u8string());
#endif
        std::string packed_path, scales_path, shared_path, expected_packed_sha256;
        std::string held_path, ref_tf_path, ref_gen_logits_path, ref_gen_tokens_path, json_out_path;
        bool do_self_test = false, v1_tuning = false, external = false;
        bool do_parity = false;
        bool do_bpb = false;
        bool do_bench = false, selected = false, plan_only = false;
        std::uint64_t ram_cap = EngineConfig{}.ram_cap_bytes;
        bool subset_sum = true;
        ExecBackend eval_backend = ExecBackend::Auto;
        int bitplanes = 16;
        int threads = 0;
        std::size_t bpb_offset = 0;
        std::size_t bpb_blocks = 256;
        std::size_t bench_tokens = 128;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto next_val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
                return argv[++i];
            };
            if (arg == "--packed" || arg == "--scales" || arg == "--shared") external = true;
            if (arg == "--v1-tuning") v1_tuning = true;
            else if (arg == "--self-test") do_self_test = true;
            else if (arg == "--parity") do_parity = true;
            else if (arg == "--eval-bpb") do_bpb = true;
            else if (arg == "--subset-sum") subset_sum = true;
            else if (arg == "--no-subset-sum") subset_sum = false;
            else if (arg == "--bench") do_bench = true;
            else if (arg == "--bench-selected") selected = true;
            else if (arg == "--plan") plan_only = true;
            else if (arg == "--ram-cap-bytes") ram_cap = unsigned_arg(next_val());
            else if (arg == "--packed") packed_path = next_val();
            else if (arg == "--expected-packed-sha256" || arg == "--expected-sha256") {
                expected_packed_sha256 = next_val();
                if (expected_packed_sha256.size() != 64 ||
                    expected_packed_sha256.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) {
                    throw std::runtime_error("Expected packed SHA-256 must be 64 hexadecimal digits");
                }
                std::transform(expected_packed_sha256.begin(), expected_packed_sha256.end(),
                               expected_packed_sha256.begin(), [](char c) {
                    return c >= 'A' && c <= 'F' ? static_cast<char>(c - 'A' + 'a') : c;
                });
            }
            else if (arg == "--scales") scales_path = next_val();
            else if (arg == "--shared") shared_path = next_val();
            else if (arg == "--held") held_path = next_val();
            else if (arg == "--ref-tf") ref_tf_path = next_val();
            else if (arg == "--ref-gen-logits") ref_gen_logits_path = next_val();
            else if (arg == "--ref-gen-tokens") ref_gen_tokens_path = next_val();
            else if (arg == "--eval-backend") {
                const auto value = next_val();
                if (value == "auto") eval_backend = ExecBackend::Auto;
                else if (value == "scalar") eval_backend = ExecBackend::Scalar;
                else if (value == "avx512") eval_backend = ExecBackend::AVX512;
                else if (value == "avx2") eval_backend = ExecBackend::AVX2;
                else if (value == "neon") eval_backend = ExecBackend::NEON;
                else throw std::runtime_error("Expected auto, scalar, avx512, avx2 or neon");
            }
            else if (arg == "--bitplanes") bitplanes = std::stoi(next_val());
            else if (arg == "--threads") {
                const auto value = next_val();
                auto n = value == "auto" ? 0 : unsigned_arg(value);
                if (n > INT32_MAX) throw std::runtime_error("Invalid thread count");
                threads = static_cast<int>(n);
            }
            else if (arg == "--bpb-offset") bpb_offset = unsigned_arg(next_val());
            else if (arg == "--bpb-blocks") bpb_blocks = unsigned_arg(next_val());
            else if (arg == "--bench-tokens") bench_tokens = unsigned_arg(next_val());
            else if (arg == "--json-out") json_out_path = next_val();
            else {
                std::cerr << "Unknown argument: " << arg << "\n";
                return 2;
            }
        }

        if (bench_tokens == 0 || bench_tokens > 512)
            throw std::runtime_error("--bench-tokens must be in [1, 512]");
        const CpuInfo cpu = read_cpu_info();
        std::cout << "CPU Model: " << cpu.model_name << "\n";
        std::cout << "Logical CPUs: " << cpu.logical_cpus << " (OpenMP max_threads=" << omp_get_max_threads() << ")\n";
        std::cout << "AVX-512 VPOPCNTDQ Supported: " << (cpu.has_avx512_vpopcntdq ? "YES" : "NO") << "\n";
        std::cout << "AVX-512 Flags: " << (cpu.avx512_flags.empty() ? "(none)" : cpu.avx512_flags) << "\n";

        if (do_self_test) {
            if (!run_self_tests()) return 1;
        }

        if (!do_parity && !do_bpb && !do_bench && !selected && !plan_only) {
            return 0;
        }

        if (external && (packed_path.empty() || scales_path.empty() || shared_path.empty())) {
            throw std::runtime_error("--packed, --scales, and --shared are required for engine runs");
        }

        EngineConfig cfg;
        cfg.bitplanes = bitplanes;
        cfg.num_threads = threads;
        cfg.ram_cap_bytes = ram_cap;
        cfg.backend = eval_backend;
        cfg.subset_sum = subset_sum;
        cfg.v1_tuning = v1_tuning;

        Trial load, decode, prefill;
        if (selected) load.before.read();
        const auto t_load0 = std::chrono::steady_clock::now();
        BinaryTransformerEngine engine;
        if (external) {
            engine.load(packed_path, scales_path, shared_path, cfg);
        } else {
#ifdef HM_EMBED_P3B
            load_embedded(engine, cfg);
#else
            throw std::runtime_error("No embedded P3b image. Build with P3B set or supply --packed, --scales and --shared");
#endif
        }
        if (!expected_packed_sha256.empty() && engine.packed_sha256() != expected_packed_sha256) {
            throw std::runtime_error("Packed weights SHA-256 mismatch: got " + engine.packed_sha256() +
                                     ", expected " + expected_packed_sha256);
        }
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        if (selected) load.after.read();
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "Loaded packed weights (SHA-256 " << engine.packed_sha256()
                  << ") in " << load_s << " s | bitplanes=" << bitplanes
                  << " | active_backend=" << backend_name(engine.active_backend()) << "\n";

        const auto plan = engine.plan(); // save before legacy fixed-count benchmarks
        const int max_threads = threads ? threads : engine.cpu().workers;
        std::cout << "CPU plan | worker cap=" << engine.cpu().workers
                  << " | decode=" << backend_name(plan.decode) << "/" << plan.decode.threads
                  << " | prefill=" << backend_name(plan.prefill) << "/" << plan.prefill.threads
                  << " | tuning=" << plan.seconds << " s | reserved=" << engine.budget().reserved()
                  << " | cap=" << engine.budget().cap() << " bytes\n";
        const bool eval_tables = engine.using_subset_sum();
        ParityMetrics pm;
        if (do_parity) {
            pm = run_parity_suite(engine, held_path, ref_tf_path, ref_gen_logits_path, ref_gen_tokens_path);
            std::cout << std::setprecision(6);
            std::cout << "[Parity - 256-token Teacher-Forced] greedy_argmax_agreement = "
                      << pm.tf_argmax_agreement_pct << "% (" << pm.tf_argmax_matches << "/256)"
                      << " | max_abs_logit_diff = " << pm.tf_max_abs_logit_diff
                      << " | seq_vs_kv_step_diff = " << pm.tf_kv_step_max_diff << "\n";
            if (!ref_gen_logits_path.empty()) {
                std::cout << "[Parity - 256-token Greedy Rollout] token_agreement = "
                          << pm.gen_argmax_agreement_pct << "% (" << pm.gen_argmax_matches << "/256)"
                          << " | max_abs_logit_diff = " << pm.gen_max_abs_logit_diff << "\n";
            }
        }

        std::string logits_sha;
        double held_bpb = 0.0;
        double held_total_nll = 0.0;
        double bpb_seconds = 0.0;
        if (do_bpb) {
            std::ifstream held(std::filesystem::u8path(held_path), std::ios::binary | std::ios::ate);
            if (!held || held.tellg() < 0) throw std::runtime_error("Cannot read held file");
            const auto available = static_cast<std::size_t>(held.tellg()) / 512;
            if (!bpb_blocks || bpb_offset > available || bpb_blocks > available - bpb_offset) {
                throw std::runtime_error("held file too small for requested --bpb-offset + --bpb-blocks");
            }
            held.seekg(bpb_offset * 512);
            const auto tb0 = std::chrono::steady_clock::now();
            held_bpb = engine.evaluate_bpb(held, bpb_blocks, &held_total_nll, &logits_sha);
            bpb_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
            std::cout << std::setprecision(6);
            std::cout << "[Held-Out Eval] offset=" << bpb_offset << " blocks=" << bpb_blocks
                      << " (" << (bpb_blocks * 511) << " scored bytes) | bpb = " << held_bpb
                      << " | total_nll = " << held_total_nll
                      << " | time = " << bpb_seconds << " s ("
                      << (static_cast<double>(bpb_blocks * 512) / bpb_seconds) << " prefill tok/s)\n";
        }

        double tok_s_1t = 0.0;
        double tok_s_mt = 0.0;
        double tok_s_scalar_1t = 0.0;
        double tok_s_scalar_mt = 0.0;
        double prefill_tok_s_1t = 0.0;
        double prefill_tok_s_mt = 0.0;
        double prefill_tok_s_scalar_1t = 0.0;

        double selected_decode = 0, selected_prefill = 0;
        std::string decode_hash, prefill_hash;
        if (selected) {
            selected_decode = benchmark_decode_tok_per_s(engine, eval_backend, 0, bitplanes,
                                                          bench_tokens, 8, &decode_hash, &decode);
            selected_prefill = benchmark_prefill_tok_per_s(engine, eval_backend, 0, bitplanes,
                                                           512, 1, &prefill_hash, &prefill);
            std::cout << "Selected decode " << selected_decode << " tok/s, prefill "
                      << selected_prefill << " tok/s\n";
        }

        if (do_bench) {
            std::cout << "=== Benchmarking Throughput (" << bench_tokens << " KV-cached decode tokens + 512-ctx prefill) ===\n";
            if (cpu.has_avx512_vpopcntdq) {
                tok_s_1t = benchmark_decode_tok_per_s(engine, ExecBackend::AVX512, 1, bitplanes, bench_tokens, 8);
                tok_s_mt = benchmark_decode_tok_per_s(engine, ExecBackend::AVX512, max_threads, bitplanes, bench_tokens, 8);
                prefill_tok_s_1t = benchmark_prefill_tok_per_s(engine, ExecBackend::AVX512, 1, bitplanes, 512, 2);
                prefill_tok_s_mt = benchmark_prefill_tok_per_s(engine, ExecBackend::AVX512, max_threads, bitplanes, 512, 2);

                tok_s_scalar_1t = benchmark_decode_tok_per_s(engine, ExecBackend::Scalar, 1, bitplanes, bench_tokens, 4);
                tok_s_scalar_mt = benchmark_decode_tok_per_s(engine, ExecBackend::Scalar, max_threads, bitplanes, bench_tokens, 4);
                prefill_tok_s_scalar_1t = benchmark_prefill_tok_per_s(engine, ExecBackend::Scalar, 1, bitplanes, 512, 1);
            } else {
                // Non-AVX-512 CPU: Auto dispatches cleanly to the scalar fallback path.
                tok_s_scalar_1t = benchmark_decode_tok_per_s(engine, ExecBackend::Scalar, 1, bitplanes, bench_tokens, 8);
                tok_s_scalar_mt = benchmark_decode_tok_per_s(engine, ExecBackend::Scalar, max_threads, bitplanes, bench_tokens, 8);
                prefill_tok_s_scalar_1t = benchmark_prefill_tok_per_s(engine, ExecBackend::Scalar, 1, bitplanes, 512, 1);
                prefill_tok_s_mt = benchmark_prefill_tok_per_s(engine, ExecBackend::Scalar, max_threads, bitplanes, 512, 1);
                tok_s_1t = tok_s_scalar_1t;
                tok_s_mt = tok_s_scalar_mt;
                prefill_tok_s_1t = prefill_tok_s_scalar_1t;
            }

            std::cout << std::setprecision(2);
            std::cout << "Decode tokens/s (single-thread, 1T):        " << tok_s_1t << " tok/s\n";
            std::cout << "Decode tokens/s (all-threads, " << max_threads << "T):         " << tok_s_mt << " tok/s\n";
            std::cout << "Decode tokens/s (scalar fallback, 1T):      " << tok_s_scalar_1t << " tok/s\n";
            std::cout << "Decode tokens/s (scalar fallback, " << max_threads << "T):     " << tok_s_scalar_mt << " tok/s\n";
            std::cout << "Prefill 512-ctx tokens/s (1T / " << max_threads << "T):        "
                      << prefill_tok_s_1t << " / " << prefill_tok_s_mt << " tok/s\n";
        }

        engine.budget().check();
        const double rss_mb = peak_rss_mb();
        std::cout << std::setprecision(2) << "Peak RSS RAM: " << rss_mb << " MiB\n";

        if (!json_out_path.empty()) {
            std::ofstream jf(std::filesystem::u8path(json_out_path));
            jf.exceptions(std::ios::failbit | std::ios::badbit);
            jf << std::fixed << std::setprecision(8);
            jf << "{\n";
            if (selected) {
                jf << "  \"load_ticks\": " << load << ",\n"
                   << "  \"decode_ticks\": " << decode << ",\n"
                   << "  \"prefill_ticks\": " << prefill << ",\n";
            }
            jf << "  \"cpu_model\": \"" << json_escape(cpu.model_name) << "\",\n"
               << "  \"logical_cpus\": " << cpu.logical_cpus << ",\n"
               << "  \"physical_cores\": " << engine.cpu().physical << ",\n"
               << "  \"worker_limit\": " << engine.cpu().workers << ",\n"
               << "  \"bench_tokens\": " << bench_tokens << ",\n"
               << "  \"threads_used\": " << plan.decode.threads << ",\n"
               << "  \"prefill_threads\": " << plan.prefill.threads << ",\n"
               << "  \"decode_backend\": \"" << backend_name(plan.decode) << "\",\n"
               << "  \"prefill_backend\": \"" << backend_name(plan.prefill) << "\",\n"
               << "  \"autotune_seconds\": " << plan.seconds << ",\n"
               << "  \"autotune_probes\": " << plan.probes << ",\n"
               << "  \"autotune_cached\": " << (plan.cached ? "true" : "false") << ",\n"
               << "  \"load_seconds_including_tune\": " << load_s << ",\n"
               << "  \"ram_cap_bytes\": " << engine.budget().cap() << ",\n"
               << "  \"workspace_bytes\": " << engine.workspace().bytes() << ",\n"
               << "  \"workspace_alignment\": " << NativeWorkspace::alignment << ",\n"
               << "  \"workspace_aligned\": " << (engine.workspace().aligned() ? "true" : "false") << ",\n"
               << "  \"reserved_bytes\": " << engine.budget().reserved() << ",\n"
               << "  \"selected_decode_tok_s\": " << selected_decode << ",\n"
               << "  \"selected_prefill_tok_s\": " << selected_prefill << ",\n"
               << "  \"decode_logits_sha256\": \"" << decode_hash << "\",\n"
               << "  \"prefill_logits_sha256\": \"" << prefill_hash << "\",\n"
               << "  \"has_avx2\": " << (backend_available(ExecBackend::AVX2) ? "true" : "false") << ",\n"
               << "  \"has_neon\": " << (backend_available(ExecBackend::NEON) ? "true" : "false") << ",\n"
               << "  \"has_avx512_vpopcntdq\": " << (cpu.has_avx512_vpopcntdq ? "true" : "false") << ",\n"
               << "  \"avx512_flags\": \"" << json_escape(cpu.avx512_flags) << "\",\n"
               << "  \"cpu_flags\": \"" << json_escape(cpu.flags) << "\",\n"
               << "  \"active_primary_backend\": \"" << backend_name(plan.prefill) << "\",\n"
               << "  \"bitplanes\": " << bitplanes << ",\n"
               << "  \"packed_sha256\": \"" << engine.packed_sha256() << "\",\n"
               << "  \"parity_256_teacher_forced\": {\n"
               << "    \"argmax_agreement_pct\": " << pm.tf_argmax_agreement_pct << ",\n"
               << "    \"argmax_matches\": " << pm.tf_argmax_matches << ",\n"
               << "    \"max_abs_logit_diff\": " << pm.tf_max_abs_logit_diff << ",\n"
               << "    \"seq_vs_kv_step_max_diff\": " << pm.tf_kv_step_max_diff << "\n"
               << "  },\n"
               << "  \"parity_256_greedy_rollout\": {\n"
               << "    \"argmax_agreement_pct\": " << pm.gen_argmax_agreement_pct << ",\n"
               << "    \"argmax_matches\": " << pm.gen_argmax_matches << ",\n"
               << "    \"max_abs_logit_diff\": " << pm.gen_max_abs_logit_diff << "\n"
               << "  },\n"
               << "  \"held_out_bpb\": " << held_bpb << ",\n"
               << "  \"decode_subset_sum\": " << (eval_tables ? "true" : "false") << ",\n"
               << "  \"held_out_logits_sha256\": " << "\"" << logits_sha << "\"" << ",\n"
               << "  \"held_out_total_nll\": " << held_total_nll << ",\n"
               << "  \"held_out_bpb_offset\": " << bpb_offset << ",\n"
               << "  \"held_out_bpb_blocks\": " << bpb_blocks << ",\n"
               << "  \"held_out_bpb_seconds\": " << bpb_seconds << ",\n"
               << "  \"decode_tokens_per_s_single_thread\": " << tok_s_1t << ",\n"
               << "  \"decode_tokens_per_s_all_threads\": " << tok_s_mt << ",\n"
               << "  \"decode_tokens_per_s_scalar_single_thread\": " << tok_s_scalar_1t << ",\n"
               << "  \"decode_tokens_per_s_scalar_all_threads\": " << tok_s_scalar_mt << ",\n"
               << "  \"prefill_512_tokens_per_s_single_thread\": " << prefill_tok_s_1t << ",\n"
               << "  \"prefill_512_tokens_per_s_all_threads\": " << prefill_tok_s_mt << ",\n"
               << "  \"prefill_512_tokens_per_s_scalar_single_thread\": " << prefill_tok_s_scalar_1t << ",\n"
               << "  \"peak_rss_mib\": " << rss_mb << "\n"
               << "}\n";
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << "\n";
        return 1;
    }
}
