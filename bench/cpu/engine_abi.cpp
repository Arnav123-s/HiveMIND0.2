// Narrow ctypes boundary for Engine B. No tensor library or Python headers here.
#define HMB_BUILD
#include "engine_abi.h"
#include "engine.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>

using Engine = BinaryTransformerEngine;

// Keep the immutable fallback outside the engine. Only this adapter can
// mutate the live parameters, and a swap always invalidates the KV cache.
class LastBlockOverlay {
    std::vector<float> original_overlay_;
public:
    void swap(Engine& engine, const float* values, std::size_t count);
};

void LastBlockOverlay::swap(Engine& engine, const float* values, std::size_t count) {
    if (engine.blocks_.empty()) throw std::logic_error("Load weights before swapping the last block");
    auto& b = engine.blocks_.back();
    // Same ordering as engine_b.py. Packed bits and row counts are immutable.
    std::array<std::vector<float>*, 12> fields = {
        &b.qkv.alpha, &b.qkv.beta, &b.proj.alpha, &b.proj.beta,
        &b.fc1.alpha, &b.fc1.beta, &b.fc2.alpha, &b.fc2.beta,
        &b.ln1.weight, &b.ln1.bias, &b.ln2.weight, &b.ln2.bias};
    std::size_t size = 0;
    for (auto field : fields) size += field->size();
    if (count != (values ? size : 0)) throw std::invalid_argument("Invalid last-block length");
    engine.budget_.check();
    if (values) {
        // Complete validation and any allocation before touching live parameters.
        for (std::size_t i = 0; i < count; ++i)
            if (!std::isfinite(values[i])) throw std::invalid_argument("Nonfinite last-block parameter");
        auto p = values;
        for (auto layer : {&b.qkv, &b.proj, &b.fc1, &b.fc2}) {
            const auto n = layer->out_features;
            for (std::size_t i = 0; i < n; ++i) {
                const float a = p[i], bias = p[n+i];
                if (a <= 0 || bias < -2*a || bias > a || !std::isfinite(a + bias))
                    throw std::invalid_argument("Invalid last-block scales");
            }
            p += 2*n;
        }
        if (original_overlay_.empty()) {
            engine.budget_.check(size * sizeof(float));
            original_overlay_.reserve(size);
            for (auto field : fields)
                original_overlay_.insert(original_overlay_.end(), field->begin(), field->end());
        }
    } else if (!original_overlay_.empty()) {
        values = original_overlay_.data();
    }
    if (values) {
        for (auto field : fields) {
            std::copy_n(values, field->size(), field->begin());
            values += field->size();
        }
    }
    engine.reset_kv_cache();
}

static_assert(sizeof(HmbRequest) == 40 && sizeof(HmbPlan) == 48);

template <typename Fn>
static const char* guarded(Fn fn) noexcept {
    try {
        fn();
        return nullptr;
    } catch (const std::exception& e) {
        static thread_local char message[512];
        std::snprintf(message, sizeof(message), "%s", e.what());
        return message;
    } catch (...) {
        return "Engine B failed";
    }
}

// Only the owning standalone binding has the private per-instance operations.
// None is exported as a callable C entry point.
struct HmbHandle {
    using Swap = const char* (*)(HmbHandle*, const float*, std::size_t);
    using Step = const char* (*)(HmbHandle*, std::uint8_t, std::size_t, float*);
    using Read = const char* (*)(HmbHandle*, const std::uint8_t*, std::size_t, float*, const float*);
    Swap swap = [](HmbHandle* h, const float* p, std::size_t n) {
        return guarded([&] { h->overlay.swap(h->engine, p, n); });
    };
    Step step = [](HmbHandle* h, std::uint8_t token, std::size_t pos, float* out) {
        return guarded([&] { h->engine.forward_step(token, pos, out); });
    };
    Read read = [](HmbHandle* h, const std::uint8_t* p, std::size_t n, float* out, const float* delta) {
        return guarded([&] { h->engine.forward_sequence(p, n, out, delta); });
    };
    using Admit = const char* (*)(HmbHandle*, std::uint64_t);
    Admit admit = [](HmbHandle* h, std::uint64_t delta) {
        return guarded([&] { h->engine.budget().check(delta); });
    };
    using SwapFull = const char* (*)(HmbHandle*, const std::uint8_t*, std::size_t,
                                      const float*, std::size_t);
    SwapFull swap_full = [](HmbHandle* h, const std::uint8_t* bits, std::size_t bytes,
                            const float* levels, std::size_t count) {
        return guarded([&] { h->engine.swap_full(bits, bytes, levels, count); });
    };
    Engine engine;
    LastBlockOverlay overlay;
};

static ExecBackend backend(std::uint32_t id) {
    switch (id) {
        case 0: return ExecBackend::Auto;
        case 1: return ExecBackend::Scalar;
        case 2: return ExecBackend::AVX512;
        case 3: return ExecBackend::AVX2;
        case 4: return ExecBackend::NEON;
        default: throw std::invalid_argument("Unsupported forced Engine B backend");
    }
}

const char* hmb_open_v1(HmbHandle** out, const HmbSpans* s, const HmbRequest* r, HmbPlan* plan) {
    if (out) *out = nullptr;
    return guarded([&] {
        const std::uint16_t one = 1;
        if (!out || !s || !r || !plan || !*reinterpret_cast<const std::uint8_t*>(&one) ||
            r->struct_size < sizeof(*r) || r->version != 1 ||
            plan->struct_size < sizeof(*plan) || plan->version != 1)
            throw std::invalid_argument("Invalid v1 request or plan");
        EngineConfig cfg;
        if (!r->cap_bytes || r->cap_bytes > cfg.ram_cap_bytes ||
            std::max({r->prefill_threads, r->decode_threads, r->training_threads}) > 4)
            throw std::invalid_argument("Invalid threads or RAM cap");
        const auto pre = backend(r->prefill_backend), dec = backend(r->decode_backend);
        const auto train = backend(r->training_backend);
        if (std::max({s->packed_size, s->scales_size, s->shared_size}) > SIZE_MAX)
            throw std::invalid_argument("Invalid model spans");
        cfg.ram_cap_bytes = r->cap_bytes;
        // Ordinary laptop requests retain their joint S-W13e sweep. For
        // independent ISAs use the bounded v1 policy and validate both choices.
        cfg.v1_tuning = pre != dec;
        cfg.backend = pre == dec ? pre : ExecBackend::Auto;
        cfg.num_threads = (r->prefill_threads && r->decode_threads) ? int(r->prefill_threads) : 0;
        auto h = std::make_unique<HmbHandle>();
        auto& e = h->engine;
        e.load_spans(s->packed, s->packed_size, s->scales, s->scales_size,
                     s->shared, s->shared_size, cfg);
        if (r->training_threads > unsigned(e.cpu().workers) || !backend_available(train) ||
            (train == ExecBackend::AVX512 && !e.cpu().avx512))
            throw std::invalid_argument("Unsupported training request");
        auto resolve = [](Choice sampled, unsigned n, ExecBackend mode) -> Choice {
            return {n ? int(n) : sampled.threads, mode == ExecBackend::Auto ? sampled.backend : mode};
        };
        const auto& p = e.plan();
        e.set_choices(resolve(p.prefill, r->prefill_threads, pre),
                      resolve(p.decode, r->decode_threads, dec));
        *plan = {sizeof(*plan), 1, unsigned(p.prefill.threads), unsigned(p.prefill.backend),
                 unsigned(p.decode.threads), unsigned(p.decode.backend),
                 0, 0, e.budget().cap(), p.seconds};
        *out = h.release();
    });
}

void hmb_close_v1(HmbHandle* h) { delete h; }

const char* hmb_forward_v1(HmbHandle* h, const std::uint8_t* data, std::uint64_t count, float* out) {
    if (!h || !data || !out || count == 0 || count > 512) return "Invalid forward arguments";
    return guarded([&] { h->engine.forward_sequence(data, count, out); });
}
