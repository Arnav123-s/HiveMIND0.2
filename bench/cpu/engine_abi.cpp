// Narrow ctypes boundary for Engine B. No tensor library or Python headers here.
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

struct Handle {
    Engine engine;
    LastBlockOverlay overlay;
};

struct Plan {
    int prefill_threads, decode_threads, prefill_avx512, decode_avx512;
    std::uint64_t cap_bytes;
    double autotune_s;
};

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

extern "C" {
const char* hmb_open(Handle** out, const char* packed, const char* scales, const char* shared,
                     int threads, int backend, std::uint64_t cap, Plan* info) {
    return guarded([&] {
        EngineConfig cfg;
        cfg.num_threads = threads;
        cfg.ram_cap_bytes = cap;
        switch (backend) {
            case 0: cfg.backend = ExecBackend::Auto; break;
            case 1: cfg.backend = ExecBackend::Scalar; break;
            case 2: cfg.backend = ExecBackend::AVX512; break;
            default: throw std::invalid_argument("Unknown Engine B backend");
        }
        auto handle = std::make_unique<Handle>();
        auto& engine = handle->engine;
        engine.load(packed, scales, shared, cfg);
        const auto& plan = engine.plan();
        *info = {plan.prefill.threads, plan.decode.threads, plan.prefill.avx512,
                 plan.decode.avx512, engine.budget().cap(), plan.seconds};
        *out = handle.release();
    });
}

void hmb_close(Handle* handle) { delete handle; }

const char* hmb_swap(Handle* handle, const float* data, std::size_t count) {
    return guarded([&] { handle->overlay.swap(handle->engine, data, count); });
}

const char* hmb_forward(Handle* handle, const std::uint8_t* data, std::size_t count, float* out) {
    return guarded([&] { handle->engine.forward_sequence(data, count, out); });
}

const char* hmb_forward_read(Handle* handle, const std::uint8_t* data, std::size_t count,
                             float* out, const float* delta) {
    return guarded([&] { handle->engine.forward_sequence(data, count, out, delta); });
}

const char* hmb_step_read(Handle* handle, std::uint8_t token, std::size_t pos,
                          float* out, const float* delta) {
    return guarded([&] { handle->engine.forward_step(token, pos, out, delta); });
}

const char* hmb_step(Handle* handle, std::uint8_t token, std::size_t pos, float* out) {
    return guarded([&] { handle->engine.forward_step(token, pos, out); });
}
}
