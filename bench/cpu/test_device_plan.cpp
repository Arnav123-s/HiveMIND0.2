// Native API invariants. No model or privileged cgroup writes required.
#include "engine.h"
#include "engine_math.h"
#include <cassert>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>
#ifdef __linux__
#include <sched.h>
#endif

template<class F>
static void refused(F call, const std::string& expected) {
    try {
        call();
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()).find(expected) == std::string::npos) throw;
        return;
    }
    throw std::logic_error("Unexpected admission: " + expected);
}

static void check_portable_libm() {
    // These ordinary binary fractions round differently on MinGW and the
    // glibc 2.41 reference. Check the shim on every host without model data.
    namespace math = engine_math::portable;
    float s, c;
    math::sincos(47.0f/1024, s, c);
    assert(s == 0x1.77de36p-5f);
    math::sincos(27.0f/32, s, c);
    assert(c == 0x1.544f12p-1f);
    math::sincos(511.0f, s, c);
    assert(s == 0x1.c37768p-1f && c == -0x1.e2ffcap-2f);
    assert(math::exp(-103.0f/1024) == 0x1.cf0162p-1f);
    assert(math::exp(-0x1.f8cbb2p+5f) == 0x1.f45326p-92f);
    assert(math::exp(0) == 1 && math::exp(-104) == 0);
    assert(math::erff(-1.0f/1024) == -0x1.20dd6ep-10f);
}

int main() {
    check_portable_libm();
    assert(!resolve_avx512(ExecBackend::Auto, false));
    assert(resolve_avx512(ExecBackend::Auto, true));
    assert(!resolve_avx512(ExecBackend::Scalar, true));
    refused([] { resolve_avx512(ExecBackend::AVX512, false); }, "unavailable");
    assert(candidates(1) == std::vector<int>{1});
    assert(candidates(4) == std::vector<int>({1, 2, 3, 4}));
    assert(candidates(6) == std::vector<int>({1, 2, 4, 6}));
    assert(candidates(8) == std::vector<int>({1, 2, 4, 8}));

    // Reproduce a slower all-threads decode without assuming how this host scales.
    CpuLimits cpu{2, 2, "0,1", false};
    auto sample = [](Choice c, bool prefill) {
        assert(c.backend != ExecBackend::AVX512);
        const int best = prefill ? 2 : 1;
        std::this_thread::sleep_for(std::chrono::milliseconds(c.threads == best ? 1 : 6));
    };
    auto cold = tune(cpu, ExecBackend::Auto, "model", sample);
    assert(cold.decode.threads == 1 && cold.prefill.threads == 2);
    assert(cold.probes > 0 && !cold.cached && cold.seconds < 2);
    auto hit = tune(cpu, ExecBackend::Auto, "model", sample);
    assert(hit.cached && !hit.probes && hit.prefill.threads == 2);
    assert(!tune(cpu, ExecBackend::Auto, "new-model", sample).cached);
    cpu.workers = 1;
    auto changed = tune(cpu, ExecBackend::Auto, "new-model", sample);
    assert(!changed.cached && changed.prefill.threads == 1);
    cpu.affinity = "2";
    assert(!tune(cpu, ExecBackend::Auto, "new-model", sample).cached);

    CpuLimits uneven{4, 4, "0,1,2,4", false, 3};
    // Shared L2 is a hint. All four workers can win prefill even if
    // decode peaks at three. A single stalled first measurement must
    // not knock the winner out of contention before confirmation.
#ifdef __linux__
    cpu_set_t original, current;
    assert(!sched_getaffinity(0, sizeof(original), &original));
#endif
    int probes[2][5]{};
    auto shared = tune(uneven, ExecBackend::Scalar, "shared", [&](Choice c, bool prefill) {
        assert(c.threads <= 4 && c.backend == ExecBackend::Scalar);
        const int index = ++probes[prefill][c.threads];
        const bool winner = c.threads == (prefill ? 4 : 3);
        const int ms = winner ? (index == 2 ? 70 : 1) : 4;
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    });
    assert(shared.prefill.threads == 4 && shared.decode.threads == 3);
#ifdef __linux__
    assert(!sched_getaffinity(0, sizeof(current), &current));
    assert(CPU_EQUAL(&original, &current));
#endif
    for (const auto& mode : probes)
        for (int n = 1; n <= 4; ++n) assert(mode[n] >= 4);

    // An entire early round may stall. Both placements of the best
    // prefill candidate start out slow, then consistently beat the rest.
    int visits = 0;
    auto delayed = tune(uneven, ExecBackend::Scalar, "delayed", [&](Choice c, bool prefill) {
        const bool contender = prefill && c.threads == 3;
        const int ms = contender ? (++visits <= 8 ? 8 : 1) : 4;
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    });
    assert(delayed.prefill.threads == 3 && delayed.seconds < 2);

    // A vector-free two-core process still needs independent thread tuning.
    auto scalar = tune({2, 2, "0,2", false}, ExecBackend::Scalar, "scalar", [](Choice c, bool) {
        assert(c.backend == ExecBackend::Scalar);
        std::this_thread::sleep_for(std::chrono::milliseconds(c.threads == 2 ? 2 : 4));
    });
    assert(scalar.decode.threads == 2 && scalar.prefill.threads == 2);

    assert(RamBudget::ceiling(UINT64_MAX, 0, UINT64_MAX) == 9'500'000'000ULL);
    assert(RamBudget::ceiling(1000, 100, 200) == 250);
    assert(RamBudget::ceiling(1000, 999, UINT64_MAX) == 1000);
    assert(RamBudget::ceiling(1000, 100, 0) == 100);
    RamBudget b;
    refused([&] { b.start(1); }, "RAM cap");
    b.start(1'000'000'000);
    b.reserve({2, 300'000'000});
    refused([&] { b.reserve({400'000'000}); }, "RAM cap");
    refused([&] { b.reserve({2, UINT64_MAX}); }, "RAM cap");
    refused([&] { b.check(UINT64_MAX); }, "RAM cap");
    assert(b.reserved() == 600'000'000);
    NativeWorkspace arena;
    NativeWorkspace::Slice<float> a, second;
    arena.reset();
    refused([&] { arena.place(a, {SIZE_MAX, 4}); }, "RAM cap");
    refused([&] { arena.place(a, {NativeWorkspace::payload_limit / sizeof(float) + 1}); }, "RAM cap");
    auto plan = [&] {
        arena.place(a, {5, 10});
        arena.place(second, {5000});
    };
    plan();
    arena.allocate();
    plan();
    assert(arena.aligned() && NativeWorkspace::alignment == (512ull << 20));
#ifdef _WIN32
    SYSTEM_INFO system{};
    GetSystemInfo(&system);
    const auto page = system.dwPageSize;
#else
    const auto page = sysconf(_SC_PAGESIZE);
#endif
    assert(reinterpret_cast<std::uintptr_t>(second.data()) % page == 0);
    assert(a.end() <= second.begin() && second[4999] == 0);
    refused([&] { arena.place(second, {1}); }, "RAM cap");

    BinaryTransformerEngine engine;
    EngineConfig cfg;
    cfg.layers = SIZE_MAX;
    refused([&] { engine.load("missing", "Makefile", "missing", cfg); }, "RAM cap");
    cfg.layers = 12;
    cfg.ctx = SIZE_MAX;
    refused([&] { engine.load("missing", "Makefile", "missing", cfg); }, "RAM cap");
    std::cout << "PASS: device policy, slow multi-thread decode, cache and RAM admission\n";
}
