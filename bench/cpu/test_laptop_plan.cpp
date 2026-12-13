// Exercise the policy without requiring a particular vector ISA or model.
#include "device_plan.h"
#include <cassert>
#include <chrono>
#include <thread>
#ifdef __linux__
#include <sched.h>
#endif

bool cpu_has_avx512_vpopcntdq() { return true; }
bool backend_available(ExecBackend b) { return b != ExecBackend::NEON; }
KernelSet select_backend(ExecBackend b) {
    return {b == ExecBackend::Auto ? ExecBackend::AVX512 : b, nullptr, nullptr};
}

int main(int argc, char** argv) {
    assert(argc == 2);
    const std::string scenario = argv[1];
    const bool automatic = scenario == "split";
    const CpuLimits cpu{4, 4, "mixed", true, 3};
    const auto request = automatic ? ExecBackend::Auto : ExecBackend::AVX2;
    const auto owner = std::this_thread::get_id();
#ifdef __linux__
    cpu_set_t before, after;
    assert(!sched_getaffinity(0, sizeof(before), &before));
#endif
    int short_team = 0, scalar_full = 0, calls = 0;
    bool last_prefill = false, warm_pair = false;
    auto probe = [&](Choice c, bool prefill) {
        const bool caller = std::this_thread::get_id() == owner;
        const bool avx2 = c.backend == ExecBackend::AVX2;
        assert(automatic || avx2);
        ++calls;
        warm_pair = last_prefill && caller && !prefill && c.threads == 1 &&
                    c.backend == ExecBackend::AVX512;
        last_prefill = caller && prefill && avx2 && c.threads == 4;
        int us = 3500;
        if (!prefill && c.threads == 1 && (automatic ? c.backend == ExecBackend::AVX512 : avx2))
            us = 500;
        if (prefill && c.backend == ExecBackend::Scalar && c.threads == 4) ++scalar_full;
        if (prefill && avx2 && c.threads == 4) us = automatic ? 600 : 1700;
        if (prefill && avx2 && c.threads == 3 && !automatic) {
            // One warmup and a fast triplet per placement, then saturation.
            // The unpinned fallback has only one placement.
            if (++short_team <= (caller ? 4 : 8) || scenario == "sustained") us = 500;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(us));
    };
    const auto plan = laptop::tune(cpu, request, scenario, probe);
    assert(plan.probes == calls && !plan.cached);
    assert(plan.prefill.backend == ExecBackend::AVX2);
    assert(plan.prefill.threads == (scenario == "sustained" ? 3 : 4));
    assert(plan.decode.threads == 1);
    if (automatic) {
        assert(plan.decode.backend == ExecBackend::AVX512);
        assert(scalar_full == 8 && warm_pair);
    }
    const auto hit = laptop::tune(cpu, request, scenario, probe);
    assert(hit.cached && hit.probes == 0 && calls == plan.probes);
#ifdef __linux__
    assert(!sched_getaffinity(0, sizeof(after), &after));
    assert(CPU_EQUAL(&before, &after));
#endif
}
