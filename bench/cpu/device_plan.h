#pragma once

#include "kernel.h"
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

constexpr std::uint64_t DEFAULT_RAM_CAP = 9'500'000'000ULL;  // decimal bytes

struct CpuLimits {
    int physical = 1;
    int workers = 1;
    std::string affinity;
    bool avx512 = false;
    int private_workers = 0; // distinct L2 groups if some cores share and others do not
};

CpuLimits detect_cpu();
std::vector<int> candidates(int workers);
bool resolve_avx512(ExecBackend request, bool available);

// Reserve the full live set, including temporary input buffers, before loading.
// Multiplication and addition must not wrap even for malformed dimensions.
class RamBudget {
public:
    void start(std::uint64_t user_limit);
    void reserve(std::initializer_list<std::uint64_t> factors);
    void check(std::uint64_t extra = 0) const;
    std::uint64_t cap() const { return cap_; }
    std::uint64_t reserved() const { return reserved_; }
    static std::uint64_t ceiling(std::uint64_t user, std::uint64_t rss, std::uint64_t available);

private:
    std::uint64_t cap_ = 0, initial_rss_ = 0, reserved_ = 0;
};

struct Choice {
    int threads = 1;
    ExecBackend backend = ExecBackend::Scalar;
};

struct DevicePlan {
    Choice decode, prefill;
    double seconds = 0;
    bool cached = false;
    int probes = 0;
};

// The probe must use engine scratch only and leave the session's KV state intact.
DevicePlan tune(const CpuLimits& cpu, ExecBackend request, const std::string& workload,
                const std::function<void(Choice, bool prefill)>& probe);
