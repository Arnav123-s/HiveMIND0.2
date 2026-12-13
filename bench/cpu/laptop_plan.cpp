// Multi-ISA laptop policy. Keep the placement and probe logic together.
#include "device_plan.h"
#include "native_platform.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <future>
#include <limits>
#include <map>
#include <mutex>
#ifdef __linux__
#include <sched.h>
#endif

namespace {
#ifdef __linux__
std::string line(const std::string& path) {
    std::ifstream f(path);
    std::string value;
    std::getline(f, value);
    return value;
}
#endif

// Only bind probes if every permitted CPU corresponds to an eligible
// worker. Group shared caches first for compact and spread placements.
std::vector<int> probe_cpus(const CpuLimits& cpu) {
    std::vector<int> cpus;
#ifdef __linux__
    cpu_set_t allowed;
    if (cpu.physical != cpu.workers ||
        sched_getaffinity(0, sizeof(allowed), &allowed) || CPU_COUNT(&allowed) != cpu.workers)
        return cpus;

    std::map<std::string, std::vector<int>> caches;
    for (int i = 0; i < CPU_SETSIZE; ++i) {
        if (!CPU_ISSET(i, &allowed)) continue;
        const auto group = line("/sys/devices/system/cpu/cpu" + std::to_string(i) +
                                "/cache/index2/shared_cpu_list");
        if (group.empty()) return {};
        caches[group].push_back(i);
    }
    for (bool shared : {true, false})
        for (const auto& [_, ids] : caches)
            if ((ids.size() > 1) == shared) cpus.insert(cpus.end(), ids.begin(), ids.end());
#else
    (void)cpu;
#endif
    return cpus;
}
}  // namespace

namespace laptop {
DevicePlan tune(const CpuLimits& cpu, ExecBackend request, const std::string& workload,
                const std::function<void(Choice, bool)>& probe) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    // One process-local entry. CPU and build are fixed for the lifetime of the
    // binary. Include the exact affinity, effective quota and model settings.
    static std::mutex mutex;
    static std::string last_key;
    static DevicePlan last;
    const auto key = std::to_string(cpu.private_workers) + "/" + cpu.affinity + "/" +
        std::to_string(cpu.workers) + "/" + std::to_string(cpu.avx512) + "/" +
        std::to_string(int(request)) + "/" + workload;
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (key == last_key) {
            auto result = last;
            result.cached = true;
            result.probes = 0;
            result.seconds = std::chrono::duration<double>(Clock::now() - start).count();
            return result;
        }
    }

    constexpr int samples_per_visit = 3;
    const bool mixed_four = cpu.workers == 4 && cpu.private_workers == 3;
    struct Trial {
        Choice choice;
        bool prefill;
        std::vector<double> times, spread;
        bool confirm_visits;
        int visits = 0;

        // Screen on the median of a warmed triplet. With more samples
        // estimate uncontended latency without trusting a single minimum.
        double estimate(const std::vector<double>& v) const {
            if (v.empty()) return 0;
            if (v.size() < 2 * samples_per_visit) return v[v.size() / 2];
            // Two fast chunks can belong to the same short-lived team.
            // For the shared-cache AVX2 finalists require evidence from
            // at least two visits to each placement (fourth order statistic).
            const std::size_t floor = confirm_visits ? samples_per_visit : 1;
            return v[std::max(floor, v.size() / (prefill ? 10 : 5))];
        }
        double latency() const {
            return std::max(estimate(times), estimate(spread));
        }
    };
    const auto primary = select_backend(request).backend;
    auto counts = candidates(cpu.workers);
    if (cpu.private_workers > 0 && cpu.private_workers < cpu.workers) {
        auto it = std::lower_bound(counts.begin(), counts.end(), cpu.private_workers);
        if (it == counts.end() || *it != cpu.private_workers) counts.insert(it, cpu.private_workers);
    }
    std::vector<Trial> trials;
    for (auto backend : {ExecBackend::AVX512, ExecBackend::AVX2, ExecBackend::NEON, ExecBackend::Scalar}) {
        if (backend != request && request != ExecBackend::Auto) continue;
        if (!backend_available(backend) || (backend == ExecBackend::AVX512 && !cpu.avx512)) continue;
        for (int threads : counts) {
            const bool finalist = mixed_four && backend == ExecBackend::AVX2 &&
                                  threads >= cpu.private_workers;
            for (bool prefill : {true, false})
                trials.push_back({{threads, backend}, prefill, {}, {}, prefill && finalist});
        }
    }

    DevicePlan result;
    result.prefill = result.decode = {1, primary};
    // A single deadline covers both modes, including team warmups. Screen
    // candidates before spending more time on close contenders.
    const auto deadline = start + std::chrono::milliseconds(1500);
    auto measure = [&](Trial& t, std::vector<double>& times) {
        if (Clock::now() >= deadline) return;
        probe(t.choice, t.prefill);  // exclude team creation and cold pages
        ++result.probes;
        for (int i = 0; i < samples_per_visit; ++i) {
            const auto begin = Clock::now();
            if (begin >= deadline) break;
            probe(t.choice, t.prefill);
            times.push_back(std::chrono::duration<double>(Clock::now() - begin).count());
            ++result.probes;
        }
        std::sort(times.begin(), times.end());
    };
    [[maybe_unused]] const auto cpus = probe_cpus(cpu);
    const bool joint = mixed_four && request == ExecBackend::Auto &&
                       backend_available(ExecBackend::AVX2);
    auto sample = [&](Trial& t) {
#ifdef __linux__
        const int threads = t.choice.threads;
        const int n = static_cast<int>(cpus.size());
        if (threads > 1 && (threads == n || (cpu.private_workers && threads < n)) &&
                Clock::now() < deadline) {
            // Rotate decode placements. For sustained prefill, require a
            // team to be competitive even when two workers share a cache.
            // A temporary thread keeps the calling team's affinity intact.
            const int visit = t.visits++;
            // There is only one full mask, but pinning its first two
            // workers to the shared L2 can skew short AVX2 projections.
            // Alternate that placement with the actual inference team.
            if (t.confirm_visits && threads == n && visit % 2) {
                measure(t, t.times);
                return;
            }
            const bool spread = t.prefill && threads < n && visit % 2;
            const int offset = t.prefill ? (spread ? n - threads : 0) : visit;
            std::async(std::launch::async, [&] {
                cpu_set_t mask;
                CPU_ZERO(&mask);
                for (int j = 0; j < threads; ++j) {
                    const int pos = t.prefill ? j : j * n / threads;
                    CPU_SET(cpus[(offset + pos) % n], &mask);
                }
                const bool pinned = !sched_setaffinity(0, sizeof(mask), &mask);
                if (pinned && t.prefill) {
                    // A short projection probe can finish before the scheduler
                    // spreads a new team. Use one worker per permitted CPU.
                    #pragma omp parallel num_threads(threads)
                    {
                        cpu_set_t one;
                        CPU_ZERO(&one);
                        CPU_SET(cpus[(offset + omp_get_thread_num()) % n], &one);
                        sched_setaffinity(0, sizeof(one), &one);
                    }
                }
                measure(t, spread && pinned ? t.spread : t.times);
            }).get();
            return;
        }
#endif
        measure(t, t.times);
    };
    if (trials.size() > 2) {
        for (auto& t : trials) sample(t);
        // On mixed caches a compact team can win a short projection
        // while losing the full sequence. Attention, GELU and the output
        // head also split across workers. Estimate that missing work with
        // one serial chunk, shared across ISAs so equal widths retain their
        // measured order. Only apply the estimate after observing scaling,
        // and bound the influence of a stalled serial measurement.
        double parallel_work = 0;
        if (cpu.private_workers > 0 && cpu.private_workers < cpu.workers) {
            double serial = std::numeric_limits<double>::max(), fastest = serial;
            for (const auto& t : trials) {
                if (!t.prefill || t.times.empty()) continue;
                if (t.choice.threads == 1) serial = std::min(serial, t.latency());
                fastest = std::min(fastest, t.latency());
            }
            if (serial < std::numeric_limits<double>::max() && serial > 1.25 * fastest)
                parallel_work = std::min(serial, 3 * fastest);
        }
        // Decode repeatedly streams weights and synchronizes small teams.
        // Require a clear measured gain before adding workers that share L2.
        const auto cost = [&](const Trial* t) {
            if (t->prefill) return t->latency() + parallel_work / t->choice.threads;
            const bool shared = cpu.private_workers && t->choice.threads > cpu.private_workers;
            return t->latency() * (shared ? 1.12 : 1.0);
        };
        const auto faster = [&](const Trial* a, const Trial* b) {
            return cost(a) < cost(b);
        };
        std::vector<Trial*> leaders[2];
        for (auto& t : trials)
            if (!t.times.empty()) leaders[t.prefill].push_back(&t);
        for (auto& group : leaders) {
            std::stable_sort(group.begin(), group.end(), faster);
            // One noisy triplet must not screen out an ISA's full prefill
            // team before it has had a chance to run on a fresh placement.
            if (group.size() > 4) {
                group.erase(std::remove_if(group.begin() + 4, group.end(), [&](const Trial* t) {
                    return !t->prefill || t->choice.threads != cpu.workers;
                }), group.end());
            }
        }
        // Revisit both modes in each round. Reverse the order to balance
        // clock drift. Do not spend the entire confirmation budget on decode.
        for (int pass = 0; pass < 10 && Clock::now() < deadline; ++pass) {
            for (bool prefill : {true, false}) {
                auto& group = leaders[prefill];
                if (group.size() < 2) continue;
                std::reverse(group.begin(), group.end());
                for (auto* t : group) sample(*t);
                // Two early visits can both stall even on a uniform mask.
                // Confirm prefill on four visits (twice per mixed placement).
                // After the broad decode screen, spend the remaining
                // startup budget only on genuinely close decode teams.
                const bool trim_fallback = joint && prefill && pass == 0;
                if (pass == 2 || (!prefill && pass == 0) || trim_fallback) {
                    auto* leader = *std::min_element(group.begin(), group.end(), faster);
                    // Avoid repeatedly running the scalar fallback when
                    // two warmed visits already show a twofold gap.
                    const double margin = !prefill && pass == 2 ? 1.08 : 1.25;
                    const double cutoff = cost(leader) * (trim_fallback ? 2.0 : margin);
                    group.erase(std::remove_if(group.begin(), group.end(),
                        [&](const Trial* t) {
                            return (!trim_fallback || t->choice.backend == ExecBackend::Scalar) &&
                                   cost(t) > cutoff;
                        }), group.end());
                }
            }
        }
        for (bool prefill : {false, true}) {
            const auto& group = leaders[prefill];
            if (group.empty()) continue;
            auto* best = *std::min_element(group.begin(), group.end(), faster);
            const auto* fastest = best;
            // Break close prefill ties within the winning ISA only.
            const double tie = cost(fastest) * (prefill ? 1.12 : 1.01);
            for (auto* t : group) {
                if (prefill && t->choice.backend != fastest->choice.backend) continue;
                if (cost(t) > tie) continue;
                if (prefill ? t->choice.threads > best->choice.threads
                            : t->choice.threads < best->choice.threads)
                    best = t;
            }
            (prefill ? result.prefill : result.decode) = best->choice;
        }
        // Warm both parts of a split plan on the caller. The screening
        // threads have gone away, and their last ISA need not have won.
        if (joint && result.prefill.backend == ExecBackend::AVX2 &&
                result.prefill.threads == cpu.workers && Clock::now() < deadline) {
            probe(result.prefill, true);
            ++result.probes;
        }
        if (Clock::now() < deadline) {
            probe(result.decode, false);
            ++result.probes;
        }
    }
    result.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    {
        std::lock_guard<std::mutex> lock(mutex);
        last_key = key;
        last = result;
    }
    return result;
}
}  // namespace laptop
