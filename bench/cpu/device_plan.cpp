#include "device_plan.h"
#include "kernel.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <future>
#include <limits>
#include <map>
#include <mutex>
#include "native_platform.h"
#include <set>
#include <sstream>
#include <stdexcept>
#ifdef __linux__
#include <sched.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <mach/mach.h>
#endif

namespace {
using Bytes = std::uint64_t;
constexpr Bytes unlimited = std::numeric_limits<Bytes>::max();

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

// The mount may expose the host hierarchy or only this container's subtree.
std::vector<std::string> groups() {
    std::vector<std::string> paths;
#ifdef __linux__
    const std::string mount = "/sys/fs/cgroup";
    std::ifstream f("/proc/self/cgroup");
    std::string s;
    while (std::getline(f, s)) {
        if (s.rfind("0::/", 0) != 0 || s.find("..") != std::string::npos) continue;
        s.erase(0, 3);
        while (s.size() > 1) {
            paths.push_back(mount + s);
            s.resize(s.find_last_of('/'));
        }
        break;
    }
    paths.push_back(mount);
#endif
    return paths;
}

Bytes rss_bytes() {
#ifdef _WIN32
    return working_set_bytes(false);
#else
#ifdef __linux__
    std::ifstream status("/proc/self/statm");
    Bytes total, resident;
    if (status >> total >> resident) return resident * sysconf(_SC_PAGESIZE);
#elif defined(__APPLE__)
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS)
        return info.resident_size;
#endif
    rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru)) throw std::runtime_error("Unable to determine RSS");
#ifdef __APPLE__
    return ru.ru_maxrss;
#else
    return ru.ru_maxrss * 1024ULL;
#endif
#endif
}

Bytes headroom() {
    Bytes available = unlimited;
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) available = status.ullAvailPhys;
#elif defined(__linux__)
    std::ifstream info("/proc/meminfo");
    std::string key;
    Bytes kib;
    while (info >> key >> kib) {
        if (key == "MemAvailable:") {
            available = kib * 1024;
            break;
        }
        info.ignore(256, '\n');
    }
#endif
#ifdef _SC_AVPHYS_PAGES
    if (available == unlimited) {
        const long pages = sysconf(_SC_AVPHYS_PAGES);
        if (pages >= 0) available = Bytes(pages) * sysconf(_SC_PAGESIZE);
    }
#endif
    for (const auto& dir : groups()) {
        Bytes limit, used;
        if (std::ifstream(dir + "/memory.max") >> limit) {
            if (!(std::ifstream(dir + "/memory.current") >> used)) return 0;
            available = std::min(available, used < limit ? limit - used : 0);
        }
    }
    return available;
}

[[noreturn]] void refuse() {
    throw std::runtime_error("RAM cap exceeded: refused before allocation or execution");
}
} // namespace

CpuLimits detect_cpu() {
    CpuLimits cpu;
    cpu.avx512 = cpu_has_avx512_vpopcntdq();
    cpu.physical = std::max(1, omp_get_num_procs());
#ifdef _WIN32
    // On laptops a single process mask covers all eligible logical CPUs.
    // Count SMT siblings only once, including for a restricted process.
    DWORD_PTR allowed = 0, system = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system) && allowed) {
        int logical = 0;
        for (auto bits = allowed; bits; bits &= bits - 1) ++logical;
        cpu.affinity = std::to_string(allowed);
        cpu.physical = logical;
        DWORD bytes = 0;
        GetLogicalProcessorInformation(nullptr, &bytes);
        if (bytes) {
            std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> entries(bytes / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
            if (GetLogicalProcessorInformation(entries.data(), &bytes)) {
                int cores = 0;
                for (const auto& info : entries)
                    if (info.Relationship == RelationProcessorCore && (info.ProcessorMask & allowed)) ++cores;
                if (cores) cpu.physical = cores;
            }
        }
    }
#elif defined(__APPLE__)
    int physical = 0;
    std::size_t size = sizeof(physical);
    if (sysctlbyname("hw.physicalcpu", &physical, &size, nullptr, 0) == 0 && physical > 0)
        cpu.physical = physical;
#elif defined(__linux__)
    cpu_set_t allowed;
    if (!sched_getaffinity(0, sizeof(allowed), &allowed)) {
        std::set<std::string> cores;
        std::map<std::string, int> l2;
        bool complete = true;
        for (int i = 0; i < CPU_SETSIZE; ++i) {
            if (!CPU_ISSET(i, &allowed)) continue;
            const auto id = std::to_string(i);
            cpu.affinity += id + ",";
            const auto siblings = line("/sys/devices/system/cpu/cpu" + id +
                                       "/topology/thread_siblings_list");
            if (!cores.insert(siblings.empty() ? "cpu" + id : siblings).second) continue;
            const auto cache = "/sys/devices/system/cpu/cpu" + id + "/cache/index2/";
            const auto group = line(cache + "shared_cpu_list");
            complete &= !group.empty() && line(cache + "level") == "2";
            ++l2[group];
        }
        cpu.physical = std::max(1, static_cast<int>(cores.size()));
        // Include one worker per L2 on asymmetric topologies. Shared
        // caches can limit scaling, but are not a hard worker limit.
        if (complete && l2.size() > 1 && std::any_of(l2.begin(), l2.end(),
                [&](const auto& entry) { return entry.second != l2.begin()->second; }))
            cpu.private_workers = static_cast<int>(l2.size());
    }
#endif
    cpu.workers = std::min({cpu.physical, omp_get_max_threads(), omp_get_thread_limit()});
    if (omp_in_parallel()) cpu.workers = 1;
    for (const auto& dir : groups()) {
        Bytes quota, period;
        if (std::ifstream(dir + "/cpu.max") >> quota >> period && period)
            cpu.workers = std::max<Bytes>(1, std::min<Bytes>(cpu.workers, quota / period));
    }
    return cpu;
}

std::vector<int> candidates(int workers) {
    // Small machines are cheap to sweep exhaustively. In particular, 3 can
    // beat 2 and 4 when only one of four logical CPUs shares a core.
    std::vector<int> counts;
    if (workers <= 4) {
        for (int n = 1; n <= workers; ++n) counts.push_back(n);
        return counts;
    }
    for (int n = 1; n < workers; n *= 2) {
        counts.push_back(n);
        if (n > workers / 2) break;
    }
    counts.push_back(workers);
    return counts;
}

bool resolve_avx512(ExecBackend request, bool available) {
    if (request == ExecBackend::AVX512 && !available)
        throw std::runtime_error("Requested AVX-512 backend unavailable on this CPU/OS or build");
    return (request == ExecBackend::Auto || request == ExecBackend::AVX512) && available;
}

Bytes RamBudget::ceiling(Bytes user, Bytes rss, Bytes available) {
    const Bytes cap = std::min(DEFAULT_RAM_CAP, user);
    // Clamp before arithmetic, including the unknown/unlimited case.
    const Bytes room = std::min(available, 2 * DEFAULT_RAM_CAP);
    return std::min(cap, std::min(rss, cap) + room * 3 / 4);
}

void RamBudget::start(Bytes limit) {
    initial_rss_ = rss_bytes();
    reserved_ = 0;
    cap_ = ceiling(limit, initial_rss_, headroom());
    if (initial_rss_ >= cap_) refuse();
}

void RamBudget::reserve(std::initializer_list<Bytes> factors) {
    const Bytes left = cap_ - initial_rss_ - reserved_;
    Bytes size = 1;
    for (Bytes n : factors) {
        if (n && size > left / n) refuse();
        size *= n;
    }
    if (size > left) refuse();
    reserved_ += size;
}

void RamBudget::check(Bytes extra) const {
    const Bytes rss = rss_bytes();
    const Bytes limit = ceiling(cap_, rss, headroom());
    if (rss >= limit || extra > limit - rss) refuse();
}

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

    struct Trial {
        Choice choice;
        bool prefill;
        std::vector<double> times, spread;
        int visits = 0;

        // Screen on the median of a warmed triplet. With more samples
        // estimate uncontended latency without trusting a single minimum.
        double estimate(const std::vector<double>& v) const {
            if (v.empty()) return 0;
            if (v.size() < 6) return v[v.size() / 2];
            // Short projection chunks are especially sensitive to stalls.
            // Require at least two fast samples even for the lower decile.
            return v[std::max<std::size_t>(1, v.size() / (prefill ? 10 : 5))];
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
        for (int threads : counts)
            for (bool prefill : {true, false})
                trials.push_back({{threads, backend}, prefill, {}, {}});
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
        for (int i = 0; i < 3; ++i) {
            const auto begin = Clock::now();
            if (begin >= deadline) break;
            probe(t.choice, t.prefill);
            times.push_back(std::chrono::duration<double>(Clock::now() - begin).count());
            ++result.probes;
        }
        std::sort(times.begin(), times.end());
    };
    [[maybe_unused]] const auto cpus = probe_cpus(cpu);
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
                if (pass == 2 || (!prefill && pass == 0)) {
                    auto* leader = *std::min_element(group.begin(), group.end(), faster);
                    const double cutoff = cost(leader) * (!prefill && pass == 2 ? 1.08 : 1.25);
                    group.erase(std::remove_if(group.begin(), group.end(),
                        [&](const Trial* t) { return cost(t) > cutoff; }), group.end());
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
        // End with the selected cached step on the calling team, so the
        // last probe warms the chosen decode path.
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
