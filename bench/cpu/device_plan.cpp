#include "device_plan.h"
#include "kernel.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <future>
#include <limits>
#include <map>
#include <mutex>
#include <omp.h>
#include <set>
#include <sstream>
#include <stdexcept>
#include <sys/resource.h>
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#endif

namespace {
using Bytes = std::uint64_t;
constexpr Bytes unlimited = std::numeric_limits<Bytes>::max();

std::string line(const std::string& path) {
    std::ifstream f(path);
    std::string value;
    std::getline(f, value);
    return value;
}

// Group permitted CPUs by L2. Only vary placement when all logical
// CPUs correspond to eligible workers, and L2 sharing is asymmetric.
std::vector<int> probe_cpus(const CpuLimits& cpu) {
    std::vector<int> cpus;
#ifdef __linux__
    cpu_set_t allowed;
    if (!cpu.private_workers || cpu.physical != cpu.workers ||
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
#ifdef __linux__
    std::ifstream status("/proc/self/statm");
    Bytes total, resident;
    if (status >> total >> resident) return resident * sysconf(_SC_PAGESIZE);
#endif
    rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru)) throw std::runtime_error("Unable to determine RSS");
#ifdef __APPLE__
    return ru.ru_maxrss;
#else
    return ru.ru_maxrss * 1024ULL;
#endif
}

Bytes headroom() {
    Bytes available = unlimited;
#ifdef __linux__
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
#ifdef __linux__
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
        static double estimate(const std::vector<double>& v) {
            if (v.empty()) return 0;
            return v[v.size() < 6 ? v.size() / 2 : v.size() / 5];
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
        if (threads > 1 && threads < int(cpus.size()) && Clock::now() < deadline) {
            // Rotate decode placements. For sustained prefill, require a
            // team to be competitive even when two workers share a cache.
            // A temporary thread keeps the calling team's affinity intact.
            const int visit = t.visits++;
            const bool spread = t.prefill && visit % 2;
            const int n = static_cast<int>(cpus.size());
            const int offset = t.prefill ? (spread ? n - threads : 0) : visit;
            std::async(std::launch::async, [&] {
                cpu_set_t mask;
                CPU_ZERO(&mask);
                for (int j = 0; j < threads; ++j) {
                    const int pos = t.prefill ? j : j * n / threads;
                    CPU_SET(cpus[(offset + pos) % n], &mask);
                }
                const bool pinned = !sched_setaffinity(0, sizeof(mask), &mask);
                measure(t, spread && pinned ? t.spread : t.times);
            }).get();
            return;
        }
#endif
        measure(t, t.times);
    };
    if (trials.size() > 2) {
        for (auto& t : trials) sample(t);
        const auto faster = [](const Trial* a, const Trial* b) {
            return a->latency() < b->latency();
        };
        std::vector<Trial*> leaders[2];
        for (auto& t : trials)
            if (!t.times.empty()) leaders[t.prefill].push_back(&t);
        for (auto& group : leaders) {
            std::stable_sort(group.begin(), group.end(), faster);
            if (group.size() > 4) group.resize(4);
        }
        // Revisit both modes in each round. Reverse the order to balance
        // clock drift. Do not spend the entire confirmation budget on decode.
        for (int pass = 0; pass < 10 && Clock::now() < deadline; ++pass) {
            for (auto& group : leaders) {
                if (group.size() < 2) continue;
                std::reverse(group.begin(), group.end());
                for (auto* t : group) sample(*t);
                // Recheck each prefill placement before pruning. A single
                // slow visit can otherwise eliminate a winning configuration.
                const bool mixed = cpu.private_workers > 0 && cpu.private_workers < cpu.workers;
                const int confirm = group.front()->prefill && mixed ? 2 : 0;
                if (pass == confirm) {
                    auto* leader = *std::min_element(group.begin(), group.end(), faster);
                    const double cutoff = leader->latency() * 1.25;
                    group.erase(std::remove_if(group.begin(), group.end(),
                        [=](const Trial* t) { return t->latency() > cutoff; }), group.end());
                }
            }
        }
        for (bool prefill : {false, true}) {
            const auto& group = leaders[prefill];
            if (group.empty()) continue;
            auto* best = *std::min_element(group.begin(), group.end(), faster);
            const double tie = best->latency() * (prefill ? 1.04 : 1.01);
            // Prefill also parallelizes attention and the output head,
            // which are absent from the projection-only probe.
            for (auto* t : group) {
                if (t->latency() > tie) continue;
                if (prefill ? t->choice.threads > best->choice.threads
                            : t->choice.threads < best->choice.threads)
                    best = t;
            }
            (prefill ? result.prefill : result.decode) = best->choice;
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
