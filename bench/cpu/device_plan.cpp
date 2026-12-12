#include "device_plan.h"
#include "kernel.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <limits>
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
        for (int i = 0; i < CPU_SETSIZE; ++i) {
            if (!CPU_ISSET(i, &allowed)) continue;
            const auto id = std::to_string(i);
            cpu.affinity += id + ",";
            const auto siblings = line("/sys/devices/system/cpu/cpu" + id +
                                       "/topology/thread_siblings_list");
            cores.insert(siblings.empty() ? "cpu" + id : siblings);
        }
        cpu.physical = std::max(1, static_cast<int>(cores.size()));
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
    const auto key = cpu.affinity + "/" + std::to_string(cpu.workers) + "/" +
        std::to_string(cpu.avx512) + "/" + std::to_string(int(request)) + "/" + workload;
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
        std::vector<double> times;
    };
    const auto primary = select_backend(request).backend;
    std::vector<Trial> trials;
    for (auto backend : {ExecBackend::AVX512, ExecBackend::AVX2, ExecBackend::NEON, ExecBackend::Scalar}) {
        if (backend != request && request != ExecBackend::Auto) continue;
        if (!backend_available(backend) || (backend == ExecBackend::AVX512 && !cpu.avx512)) continue;
        for (int threads : candidates(cpu.workers))
            for (bool prefill : {true, false})
                trials.push_back({{threads, backend}, prefill, {}});
    }

    DevicePlan result;
    result.prefill = result.decode = {1, primary};
    // Warm each OpenMP team outside the measurement. Repeatedly shrinking
    // and regrowing it inside timed intervals penalizes the wider teams.
    using Milliseconds = std::chrono::milliseconds;
    const auto deadline = start + Milliseconds(1550);
    auto measure = [&](Trial& t, Milliseconds duration) {
        const auto begin = Clock::now();
        if (begin >= deadline) return;
        const auto end = std::min(deadline, begin + duration);
        do {
            probe(t.choice, t.prefill);
            ++result.probes;
        } while (Clock::now() < std::min(deadline, begin + duration / 4));
        for (int i = 0; i < 101; ++i) {
            const auto t0 = Clock::now();
            if (t0 >= deadline) break;
            probe(t.choice, t.prefill);
            t.times.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            ++result.probes;
            if (Clock::now() >= end) break;
        }
        std::sort(t.times.begin(), t.times.end());
    };
    if (trials.size() > 2) {
        const auto slice = Milliseconds(std::min<std::size_t>(85, 1000 / trials.size()));
        for (auto& t : trials) measure(t, slice);

        // Wall-time samples can include scheduler stalls. The lower quartile
        // estimates uncontended latency without trusting a single best sample.
        // For very short series there is too little evidence to discard half.
        auto latency = [](const Trial* trial) {
            const auto n = trial->times.size();
            return trial->times[n < 8 ? n / 2 : n / 4];
        };
        auto faster = [&](const Trial* a, const Trial* b) { return latency(a) < latency(b); };
        for (bool prefill : {false, true}) {
            std::vector<Trial*> ranked;
            for (auto& t : trials) {
                if (t.prefill == prefill && !t.times.empty()) ranked.push_back(&t);
            }
            if (ranked.empty()) continue;
            std::stable_sort(ranked.begin(), ranked.end(), faster);
            // Give both finalists two more separate intervals to recover
            // from transient contention before locking each workload.
            if (cpu.workers > 1 && ranked.size() > 1) {
                for (int i : {0, 1, 0, 1}) measure(*ranked[i], Milliseconds(55));
                std::stable_sort(ranked.begin(), ranked.end(), faster);
            }
            (prefill ? result.prefill : result.decode) = ranked.front()->choice;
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
