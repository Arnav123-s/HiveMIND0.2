#include "device_plan.h"
#include "kernel.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <limits>
#include <mutex>
#include <map>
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
        // With asymmetric sharing, even static tiles wait on the slowest
        // sibling pair at every projection. Try one worker per L2 first.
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
    const int limit = cpu.private_workers ? std::min(cpu.workers, cpu.private_workers) : cpu.workers;
    const auto key = std::to_string(limit) + "/" + cpu.affinity + "/" + std::to_string(cpu.workers) + "/" +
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
        for (int threads : candidates(limit))
            for (bool prefill : {true, false})
                trials.push_back({{threads, backend}, prefill, {}});
    }

    DevicePlan result;
    result.prefill = result.decode = {1, primary};
    // Compare elapsed time for complete intervals, including scheduler and
    // barrier costs. A lower quartile of individual probes overvalues teams
    // which are occasionally fast but stall on sustained work.
    using Milliseconds = std::chrono::milliseconds;
    const auto deadline = start + Milliseconds(1500);
    auto measure = [&](Trial& t, Milliseconds duration) {
        if (Clock::now() >= deadline) return;
        probe(t.choice, t.prefill); // admit/warm each OpenMP team off the clock
        ++result.probes;
        const auto begin = Clock::now();
        const auto end = std::min(deadline, begin + duration);
        if (begin >= end) return;
        int count = 0;
        do {
            probe(t.choice, t.prefill);
            ++count;
        } while (Clock::now() < end);
        result.probes += count;
        t.times.push_back(std::chrono::duration<double>(Clock::now() - begin).count() / count);
        std::sort(t.times.begin(), t.times.end());
    };
    if (trials.size() > 2) {
        const auto slice = Milliseconds(std::min<std::size_t>(60, 660 / trials.size()));
        for (auto& t : trials) measure(t, slice);
        const auto faster = [](const Trial* a, const Trial* b) {
            return a->times[a->times.size()/2] < b->times[b->times.size()/2];
        };
        for (bool prefill : {false, true}) {
            std::vector<Trial*> ranked;
            for (auto& t : trials)
                if (t.prefill == prefill && !t.times.empty()) ranked.push_back(&t);
            if (ranked.empty()) continue;
            std::stable_sort(ranked.begin(), ranked.end(), faster);
            if (ranked.size() > 1) {
                // Recheck the leaders in reverse order to smooth out startup
                // transients. Compare medians from complete intervals only.
                ranked.resize(std::min<std::size_t>(3, ranked.size()));
                for (int pass = 0; pass < 2; ++pass)
                    for (auto it = ranked.rbegin(); it != ranked.rend(); ++it)
                        measure(**it, Milliseconds(40));
                std::stable_sort(ranked.begin(), ranked.end(), faster);
                // Prefer a smaller team for essentially tied timings.
                const auto& best = ranked.front()->times;
                const auto limit_s = best[best.size()/2] * 1.03;
                for (auto& candidate : ranked) {
                    const auto& v = candidate->times;
                    if (v.size() == 3 && v[1] <= limit_s &&
                        candidate->choice.threads < ranked.front()->choice.threads)
                        std::swap(candidate, ranked.front());
                }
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
