#include "device_plan.h"
#include "kernel.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include "native_platform.h"
#include <set>
#include <stdexcept>
#ifdef __linux__
#include <sched.h>
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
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

#ifdef __linux__
// A process-wide ISA result can be stale on a heterogeneous mask. Inspect
// each permitted CPU on the calling thread and restore its original mask.
bool mask_has_avx512(const cpu_set_t& allowed) {
    if (!CPU_COUNT(&allowed)) return false;
    bool supported = true;
    bool bound = false;
    for (int i = 0; supported && i < CPU_SETSIZE; ++i) {
        if (!CPU_ISSET(i, &allowed)) continue;
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(i, &one);
        if (sched_setaffinity(0, sizeof(one), &one)) {
            supported = false;
            break;
        }
        bound = true;
        supported = cpu_has_avx512_vpopcntdq();
#if defined(__x86_64__) || defined(__i386__)
        // GCC/Clang cache __builtin_cpu_supports. Also query leaf 7 on
        // the pinned processor for AVX512F and AVX512_VPOPCNTDQ.
        unsigned eax, ebx, ecx, edx;
        supported = supported && __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)
                    && (ebx & (1u << 16)) && (ecx & (1u << 14));
#endif
    }
    if (bound && sched_setaffinity(0, sizeof(allowed), &allowed))
        throw std::runtime_error("Unable to restore CPU affinity after ISA probe");
    return supported;
}
#endif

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
        for (const char* name : {"/memory.max", "/memory.high"}) {
            if (!(std::ifstream(dir + name) >> limit)) continue;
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
    if (sched_getaffinity(0, sizeof(allowed), &allowed)) {
        cpu.avx512 = false;
    } else {
        cpu.avx512 = cpu.avx512 && mask_has_avx512(allowed);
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
    // Historical process-level ceiling for W13 clients. Native admission
    // below also enforces the smaller model RSS cap at every phase.
    constexpr Bytes process_limit = 9'500'000'000ULL;
    const Bytes cap = std::min(process_limit, user);
    const Bytes room = std::min(available, 2 * process_limit);
    return std::min(cap, std::min(rss, cap) + room * 3 / 4);
}

void RamBudget::start(Bytes limit) {
    initial_rss_ = rss_bytes();
    reserved_ = 0;
    cap_ = std::min(limit, DEFAULT_RAM_CAP);
    if (initial_rss_ >= cap_) refuse();
}

void RamBudget::reserve(std::initializer_list<Bytes> factors) {
    const Bytes left = cap_ - initial_rss_ - reserved_;
    Bytes size = 1;
    for (Bytes n : factors) {
        if (n && size > left / n) refuse();
        size *= n;
    }
    if (size >= left) refuse();
    check(size);
    reserved_ += size;
}

void RamBudget::check(Bytes extra) const {
    const Bytes rss = rss_bytes();
    // Charge outstanding reservations exactly once, including refaults.
    const Bytes resident = rss > initial_rss_ ? rss - initial_rss_ : 0;
    const Bytes pending = reserved_ - std::min(resident, reserved_);
    if (rss >= cap_ || pending >= cap_ - rss || extra >= cap_ - rss - pending) refuse();
    const Bytes available = std::min(headroom(), 2 * cap_);
    if (4 * (pending + extra) > 3 * available) refuse();
}

namespace v1 {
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
    // The v1 auto policy shortlists only a serial and a full-team trial.
    // For an explicit ISA the engine validates availability before probing.
    const auto backend = resolve_avx512(request, cpu.avx512) ? ExecBackend::AVX512
                       : request == ExecBackend::Auto ? ExecBackend::Scalar : request;
    const int workers = std::min(4, cpu.workers);
    std::vector<Trial> trials;
    for (bool prefill : {true, false}) {
        trials.push_back({{1, backend}, prefill, {}});
        if (workers > 1) trials.push_back({{workers, backend}, prefill, {}});
    }
    DevicePlan result;
    using Milliseconds = std::chrono::milliseconds;
    const auto deadline = start + Milliseconds(1550);
    auto measure = [&](Trial& trial, int ms) {
        const auto begin = Clock::now();
        int n = 0;
        while (Clock::now() - begin < Milliseconds(ms)) {
            if (Clock::now() >= deadline) return;
            probe(trial.choice, trial.prefill);
            ++result.probes;
            ++n;
        }
        if (ms == 40) trial.times.push_back(n / std::chrono::duration<double>(Clock::now()-begin).count());
    };
    for (auto& trial : trials) measure(trial, 100);
    for (int round = 0; round < 3; ++round)
        for (auto& trial : trials) measure(trial, 40);
    for (bool prefill : {true, false}) {
        double best = 0;
        Choice choice{};
        for (auto& t : trials) {
            if (t.prefill != prefill) continue;
            if (Clock::now() >= deadline || t.times.size() != 3) {
                choice = {};
                break;
            }
            std::sort(t.times.begin(), t.times.end());
            if (t.times[2] - t.times[0] > .10 * t.times[1]) {
                choice = {};
                break;
            }
            if (t.times[1] > best) {
                best = t.times[1];
                choice = t.choice;
            }
        }
        (prefill ? result.prefill : result.decode) = choice;
    }
    result.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    {
        std::lock_guard<std::mutex> lock(mutex);
        last_key = key;
        last = result;
    }
    return result;
}
}  // namespace v1
