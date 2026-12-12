#pragma once

#include <cstdint>
#include <stdexcept>
#include <thread>

#ifdef _OPENMP
#include <omp.h>
#else
// A compiler without OpenMP executes the loops serially. Report the actual
// worker limit even when the host has many logical CPUs.
inline int omp_get_num_procs() { return static_cast<int>(std::thread::hardware_concurrency()); }
inline int omp_get_max_threads() { return 1; }
inline int omp_get_thread_limit() { return 1; }
inline int omp_get_thread_num() { return 0; }
inline int omp_in_parallel() { return 0; }
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>

inline std::uint64_t working_set_bytes(bool peak) {
    PROCESS_MEMORY_COUNTERS counters{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
        throw std::runtime_error("Unable to determine RSS");
    return peak ? counters.PeakWorkingSetSize : counters.WorkingSetSize;
}
#else
#include <sys/resource.h>
#include <unistd.h>
#endif
