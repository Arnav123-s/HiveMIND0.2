// Baseline ISA only. No optional instructions until OS and CPU agree.
#include "hm_cpu.h"
#include <cstdlib>
#include <string_view>
#ifdef _WIN32
#include <windows.h>
#endif

#if defined(_MSC_VER) && defined(_M_X64)
#include "msvc_cpu.h"
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#elif defined(__arm__) || defined(__aarch64__)
#if defined(__linux__)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#endif

namespace {
struct Features {
    bool avx512 = false, avx2 = false, neon = false;
};

Features probe() {
    Features caps;
#if defined(_MSC_VER) && defined(_M_X64)
    caps.avx512 = hm_msvc::avx512_available();
    caps.avx2 = hm_msvc::avx2_available();
#elif defined(__x86_64__) || defined(__i386__)
    unsigned a,b,c,d;
    if (!__get_cpuid(1,&a,&b,&c,&d) || !(c & bit_AVX) || !(c & bit_OSXSAVE))
        return caps;
    // XGETBV itself faults if OSXSAVE isn't enabled. XCR0 high bits
    // are irrelevant here, even on systems with extended vector state.
    unsigned xcr0, high;
    __asm__ volatile("xgetbv" : "=a"(xcr0), "=d"(high) : "c"(0));
    if (!__get_cpuid_count(7,0,&a,&b,&c,&d)) return caps;
    caps.avx512 = (xcr0 & 0xe6) == 0xe6 && (b & bit_AVX512F) && (c & (1u<<14));
    caps.avx2 = (xcr0 & 0x6) == 0x6 && (b & bit_AVX2);
#elif defined(__linux__) && defined(__aarch64__) && defined(HWCAP_ASIMD)
    caps.neon = getauxval(AT_HWCAP) & HWCAP_ASIMD;
#elif defined(__linux__) && defined(__arm__) && defined(HWCAP_NEON)
    caps.neon = getauxval(AT_HWCAP) & HWCAP_NEON;
#elif defined(__APPLE__) && (defined(__arm__) || defined(__aarch64__))
    int supported = 0;
    size_t size = sizeof(supported);
    caps.neon = sysctlbyname("hw.optional.neon", &supported, &size, nullptr, 0) == 0
                && size == sizeof(supported) && supported != 0;
#endif
    return caps;
}
} // namespace

extern "C" int hm_resolve_backend(int backend) {
    if (backend < HM_AUTO || backend > HM_NEON) return -1;
    if (backend == HM_SCALAR) return HM_SCALAR;
    static const Features hardware = probe();
    Features caps = hardware;
#ifdef _WIN32
    // Python and this DLL may use separate C runtime environments. Read the
    // process value so changes made after loading the DLL are visible.
    char mask[32768];
    const auto length = GetEnvironmentVariableA("HM_CPU_DISABLE", mask, sizeof(mask));
    if (length && length < sizeof(mask)) {
#else
    if (const char* mask = std::getenv("HM_CPU_DISABLE")) {
#endif
        std::string_view list(mask);
        while (!list.empty()) {
            auto comma = list.find(',');
            auto name = list.substr(0,comma);
            if (name == "avx512") caps.avx512 = false;
            if (name == "avx2") caps.avx2 = false;
            if (name == "neon") caps.neon = false;
            if (comma == list.npos) break;
            list.remove_prefix(comma+1);
        }
    }
    if (caps.avx512 && (backend == HM_AUTO || backend == HM_AVX512)) return HM_AVX512;
    if (caps.avx2 && (backend == HM_AUTO || backend == HM_AVX2)) return HM_AVX2;
    if (caps.neon && (backend == HM_AUTO || backend == HM_NEON)) return HM_NEON;
    return backend == HM_AUTO ? HM_SCALAR : -2;
}

extern "C" int hm_has_avx512(void) {
    return hm_resolve_backend(HM_AVX512) == HM_AVX512;
}
