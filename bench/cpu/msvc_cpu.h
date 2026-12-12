#pragma once

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#include <immintrin.h>

namespace hm_msvc {
// Compile this probe at the baseline ISA. CPUID alone does not guarantee
// that the OS can preserve YMM, opmask and the full ZMM register state.
struct Features {
    bool popcnt = false, avx2 = false, avx512 = false;

    Features() {
        int regs[4];
        __cpuid(regs, 0);
        const int last = regs[0];
        if (last < 1) return;
        __cpuid(regs, 1);
        popcnt = (regs[2] & (1 << 23)) != 0;
        constexpr int avx_osxsave = (1 << 28) | (1 << 27);
        if (last < 7 || (regs[2] & avx_osxsave) != avx_osxsave) return;
        const auto xcr0 = _xgetbv(0);
        __cpuidex(regs, 7, 0);
        avx2 = (xcr0 & 0x6) == 0x6 && (regs[1] & (1 << 5));
        avx512 = (xcr0 & 0xe6) == 0xe6 && (regs[1] & (1 << 16)) && (regs[2] & (1 << 14));
    }
};

inline const Features& features() {
    static const Features cpu;
    return cpu;
}

inline bool popcnt_available() { return features().popcnt; }
inline bool avx2_available() { return features().avx2; }
inline bool avx512_available() { return features().avx512; }
} // namespace hm_msvc
#endif
