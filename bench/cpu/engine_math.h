#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

/*
Adapted from https://github.com/ARM-software/optimized-routines/tree/v23.01/math
MIT License

Copyright (c) 1999-2022, Arm Limited.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

// The Windows and Apple C runtimes round several binary32 libm functions
// differently. A single ulp can cross an activation quantization threshold.
// Preserve the original operation, precision and FP32 rounding boundaries.
namespace engine_math {
namespace portable {
// Emulate the reference's correctly rounded erff by rounding the binary64
// result once to binary32. Keep the input and following GELU operation FP32.
inline float erff(float x) {
    return static_cast<float>(std::erf(static_cast<double>(x)));
}

// Arm optimized-routines v23.01 math/sincosf.h and sincosf_data.c. The RoPE
// arguments lie in [0,511], so a split pi/2 gives ample reduction precision.
inline void sincos(float angle, float& sine, float& cosine) {
    const double quadrant = std::nearbyint(angle * 0x1.45f306dc9c883p-1);
    const double x = (angle - quadrant * 0x1.921fb544p0) - quadrant * 0x1.0b4611a626331p-34;
    const double x2 = x*x, x3 = x*x2, x4 = x2*x2;
    const double s = (x - x3 * 0x1.555545995a603p-3)
                     + x3*x2 * (0x1.1107605230bc4p-7 - x2 * 0x1.994eb3774cf24p-13);
    const double c = ((1 - x2 * 0x1.ffffffd0c621cp-2) + x4 * 0x1.55553e1068f19p-5)
                     + x4*x2 * (-0x1.6c087e89a359dp-10 + x2 * 0x1.99343027bf8c3p-16);
    switch (static_cast<int>(quadrant) & 3) {
        case 0: sine = s; cosine = c; break;
        case 1: sine = c; cosine = -s; break;
        case 2: sine = -s; cosine = -c; break;
        default: sine = -c; cosine = s; break;
    }
}

// Arm optimized-routines v23.01 math/expf.c and exp2f_data.c. Softmax
// arguments are nonpositive. Split x*32/ln(2) into an integer k and
// a remainder r. The table stores the bits of 2^(k/32) less k << 47.
inline float exp(float x) {
    if (!std::isfinite(x) || x > 0) return std::exp(x);
    if (x < -0x1.9fe368p+6f) return 0;
    static constexpr std::uint64_t table[] = {
        0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
        0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
        0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
        0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
        0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
        0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
        0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
        0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
    };
    const double z = x * 0x1.71547652b82fep+5;
    const double kd = z + 0x1.8p52;
    std::uint64_t k;
    std::memcpy(&k, &kd, sizeof(k));
    // Split 32/ln(2) so both products are exact. This preserves the
    // reference's fused range reduction without requiring hardware FMA.
    const double r = (x * 0x1.7154765p+5 - (kd - 0x1.8p52)) + x * 0x1.5c17fp-26;
    const std::uint64_t bits = table[k % 32] + (k << 47);
    double scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    const double p = r * 0x1.c6af84b912394p-20 + 0x1.ebfce50fac4f3p-13;
    const double q = r * 0x1.62e42ff0c52d6p-6 + 1;
    return static_cast<float>((p * (r*r) + q) * scale);
}
} // namespace portable

#if defined(_WIN32) || defined(__APPLE__)
using portable::erff;
using portable::exp;
using portable::sincos;
#else
using std::exp;
using std::erff;
inline void sincos(float angle, float& sine, float& cosine) {
    cosine = std::cos(angle);
    sine = std::sin(angle);
}
#endif
} // namespace engine_math
