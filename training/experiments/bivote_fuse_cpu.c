/* S-W7: one CPU pass over a matrix, including the integer flip reduction.
 * Built with FP contraction disabled: eager PyTorch rounds each mul/add to
 * FP32 separately. RNG is supplied by the caller, never generated here. */
#include <math.h>
#include <stdint.h>

int64_t hive_bivote_update(const uint8_t *st, const int8_t *evid,
                           const float *gt, const float *rnd,
                           uint8_t *out_bits, int8_t *out_evid, int32_t *alarms,
                           int64_t rows, int64_t cols, int64_t gs0, int64_t gs1,
                           float gamma, float amount, float scale, int margin,
                           int upper, int lower, int reset) {
    int64_t count = 0;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const int64_t i = r * cols + c;
            float g = gt[r * gs0 + c * gs1];
            if (margin) g = g * scale;
            const float leaked = gamma * (float)evid[i];
            const float added = amount * g;
            const float val = leaked + added;
            if (alarms) {
                if (isnan(val)) alarms[0] = 1;
                if (isinf(val)) alarms[1] = 1;
            }
            const float fl = floorf(val);
            const float sr = fl + (rnd[i] < (val - fl) ? 1.0f : 0.0f);
            // Eager clamp followed by int8 conversion; avoid an undefined C
            // cast for NaN (PyTorch's CPU float->int8 maps NaN to zero).
            const int e = sr >= 127.0f ? 127 : sr <= -127.0f ? -127 :
                          isnan(sr) ? 0 : (int)sr;
            const int up = st[i] == 0 && e >= upper;
            const int dn = st[i] == 1 && e <= lower;
            out_bits[i] = up ? 1 : dn ? 0 : st[i];
            out_evid[i] = (int8_t)(up ? reset : dn ? -reset : e);
            count += up || dn;
        }
    }
    return count;
}
