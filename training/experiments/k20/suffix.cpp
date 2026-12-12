#include "suffix.h"

// Return indices and increments. PyTorch owns the entire differentiable path.
extern "C" void evidence(const uint8_t* x, int rows, int len, int begin,
                         int64_t* index, float* bonus) {
    for (int r = 0; r < rows; ++r, x += len)
        for (int t = begin; t < len; ++t) {
            auto e = k20::find(x, t);
            *index++ = e.byte;
            *bonus++ = e.bonus;
        }
}
