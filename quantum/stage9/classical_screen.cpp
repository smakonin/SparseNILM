// Offline reference kernels for a prepared list. No parallelism or external library.
// Inputs, score sums and coarse sums are range-checked by classical_screen9.py.
// Precomputed arrays allow a fair comparison if materialization is permitted.
#include <cstdint>
#include <limits>

using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

template <int Mode>
static void decode(const u32* a, const u32* b, const u16* bound, const u32* sum,
                   const u64* offsets, const u32* order, u32 length, u32* answers) {
    for (u32 j = 0; j < length; ++j) {
        const u32 id = order[j];
        const u64 start = offsets[id], end = offsets[id + 1];
        if (start == end) {
            answers[j] = std::numeric_limits<u32>::max();
            continue;
        }
        u32 winner = 0;
        u32 score = (Mode == 3) ? sum[start] : a[start] + b[start];
        for (u64 k = start + 1; k < end; ++k) {
            if constexpr (Mode == 1) {
                if ((a[k] >> 19) + (b[k] >> 19) > (score >> 19)) continue;
            }
            if constexpr (Mode == 2) {
                if (bound[k] > (score >> 19)) continue;
            }
            const u32 value = (Mode == 3) ? sum[k] : a[k] + b[k];
            if (value < score) {
                score = value;
                winner = static_cast<u32>(k - start);
            }
        }
        answers[j] = winner;
    }
}

extern "C" int score_lists(int mode, const u32* a, const u32* b, const u16* bound, const u32* sum,
                           const u64* offsets, const u32* order, u32 length, u32* answers) {
    switch (mode) {
        case 0: decode<0>(a, b, bound, sum, offsets, order, length, answers); break;
        case 1: decode<1>(a, b, bound, sum, offsets, order, length, answers); break;
        case 2: decode<2>(a, b, bound, sum, offsets, order, length, answers); break;
        case 3: decode<3>(a, b, bound, sum, offsets, order, length, answers); break;
        default: return -1;
    }
    return 0;
}
