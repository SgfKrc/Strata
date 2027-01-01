// include/strata/core/lm_even_rule.hpp - the layer-major prompt / service row rule shared by
// Prefill and the segment wire plan, without depending on a prefill implementation header.
// Pure: no GPU, no environment read.
#pragma once

#include <cstdint>

namespace strata::core {

/// The even number of rows a layer-major prompt / service layout gives a prompt of `rows` rows
/// at `chunk` rows per request, capped at `cap` rows: the smallest whole number of chunks that
/// still splits into few enough blocks to fit each block in `cap` rows.  0 for invalid inputs.
inline int64_t lm_even_size(int64_t rows, int64_t chunk, int64_t cap) {
    if (rows <= 0 || chunk <= 0 || cap <= 0) return 0;
    const int64_t blocks = 1 + (rows - 1) / cap;
    const int64_t chunks = 1 + (rows - 1) / blocks / chunk;
    return chunks > cap / chunk ? cap : chunks * chunk;
}

}  // namespace strata::core
