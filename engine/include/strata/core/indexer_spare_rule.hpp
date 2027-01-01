// include/strata/core/indexer_spare_rule.hpp - the QSA indexer moving-spare rule.
//
// The native QSA indexer pools one key per block of `idx_block` cells: `idx_pooled` holds the
// completed blocks followed by the spare row the next token fills, `idx_block_pos` records the
// first absolute position of the last completed block, and the E12 decode shadow
// (`idx_pooled_q8`/`idx_pooled_q8_meta`) mirrors each pooled row.  A partial commit or a
// checkpoint restore that rewinds into the spare row writes `idx_dead` there again; this header
// is the single decision for which row and block position that is, so it can be tested on a CPU.
// Pure: no GPU, no state, no environment read.
#pragma once

#include <cstdint>

namespace strata::core {

/// The spare slot for the next token after `tokens` committed tokens: the pooled row the next
/// token writes and the block position the indexer records for it.  Preconditions: `tokens >= 0`,
/// `block > 0` (the geometry's idx_block).
struct IndexerSpare {
    int64_t row = 0;        ///< idx_pooled row of the block the next token starts/fills
    int64_t block_pos = 0;  ///< first absolute position of the last completed block (0 before it)
};

inline IndexerSpare indexer_spare_at(int64_t tokens, int64_t block) {
    const int64_t row = tokens / block;
    return {row, row == 0 ? 0 : (row - 1) * block};
}

/// One indexer spare restore: `needed` selects whether the state must be rewritten; `row` and
/// `block_pos` are the target spare row and its recorded block position; `shadow` says whether
/// the E12 quantized shadow of that row must be re-quantized after the float row is copied.
struct IndexerSpareRestore {
    bool needed = false;
    int64_t row = 0;
    int64_t block_pos = 0;
    bool shadow = false;
};

/// A checkpoint restore / direct copy of `tokens` committed tokens: the spare row is always
/// rewritten from `dead` (the caller skips shared pooled rows before asking). `shadow_present`
/// is `idx_pooled_q8 && idx_pooled_q8_meta`.
inline IndexerSpareRestore indexer_spare_checkpoint(int64_t tokens, int64_t block, bool shadow_present) {
    const auto spare = indexer_spare_at(tokens, block);
    return {true, spare.row, spare.block_pos, shadow_present};
}

/// After a T-row window at `pos0` commits only its first `keep` rows: the spare row needs the
/// `dead` restore exactly when the accepted prefix still ends in the window's starting pooled row
/// and the window reaches into a later row.  Then the rejected suffix wrote past the spare row the
/// next window will fill again, and the next window will not replay that overwrite.  A commit into
/// a later row, or one whose end lands in a new row, leaves the spare to the next window's replay.
inline IndexerSpareRestore indexer_spare_rewind(int64_t pos0, int64_t T, int64_t keep, int64_t block,
                                                bool shadow_present) {
    const auto spare = indexer_spare_at(pos0 + keep, block);
    const bool needed = spare.row == pos0 / block && spare.row != (pos0 + T) / block;
    return {needed, spare.row, spare.block_pos, needed && shadow_present};
}

}  // namespace strata::core
