// The QSA indexer spare rule: which pooled row and block position a rewind restores, the partial
// commit keep boundaries, and the E12 shadow row decision.  Pure CPU, no device or model.
#include "strata/core/indexer_spare_rule.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <tuple>
#include <vector>

using strata::core::IndexerSpare;
using strata::core::IndexerSpareRestore;
using strata::core::indexer_spare_at;
using strata::core::indexer_spare_checkpoint;
using strata::core::indexer_spare_rewind;

static int failures = 0;
static void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

static void check_row_and_position() {
    for (auto [tokens, row, pos] : std::vector<std::tuple<int64_t, int64_t, int64_t>>{
             {0, 0, 0}, {1, 0, 0}, {3, 0, 0}, {4, 1, 0}, {5, 1, 0}, {7, 1, 0},
             {8, 2, 4}, {11, 2, 4}, {12, 3, 8}, {13, 3, 8}, {16, 4, 12}}) {
        const IndexerSpare spare = indexer_spare_at(tokens, 4);
        expect(spare.row == row && spare.block_pos == pos, "spare row and block position");
    }
}

static void check_checkpoint_rule() {
    for (bool shadow : {false, true}) {
        const auto at0 = indexer_spare_checkpoint(0, 4, shadow);
        expect(at0.needed && at0.row == 0 && at0.block_pos == 0 && at0.shadow == shadow,
               "checkpoint spare at the first block");
        const auto at13 = indexer_spare_checkpoint(13, 4, shadow);
        expect(at13.needed && at13.row == 3 && at13.block_pos == 8 && at13.shadow == shadow,
               "checkpoint spare carries the E12 shadow decision");
        const auto at16 = indexer_spare_checkpoint(16, 4, shadow);
        expect(at16.needed && at16.row == 4 && at16.block_pos == 12 && at16.shadow == shadow,
               "checkpoint spare at a completed block boundary");
    }
}

static void check_keep_boundaries() {
    const int64_t block = 4;
    for (bool shadow : {false, true}) {
        // pos0 0, T=8: keep 1..3 stay in the starting row 0 while the window reaches row 2,
        // so the rejected suffix overwrote the spare row the next window fills; keep 4..7 land
        // in row 1 and leave the replay to the next window.
        for (int64_t keep = 1; keep <= 7; ++keep) {
            const auto r = indexer_spare_rewind(0, 8, keep, block, shadow);
            const bool expected = keep < 4;
            expect(r.needed == expected && r.row == (keep < 4 ? 0 : 1) && r.block_pos == 0 &&
                   r.shadow == (expected && shadow), "keep boundary at a block-aligned start");
        }
        // pos0 1, T=8: start row 0, exclusive end row 2; only keep 1..2 end in the starting row.
        for (int64_t keep = 1; keep <= 7; ++keep) {
            const auto r = indexer_spare_rewind(1, 8, keep, block, shadow);
            const bool expected = keep <= 2;
            const int64_t row = keep < 3 ? 0 : keep <= 6 ? 1 : 2;
            expect(r.needed == expected && r.row == row &&
                   r.block_pos == (row == 0 ? 0 : (row - 1) * block) &&
                   r.shadow == (expected && shadow),
                   "keep boundary from a mid-block start");
        }
        // A full commit, a later-row keep, or a one-block short window needs no restore.
        const auto full = indexer_spare_rewind(0, 8, 8, block, shadow);
        expect(!full.needed && !full.shadow, "full commit publishes its spare");
        const auto tail = indexer_spare_rewind(8, 8, 4, block, shadow);
        expect(!tail.needed && !tail.shadow, "a keep in a later row leaves the replay to the next window");
        const auto short_window = indexer_spare_rewind(0, 4, 3, block, shadow);
        expect(short_window.needed && short_window.row == 0 && short_window.shadow == shadow,
               "a partial keep in the starting row restores the spare");
    }
}

// A host model of one indexer state: the same plan that the CUDA helper applies updates the
// float row, the E12 shadow row and the block position, so the shadow decision is exercised
// without a device.
struct HostIndexer {
    int64_t rows = 8, dim = 4;
    std::vector<float> pooled = std::vector<float>((size_t) rows * dim, -1.0f);
    std::vector<float> dead = {1.5f, -2.5f, 3.5f, -4.5f};
    std::vector<int8_t> q8 = std::vector<int8_t>((size_t) rows * dim, 0);
    std::vector<uint32_t> meta = std::vector<uint32_t>((size_t) rows, 0);
    int32_t block_pos = -1;
    bool has_shadow = true;

    void restore(const IndexerSpareRestore& plan) {
        if (!plan.needed) return;
        expect(plan.row >= 0 && plan.row < rows, "restore row in range");
        std::memcpy(pooled.data() + (size_t) plan.row * dim, dead.data(), (size_t) dim * sizeof(float));
        if (has_shadow && plan.shadow) {
            for (int64_t d = 0; d < dim; ++d) {
                const float v = pooled[(size_t) plan.row * dim + (size_t) d];
                q8[(size_t) plan.row * dim + (size_t) d] = static_cast<int8_t>(v * 2.0f);
            }
            meta[(size_t) plan.row] = static_cast<uint32_t>(plan.block_pos + 100);
        }
        block_pos = static_cast<int32_t>(plan.block_pos);
    }
};

static void check_e12_shadow_restore() {
    HostIndexer host;
    const auto plan = indexer_spare_checkpoint(13, 4, host.has_shadow);
    host.restore(plan);
    expect(host.block_pos == 8, "shadow restore writes block_pos");
    for (int64_t d = 0; d < host.dim; ++d) {
        expect(host.pooled[(size_t) plan.row * host.dim + (size_t) d] == host.dead[(size_t) d],
               "shadow restore copies the dead row into the spare row");
        expect(host.q8[(size_t) plan.row * host.dim + (size_t) d] ==
                   static_cast<int8_t>(host.dead[(size_t) d] * 2.0f),
               "shadow restore re-quantizes the E12 row");
    }
    expect(host.meta[(size_t) plan.row] == 108, "shadow restore updates the E12 metadata row");
    // Without the shadow the rows stay as they were; the float row and position still restore.
    HostIndexer plain;
    plain.has_shadow = false;
    const auto plain_plan = indexer_spare_checkpoint(13, 4, plain.has_shadow);
    expect(!plain_plan.shadow, "no E12 shadow, no shadow work");
    const auto before = plain.q8;
    const auto before_meta = plain.meta;
    plain.restore(plain_plan);
    expect(plain.q8 == before && plain.meta == before_meta && plain.block_pos == 8,
           "restore leaves absent shadow buffers untouched");
    // A partial commit whose spare rewind is not needed does no shadow work either.
    HostIndexer rewind;
    const auto none = indexer_spare_rewind(0, 8, 4, 4, true);
    expect(!none.needed && !none.shadow, "no rewind, no shadow work");
    const auto saved = rewind.q8;
    rewind.restore(none);
    expect(rewind.q8 == saved && rewind.block_pos == -1, "no-op rewind changes nothing");
}

int main() {
    check_row_and_position();
    check_checkpoint_rule();
    check_keep_boundaries();
    check_e12_shadow_restore();
    if (failures != 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("indexer_spare_rule_test: all checks passed\n");
    return 0;
}
