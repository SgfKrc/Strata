// Fault-free fixed-GPU service execution: window state, protocol loops and service timing.
// Probe-only fault injection, recovery scenarios and JSON formatting stay in segment_loopback.cpp.
#pragma once

#include "segment_probe.hpp"
#include "segment_crc.hpp"
#include "segment_service.hpp"
#include "segment_tcp.hpp"
#include "segment_checkpoint_pin.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/prefill/prefill_diag.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/program/segment_window.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace strata::program::parity {

using namespace wire;
using Tokens = std::vector<int32_t>;
using History = std::vector<int64_t>;
using prefill::Prefill;
using prefill::PrefillDiag;

inline uint64_t prefix(std::span<const int64_t> history) {
    return core::session_hash64(history.data(), history.size_bytes(), 0);
}

inline void check(bool ok, const std::string& err) {
    if (!ok) throw std::runtime_error(err);
}

inline auto checkpoint_fields(const core::ConversationCheckpoint& saved) {
    return std::array{&saved.gdn, &saved.ple, &saved.tails, &saved.dead, &saved.block_pos};
}

inline auto checkpoint_storage(const core::ConversationCheckpoint& saved) {
    const auto fields = checkpoint_fields(saved);
    std::array<uintptr_t, fields.size()> addresses{};
    std::transform(fields.begin(), fields.end(), addresses.begin(),
                   [](const auto* field) { return reinterpret_cast<uintptr_t>(field->data()); });
    return addresses;
}

inline uint32_t checksum(const core::ConversationCheckpoint& saved, decltype(&crc32c) update = crc32c,
                         uint64_t* bytes = nullptr) {
    uint32_t crc = 0;
    for (const auto* field : checkpoint_fields(saved)) {
        crc = update(*field, crc);
        if (bytes) *bytes += field->size();
    }
    return crc;
}

struct SnapshotStats {
    SnapshotReadStats detail;
    unsigned count = 0, reuses = 0;
    uint64_t copy_bytes = 0, view_bytes = 0;
    uint64_t total_ns = 0, read_ns = 0, copy_ns = 0, hash_ns = 0, crc_ns = 0, crc_bytes = 0;
    // --overlap-snapshot-check: main-thread wall from snapshot start through worker launch
    // up to window_verify(), plus join wait; and the join wait alone. Reported whenever the
    // switch is on (head DONE only), independent of --measure-snapshot.
    uint64_t critical_ns = 0, wait_ns = 0, gdn_read_ns = 0;
    core::SessionIdentityBuilder trace{0};
};

// Scalar prefill timing is reported for --measure-prefill as archived; window timing is
// accumulated only for --time-service.  The first-token fields are populated only for
// --measure-first-token (tail only) and stay zero otherwise.
struct ServiceTiming {
    uint64_t prefill_ns = 0, close_ns = 0, service_ns = 0;
    std::vector<uint64_t> window_ns;
    uint64_t first_prefill_hello_ns = 0, first_prefill_head_ns = 0, first_prefill_drain_ns = 0;
    uint64_t first_token_ns = 0;
};

struct GpuExpertView {
    uint64_t placement = 0;
    int64_t slots = 0, fills = 0;
    uint64_t fill_bytes = 0, fill_ns = 0;
    int64_t streamed = 0, resident = 0;
    uint64_t prompt_file_bytes = 0;
    int pcie_num = 0;
    int64_t gpu = 0, cpu = 0, cache_hits = 0;
    uint64_t bounce_bytes = 0, gather_ns = 0, decode_dma_bytes = 0, decode_file_bytes = 0;
    std::vector<int64_t> decode_uploads;
    std::vector<std::string> prompt_masks;
};

struct SwapStats {
    unsigned rounds = 0;
    int64_t fills = 0;
    uint64_t bytes = 0, file_bytes = 0, map_bytes = 0;
    uint64_t issue_ns = 0, publish_ns = 0, wait_ns = 0;
};

struct GpuExperts {
    StaticExperts experts;
    Ranking initial_selected;   // placement at open; initial_experts must not follow swaps
    CacheStats stats;
    SegmentWindow::DmaStats previous;
    int64_t windows = 0, entries = 0, hits = 0;
    uint64_t before_prompt = 0, before_decode = 0;
    int swap_limit = 0;
    unsigned swap_commits = 0;  // last per-request committed-window count that ran a swap round
    bool swap_multi = false;
    SwapStats swaps;
    GpuExpertView view;

    const core::ExpertCache* cache() const { return stats.slots ? &experts.cache : nullptr; }
    bool open(Plan& plan, LayerSegment& segment, const Ranking& ranking, const service::Options& options, std::string& err);
    // One queue_swaps(swap_limit) + resolve_swaps(true) round at the committed-window cadence.
    // Updates the host mirror (residency/selected), fills, swap bytes and timings. Any false
    // return is fatal for the window and the probe: the cache/heat state may be partially
    // updated, and there is no recovery state machine or retry of a failed round.
    bool swap_round(SegmentWindow& window, LayerSegment& segment, std::string& err);
    std::string verify(const Plan& plan, LayerSegment& segment, const SegmentWindow& window, unsigned executed);
    // Read-only JSON formatting lives in the probe translation unit (segment_loopback.cpp).
    void report(const Plan& plan, const LayerSegment& segment, bool first) const;
};

struct Stage;
struct StageHooks {
    std::function<bool(Stage&, const Plan&, Prefill&, std::string&)> prepare_layer;
    std::function<bool(Stage&, const Plan&, Result*, std::string&)> finish_layer;
    std::function<void(Stage&)> on_reset;
};

struct Stage {
    std::string err;
    LayerSegment segment;
    kernels::cpu::ExpertPool pool{4, false};
    std::optional<GpuExperts> gpu;
    SegmentWindow window;
    PrefillDiag diag;
    std::unique_ptr<Prefill> prompt;
    History history;
    std::vector<prefill::LmLayer> trace;
    bool measure_prefill = false, measure_snapshot = false, time_service = false;
    // --measure-verify-layers: per-source-layer arrays (wait = ms_wait, pool = ms_pool/host) are
    // reset at begin_windows (request baseline) and Stage::reset, then reported as ns deltas
    // alongside the unchanged scalar baselines.
    bool measure_verify_layers = false;
    bool measure_verify_dma = false;
    // --measure-first-token: per-request wall-clock stage accumulators, zeroed in Stage::reset
    // (and by construction). verify_first2_ns records the first two complete Stage::verify
    // calls including snapshot/join, distinct from verify_ns which times only window.verify.
    // first_token_time is the delivery timestamp after the first token's stdout flush and
    // before the client STOP/ACK wait; generate turns it into first_token_ns from its started.
    bool measure_first_token = false;
    uint64_t first_init_prompt_ns = 0, first_prefill_run_ns = 0, first_begin_windows_ns = 0;
    uint64_t verify_first2_ns[2] = {0, 0};
    unsigned verify_first2_calls = 0;
    uint64_t first_prefill_hello_ns = 0, first_prefill_head_ns = 0, first_prefill_drain_ns = 0;
    Clock::time_point first_token_time{};
    ExpertDma expert_dma = ExpertDma::Blobs;
    uint64_t verify_ns = 0, commit_ns = 0;
    double wait_start_ms = 0, host_start_ms = 0;
    uint64_t prefill_bytes = 0;
    std::vector<std::pair<size_t, uint64_t>> layer_flow;
    int64_t fit = 0, uploads = 0;
    uint64_t head_routes = 0, tail_routes = 0, hlen = 0;
    uint64_t boundary = 0;
    uint64_t interrupted_pos = 0, interrupted_rows = 0;
    core::SessionIdentityBuilder head_state{0};
    core::ConversationCheckpoint saved;
    std::optional<CheckpointGdnPin> gdn_pin;
    // Persistent window-snapshot K/V, one per QSA layer (Stage-owned; released on reset/open).
    std::vector<core::ConversationKv> snapshot_kv;
    uint64_t base_state = 0;
    uint32_t saved_crc = 0;
    // STRATA_GAP_TRACE=1: current request epoch/role for the per-window diagnostic log.
    uint64_t gap_epoch = 0;
    const char* gap_role = "none";
    unsigned commits = 0, chunks = 0, cancels = 0, timeouts = 0;
    uint64_t state_checks = 0, state_check_ns = 0, client_ack_ns = 0;
    SnapshotStats snapshot;
    decltype(&crc32c) snapshot_crc = crc32c;
    bool reuse_checkpoint = false, snapshot_views = false;
    bool overlap_snapshot_check = false;
    bool async_checkpoint_gdn = false;
    bool state_tracking = false;
    bool capture_checkpoint = false;
    bool swap_retain_heat = false;
    std::optional<size_t> stop_pos;
    bool initialized = false;
    StageHooks hooks;

    void reset();
    // Runs one swap round before a verify window when commits > 0 and commits % kSwapInterval == 0.
    // Idempotent at a committed-window count; both peers call it for the same window.
    void prepare_swaps();
    uint64_t digest(bool before_window = false);
    void verify(const Tokens& ids, std::span<const float> input, std::span<int32_t> predictions);
    void cancel();
    uint64_t open(SegmentOptions opts, int64_t cut, bool head);
    void observe_rows(const Plan& plan, Result& rows, int64_t base = 0);
    void init_prompt(const Plan& p, Prefill::ExternalHandoff handoff, Result* rows = nullptr);
    void observe_boundary(std::span<const float> rows);
    std::span<const float> chunk(const Plan& p, std::span<const int64_t> ids, std::span<const float> input = {});
    Bytes head_block(const Plan& plan, const Frame& request, Bytes& hidden);
    void finish_layer(const Plan& plan, Result* reference = nullptr);
    void begin_windows();
    void commit(const Tokens& ids, uint32_t keep, Result* got = nullptr);
};

// Diagnostic only: starts a request in the STRATA_GAP_TRACE log; a no-op unless the process
// was started with STRATA_GAP_TRACE=1.  It never changes state, output or protocol.
void gap_trace_request(Stage& stage, uint64_t epoch, const char* role);

struct Peer {
    Stage& tail;
    const Plan& plan;
    Channel& channel;
    Session session;
    Progress progress{};
    Bytes status = progress.status(plan, {}, prefix({}));
    uint64_t seq = 0;
    unsigned replays = 0;
    uint64_t decision = 0;
    uint32_t keep = 0;
    std::function<bool(Op op, uint32_t rows)> stall;

    Bytes call(Op op, uint32_t rows, Bytes data, std::span<float> block = {});
    void barrier(Op op);
    void start(const History& prompt, Result* expected = nullptr);
    std::vector<float> verify(const Tokens& ids);
    void close();
};

struct HeadDropView {
    const Plan& plan;
    const Frame& frame;
    const Progress& progress;
    uint64_t commits;
};

// Probe-side fault injection and recovery scenarios plug in here. Empty callbacks mean no injection.
struct HeadHooks {
    std::function<std::string(unsigned reconnects)> drop_state;
    std::function<std::string(const HeadDropView&)> drop_reply;
    std::function<std::string(const Plan&, const Frame&)> interrupt_block;
    std::function<std::string()> closed_error;
};

struct HeadResult {
    bool quit = false;
    unsigned replays = 0;
};

HeadResult run_head_service(Stage& stage, const Plan& plan, Channel& channel, const HeadHooks& hooks);

using Publish = std::function<bool(int32_t id, uint64_t epoch, size_t index, bool& stop)>;

struct RoundResult {
    std::string finish = "length";
    size_t cursor = 0;
    ServiceTiming timing;
    bool timed = false;
    unsigned replays = 0;
};

void generate(Peer& peer, const service::Request& request, const service::Options& options, const Publish& publish,
              RoundResult& round);

}  // namespace strata::program::parity
