// Shared by the two GPU checks. Both must inspect the same live bytes in source-layer order.
#pragma once

#include "segment_parity.hpp"
#include "segment_service.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/program/segment.hpp"
#include "strata/program/segment_wire.hpp"
#include <chrono>
#include <functional>

namespace strata::core::conversation_detail { class CheckpointGdnRead; }

namespace strata::program::parity {

enum class Path { Whole, Native, External };
// Probe-only fault switches for the fixed service; never part of the service Options.
enum class ServiceFault { None, Retry, Closed };

using Ranking = std::vector<std::pair<int32_t, int32_t>>;

struct HostPlan {
    uint64_t budget = 0;
    Ranking ranked;
    bool loan = false;
    int swaps = 0;
    bool parity = false;
    bool pcie = false;
    bool time_experts = false;
    bool trace_experts = false;
    bool repeat_experts = false;
    bool pin_experts = false;
    Ranking calibrated;

    bool single_path() const { return time_experts || trace_experts; }
};

struct CacheStats {
    int64_t slots = 0, fills = 0, hits = 0, misses = 0;
    uint64_t fill_bytes = 0, fill_ns = 0, stream_bytes = 0;
    double staging_ms = 0;
    std::vector<int64_t> uploads;

    void report(const char* role) const;
};

struct StaticExperts {
    core::ExpertCache cache;
    std::vector<int32_t> residency;
    Ranking selected;

    bool fill(LayerSegment& seg, const Ranking& ranked, int64_t slots, CacheStats& stats, std::string& err);
    bool verify(LayerSegment& seg, std::string& err);
};

using Clock = std::chrono::steady_clock;

inline uint64_t elapsed_ns(Clock::time_point start, Clock::time_point end = Clock::now()) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

inline void observe(core::SessionIdentityBuilder& digest, int64_t layer, const std::string& name,
                    std::span<const uint8_t> bytes) {
    digest.i64("layer", layer);
    digest.bytes(name, bytes.data(), bytes.size());
}

inline void observe(core::SessionIdentityBuilder& digest, const Tensor& tensor) {
    observe(digest, tensor.layer, tensor.name, tensor.bytes);
}

struct SnapshotReadStats {
    uint64_t prep_ns = 0, save_ns = 0, join_ns = 0, validate_ns = 0;
    uint64_t kv_save_ns = 0, live_kv_ns = 0, pooled_ns = 0;
    uint64_t checkpoint_bytes = 0, kv_read_bytes = 0, kv_live_bytes = 0, pooled_bytes = 0;
};

class CheckpointGdnPin;

// One deferred snapshot-views hash step, recorded while capture() fills the host snapshot.
// Field steps reproduce observe() over (layer, name, bytes); KV steps reproduce stream_kv()
// over one QSA layer's saved K/V/pooled buffers.
struct SnapshotHashOp {
    bool streamed_kv = false;
    int64_t layer = 0;
    const char* name = nullptr;
    const uint8_t* data = nullptr;
    size_t size = 0;
    const core::ConversationKv* kv = nullptr;
    int64_t n = 0;
};

// Direct hash of one QSA layer's live K/V and pooled bytes: the same fields, tags and order
// as observe() over materialized tensors (i64 layer, then K, V, pooled), read straight
// from the saved buffers. Shared by the synchronous --snapshot-views path and the deferred
// --overlap-snapshot-check worker.
inline bool hash_snapshot_kv(core::SessionIdentityBuilder& direct, int64_t layer,
                             const core::ConversationKv& kv, int64_t n, std::string& err,
                             uint64_t* live_bytes = nullptr) {
    LiveKvSpan k_span, v_span;
    bool ok = live_kv_geometry(kv.k, kv, n, k_span, err) && live_kv_geometry(kv.v, kv, n, v_span, err);
    const uint64_t kv_bytes = (uint64_t) n * (uint64_t) kv.heads * k_span.row;
    const uint64_t pooled = kv.pooled.size();
    auto field = [&](const char* name, uint64_t length, auto&& deliver) {
        direct.i64("layer", layer);
        if (!direct.bytes_stream(name, length, [&](const core::SessionIdentityBuilder::ByteSink& sink) {
                return deliver(sink);
            })) {
            if (err.empty()) err = std::string("incomplete streamed ") + name + " field";
            return false;
        }
        return true;
    };
    if (ok)
        ok = field("K", kv_bytes, [&](const core::SessionIdentityBuilder::ByteSink& sink) {
                 return visit_live_kv(kv.k, kv, k_span, [&](const uint8_t* p, size_t size) {
                     return sink(p, size);
                 }, err);
             }) &&
             field("V", kv_bytes, [&](const core::SessionIdentityBuilder::ByteSink& sink) {
                 return visit_live_kv(kv.v, kv, v_span, [&](const uint8_t* p, size_t size) {
                     return sink(p, size);
                 }, err);
             }) &&
             field("pooled", pooled, [&](const core::SessionIdentityBuilder::ByteSink& sink) {
                 return kv.pooled.visit(0, (size_t) pooled, [&](const uint8_t* p, size_t size, size_t) {
                     return sink(p, size);
                 });
             });
    if (!ok && err.empty()) err = "streamed KV hash failed";
    if (ok && live_bytes) *live_bytes += 2 * kv_bytes;
    return ok;
}

struct SnapshotCapture {
    core::ConversationCheckpoint& saved;
    bool reuse;
    core::SessionIdentityBuilder* direct;
    uint64_t copy_ns = 0, hash_ns = 0, copy_bytes = 0, view_bytes = 0;
    // Per-QSA-layer persistent K/V buffers owned by the Stage across windows; nullptr keeps
    // capture()'s local ConversationKv (F02/F03 and state-check paths).
    std::vector<core::ConversationKv>* reuse_kv = nullptr;
    SnapshotReadStats* detail = nullptr;
    CheckpointGdnPin* gdn_pin = nullptr;
    core::conversation_detail::CheckpointGdnRead* gdn_read = nullptr;
    // Non-null: record hash steps here and leave all hashing to the caller's worker.
    std::vector<SnapshotHashOp>* deferred = nullptr;

    // Explicit (the timing counters must not be filled from a positional initializer).
    SnapshotCapture(core::ConversationCheckpoint& saved_, bool reuse_, core::SessionIdentityBuilder* direct_,
                    std::vector<core::ConversationKv>* reuse_kv_ = nullptr)
        : saved(saved_), reuse(reuse_), direct(direct_), reuse_kv(reuse_kv_) {}

    // Direct hash of one QSA layer's live K/V and pooled bytes: the same fields, tags and order
    // as observe() over materialized tensors (i64 layer, then K, V, pooled), read straight
    // from the saved buffers. Only the hash time is accounted; view_bytes stays capture_field-only.
    bool stream_kv(int64_t layer, const core::ConversationKv& kv, int64_t n, std::string& err) {
        if (!direct || n <= 0) return true;
        const auto started = Clock::now();
        uint64_t live_bytes = 0;
        const bool ok = hash_snapshot_kv(*direct, layer, kv, n, err, detail ? &live_bytes : nullptr);
        if (ok && detail) detail->kv_live_bytes += live_bytes;
        hash_ns += elapsed_ns(started);
        return ok;
    }
};

inline void capture_field(Result& out, SnapshotCapture* snapshot, int64_t layer, const char* name,
                          std::span<const uint8_t> bytes) {
    if (snapshot && snapshot->deferred) {
        SnapshotHashOp op;
        op.layer = layer;
        op.name = name;
        op.data = bytes.data();
        op.size = bytes.size();
        snapshot->deferred->push_back(op);
        snapshot->view_bytes += bytes.size();
        return;
    }
    const auto started = snapshot ? Clock::now() : Clock::time_point{};
    if (snapshot && snapshot->direct) {
        observe(*snapshot->direct, layer, name, bytes);
        snapshot->hash_ns += elapsed_ns(started);
        snapshot->view_bytes += bytes.size();
        return;
    }
    out.state.push_back({layer, name, {bytes.begin(), bytes.end()}});
    if (snapshot) {
        snapshot->copy_ns += elapsed_ns(started);
        snapshot->copy_bytes += bytes.size();
    }
}

bool capture(LayerSegment& seg, const std::vector<int64_t>& ids, Result& out, std::string& err,
             SnapshotCapture* snapshot = nullptr);
using RowObserver = std::function<bool(const float*, int64_t, int64_t, std::string&)>;
RowObserver record(Rows& rows, int64_t base = 0);
bool project(LayerSegment& last, Result& out, std::string& err);
uint64_t residual_checksum(std::span<const float> data, uint64_t hash = 1469598103934665603ull);
struct LayerCheck;
struct FragmentOptions {
    uint32_t frame = 0;
    std::string fault;
};
void layer_loopback(const SegmentOptions& base, int64_t cut, const std::vector<int64_t>& prompt, int64_t chunk,
                    wire::Session session, uint16_t port, const FragmentOptions& options, LayerCheck& layer,
                    const Result* reference);
wire::Session session_id(const std::string& hex);
std::vector<Result> serial_reference(const SegmentOptions& base, int64_t cut, const std::vector<int64_t>& prompt,
                                     int64_t chunk, Result* prefill = nullptr, LayerCheck* layer = nullptr);
void check_windows(const SegmentOptions& base, int64_t cut, const std::vector<int64_t>& prompt,
                   const Ranking& ranked, int64_t slots, const HostPlan& host);
void loopback(const SegmentOptions& base, int64_t cut, const std::vector<int64_t>& prompt, int64_t chunk,
              const std::string& session, uint16_t port, const std::string& scenario, const service::Options& options,
              ServiceFault fault, LayerCheck* layer, uint32_t frame, const Ranking* gpu_experts);

}  // namespace strata::program::parity
