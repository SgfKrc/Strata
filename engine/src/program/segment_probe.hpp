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

struct SnapshotCapture {
    core::ConversationCheckpoint& saved;
    bool reuse;
    core::SessionIdentityBuilder* direct;
    uint64_t copy_ns = 0, hash_ns = 0, copy_bytes = 0, view_bytes = 0;

    void observe_kv(std::span<const Tensor> tensors) {
        if (!direct) return;
        const auto started = Clock::now();
        for (const auto& tensor : tensors) observe(*direct, tensor);
        hash_ns += elapsed_ns(started);
    }
};

inline void capture_field(Result& out, SnapshotCapture* snapshot, int64_t layer, const char* name,
                          std::span<const uint8_t> bytes) {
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
