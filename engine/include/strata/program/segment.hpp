// include/strata/program/segment.hpp - K-Strata P1.1: a single range of the model as its own object.
//
// A layer segment owns the state of one layer range [begin, end): its dense weights, its range-carved
// session, the output head on the last range, and the local hand-off buffer the verify path will write its
// residual into (or read from). It never constructs, points at or calls another segment.
// A head range (begin == 0) also opens the PLE table and wires it; a range that starts at 1
// (which no cut can produce) is refused.
//
// PROCESS-WIDE STARTUP CONTRACT: one model per process. open() installs (first live segment) or reuses (later
// segments) the model-wide RoPE configuration, the twelve native arithmetic switches and the expert layout
// through the same model_startup implementation generate.cpp uses. Every later open must name the same model
// (pack, dense shards and geometry); a different model is refused with an explicit error instead of silently
// running with another model's switches. close() releases only this segment's allocations: while any segment
// is open the installed switches, RoPE and expert layout stay untouched (another segment still needs them), and
// only the segment that owns the process embedding clears it. The installed state is sticky for the process
// lifetime (NativeDense caches its defaults at first read); after the last segment closes, opening the same
// model again reinstalls it, and a different model still needs a new process. check_process_startup() compares
// the live switches/RoPE/expert layout with the snapshot this segment installed.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {
struct ModelGeometry;
class WeightTable;
struct SessionState;
class ExpertSource;
class ExpertCache;
class NativeHead;
}  // namespace strata::core

namespace strata::program {

enum class ExpertDma { Blobs, Coalesced, Pipelined, PipelinedQuery };

constexpr bool pipelined(ExpertDma mode) {
    return mode == ExpertDma::Pipelined || mode == ExpertDma::PipelinedQuery;
}

// A segment must retain its graph inputs until the caller decides the prefix.
// Verifier::run alone can overwrite them, and Verifier::commit can replay twice.
class WindowCursor {
public:
    explicit WindowCursor(int64_t pos) : pos_(pos) {}
    int64_t position() const { return pos_; }
    bool idle() const { return rows_ == 0; }
    int64_t rows() const { return rows_; }
    bool pending() const { return rows_ > 0; }
    bool updating() const { return rows_ == -2; }

    template<class Issue>
    bool begin_update(Issue issue, std::string& err) {
        if (!idle()) { err = "window: cannot update a busy cache"; return false; }
        rows_ = -1;
        if (!issue()) return false;
        rows_ = -2;
        return true;
    }

    template<class Resolve>
    bool finish_update(Resolve resolve, std::string& err) {
        if (!updating()) { err = "window: no queued cache update"; return false; }
        rows_ = -1;
        if (!resolve()) return false;
        rows_ = 0;
        return true;
    }

    template<class Run>
    bool verify(int64_t pos, size_t rows, size_t capacity, int64_t limit, Run run, std::string& err) {
        if (rows_ || pos < 0 || pos != pos_ || pos >= limit || !rows || rows > capacity ||
            rows > static_cast<uint64_t>(limit - pos)) {
            err = "window: invalid position, width or pending state";
            return false;
        }
        rows_ = -1;  // A failed GPU call leaves an unknown state. Require restore before reuse.
        if (!run()) return false;
        rows_ = static_cast<int64_t>(rows);
        return true;
    }

    template<class Commit>
    bool commit(int64_t pos, int keep, Commit apply, std::string& err) {
        if (pos != pos_ || keep < 1 || keep > rows_) {
            err = "window: stale decision or invalid keep count";
            return false;
        }
        rows_ = -1;
        if (!apply()) return false;
        pos_ += keep;
        rows_ = 0;
        return true;
    }

    template<class Restore>
    bool cancel(Restore restore, std::string& err) {
        if (!pending()) {
            err = "window: no pending window to cancel";
            return false;
        }
        rows_ = -1;
        if (!restore()) return false;
        rows_ = 0;
        return true;
    }

private:
    int64_t pos_, rows_ = 0;
};

// First input is already known. Each matching draft makes one more row committable.
inline int greedy_keep(std::span<const int32_t> tokens, std::span<const int32_t> predictions) {
    if (tokens.empty() || tokens.size() != predictions.size()) return 0;
    size_t kept = 1;
    while (kept < tokens.size() && predictions[kept - 1] == tokens[kept]) ++kept;
    return static_cast<int>(kept);
}

struct SegmentRange {
    int64_t begin = 0;   // first layer of the range (inclusive)
    int64_t end = 0;     // one past the last layer
    bool contains(int64_t layer) const { return begin <= layer && layer < end; }
};

/// Validate one range of a model with n_layers layers: it is inside the model, and layers 0 and 1 stay
/// together - the head range [0,k) owns layer 1 (the PLE) and k >= 2; a range starting at any later layer
/// starts at 2 or above.  begin == 0 is the head range.
inline bool validate_range(int64_t n_layers, int64_t begin, int64_t end, std::string& err) {
    if (n_layers < 2) {
        err = "segment: the model has fewer than 2 layers";
        return false;
    }
    if (begin < 0 || end > n_layers || begin >= end) {
        err = "segment: range [" + std::to_string((long long) begin) + ", " + std::to_string((long long) end) +
              ") is outside the model's " + std::to_string((long long) n_layers) + " layers";
        return false;
    }
    if (begin == 0) {
        if (end < 2) {
            err = "plan: the head range [0, " + std::to_string((long long) end) + ") leaves layer 1 (the PLE) out";
            return false;
        }
    } else if (begin < 2) {
        err = "plan: a range cannot start at layer 1 (the PLE belongs with layer 0's embedding)";
        return false;
    }
    return true;
}

/// The same judgement for an explicit range list: no gap, no overlap, starts at 0 and ends at n_layers, and
/// every range passes validate_range (the head range holds layer 1; no range starts at 1).
inline bool validate_ranges(int64_t n_layers, const std::vector<SegmentRange>& ranges, std::string& err) {
    if (ranges.empty()) {
        err = "plan: no ranges";
        return false;
    }
    int64_t at = 0;
    for (const SegmentRange& r : ranges) {
        if (r.begin != at) {
            err = (r.begin < at ? "plan: ranges overlap (range starts at " : "plan: gap before range starting at ") +
                  std::to_string((long long) r.begin) + ", the last ended at " + std::to_string((long long) at) + ")";
            return false;
        }
        if (r.end <= r.begin) {
            err = "plan: empty or reversed range [" + std::to_string((long long) r.begin) + ", " +
                  std::to_string((long long) r.end) + ")";
            return false;
        }
        if (!validate_range(n_layers, r.begin, r.end, err)) return false;
        at = r.end;
    }
    if (at != n_layers) {
        err = "plan: the ranges cover [0, " + std::to_string((long long) at) + "), not the model's " +
              std::to_string((long long) n_layers) + " layers (a plan for another model?)";
        return false;
    }
    return true;
}

/// Cut points to ranges: cut i is the first layer of the stage after the first (as --layer-split K).  Each cut is
/// at least 2 (layers 0 and 1 stay together: layer 1 carries the PLE), strictly increasing and below n_layers.  On
/// failure `out` is left empty.  Empty cuts = the whole model in one range.
inline bool plan_ranges(int64_t n_layers, const std::vector<int64_t>& cuts, std::vector<SegmentRange>& out, std::string& err) {
    out.clear();
    int64_t prev = 0;
    for (size_t i = 0; i < cuts.size(); ++i) {
        const int64_t cut = cuts[i];
        if (cut < 2) {
            err = "plan: cut " + std::to_string((long long) cut) + " leaves layer 1 (the PLE) without its head range; a cut is at least 2";
            out.clear();
            return false;
        }
        if (cut <= prev) {
            err = "plan: cuts must be strictly increasing (" + std::to_string((long long) cut) + " after " +
                  std::to_string((long long) prev) + ")";
            out.clear();
            return false;
        }
        if (cut >= n_layers) {
            err = "plan: cut " + std::to_string((long long) cut) + " is not below the model's " +
                  std::to_string((long long) n_layers) + " layers";
            out.clear();
            return false;
        }
        out.push_back({prev, cut});
        prev = cut;
    }
    out.push_back({prev, n_layers});
    if (!validate_ranges(n_layers, out, err)) {
        out.clear();
        return false;
    }
    return true;
}

/// A mapped, page-locked host buffer with the device address of the same bytes (cudaHostAllocMapped).  The verify
/// hand-off of one window is `rows` tokens of `floats_per_row` floats (ModelGeometry's hand-off layout).
class HandoffBuffer {
public:
    HandoffBuffer() = default;
    ~HandoffBuffer();
    HandoffBuffer(const HandoffBuffer&) = delete;
    HandoffBuffer& operator=(const HandoffBuffer&) = delete;

    /// Allocate and zero `rows * floats_per_row` floats.  False with `err` on a failed allocation (nothing kept).
    bool allocate(int64_t floats_per_row, int64_t rows, std::string& err);
    void close();
    bool valid() const { return host_ != nullptr; }
    float* host() const { return host_; }
    float* device() const { return device_; }
    int64_t rows() const { return rows_; }
    int64_t floats_per_row() const { return floats_per_row_; }
    uint64_t bytes() const { return (uint64_t) rows_ * (uint64_t) floats_per_row_ * sizeof(float); }

private:
    float* host_ = nullptr;
    float* device_ = nullptr;
    int64_t rows_ = 0;
    int64_t floats_per_row_ = 0;
};

/// What one open segment holds (bytes), and the device free memory around its life.
struct SegmentStats {
    uint64_t weights_bytes = 0;
    uint64_t dense_bytes = 0;
    uint64_t head_bytes = 0;
    uint64_t session_bytes = 0;
    uint64_t handoff_bytes = 0;
    uint64_t ple_table_bytes = 0;
    uint64_t embed_bytes = 0;           // NativeEmbed: mapped host memory, or VRAM when embed_in_vram
    bool embed_in_vram = false;
    uint64_t ple_workspace_bytes = 0;   // the PLE device buffers (embedding row + run scratch)
    uint64_t host_pinned_bytes = 0;     // handoff, mapped embedding and any registered expert complement
    uint64_t device_free_before = 0;
    uint64_t device_free_after_open = 0;
    uint64_t device_free_after_close = 0;
};

struct ExpertStorage {
    uint64_t resident_bytes = 0, pinned_bytes = 0, locked_bytes = 0, file_bytes = 0;
    int64_t ram_reads = 0;
};

struct SegmentOptions {
    std::string pack;                 // weight pack directory (index.txt ...)
    std::string native_dense_gguf;    // --native-dense-gguf (the trunk GGUF)
    std::string native_head_gguf;     // empty: native_dense_gguf
    int device = 0;
    int64_t layer_begin = 0;
    int64_t layer_end = -1;           // -1: the model's n_layers
    int64_t max_context = 4096;
    int64_t handoff_rows = 8;         // windows up to T=8 (the first version's limit)
    std::string ple_gguf;              // the PLE table (head ranges only; required when layer_begin == 0)
    // Explicit PLE I/O (same spellings as generate's --ple-io): "direct", "mmap", "ram" (mmap locked in RAM)
    // or "anon".  A head range's default is "mmap" with lock off, the P0 configuration P1.1 fixed.
    std::string ple_io = "mmap";
    int ple_inflight = 256;            // outstanding reads in direct mode (1..1024)
    int64_t ple_row_cache = 1 << 20;   // bounded row cache, in rows (0 disables)
    bool ple_sync_submit = false;      // submit direct reads on the calling thread (no I/O worker)
    double ple_keepalive_ms = 0;       // direct-mode SSD keep-alive (0 = off), as generate's STRATA_SSD_KEEPALIVE
    double ple_keepalive_window_s = 60;
    uint64_t session_budget_bytes = UINT64_MAX;
};

/// One layer range, alone: open() loads its weights and carves its session; close() releases everything.
class LayerSegment {
public:
    LayerSegment();
    ~LayerSegment();
    LayerSegment(const LayerSegment&) = delete;
    LayerSegment& operator=(const LayerSegment&) = delete;

    bool open(const SegmentOptions& o, std::string& err);
    bool reset_session(std::string& err);
    void close();
    bool is_open() const;
    const SegmentStats& stats() const;
    int64_t layer_begin() const;
    int64_t layer_end() const;
    const HandoffBuffer& handoff() const;

    // P1.2 prompt-path accessors: a Prefill is built on a segment's weights, session, stream and expert source.
    const strata::core::ModelGeometry& geometry() const;
    const strata::core::WeightTable& weights() const;
    strata::core::SessionState& session();
    void* stream() const;
    /// Own one file mapping and restrict reads to this segment's global layer range. Idempotent.
    bool open_experts(std::string& err);
    strata::core::ExpertSource* experts() const;
    bool prepare_expert_ram(const core::ExpertCache& cache, std::span<const std::pair<int32_t, int32_t>> ranked,
                            uint64_t budget, bool pin, std::string& err);
    ExpertStorage expert_storage() const;
    /// Only the open segment containing the final layer owns a projection.
    const strata::core::NativeHead* output_head() const;
    /// True when the live process-wide startup state (twelve native switches, RoPE scaling, expert layout)
    /// still equals the snapshot this segment installed; otherwise err names the first difference.  Used by
    /// check_close after another segment closes, and to detect a state change while segments are shared.
    bool check_process_startup(std::string& err) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::program
