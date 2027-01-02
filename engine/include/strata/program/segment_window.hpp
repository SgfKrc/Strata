// Synchronous linear verification for a single open text segment. The serving
// driver chains Verifiers directly and has no guard against a second pending run.
//
// Process-wide startup: a SegmentWindow shares the model startup installed by its
// LayerSegment (one model per process: twelve native switches, RoPE scaling and
// expert layout) and never changes those process-wide defaults. The window owns
// only its own dispatch, table, swaps, providers and verifier.
#pragma once

#include "strata/program/segment.hpp"
#include "strata/core/async_promo.hpp"
#include "strata/core/device.hpp"
#include "strata/core/verify.hpp"

namespace strata::core { struct ConversationCheckpoint; class ExpertCache; }

namespace strata::program {

// Committed-window interval of the same-layer expert swap rounds. F11's SwapTrial and the
// fixed-GPU service share this cadence: after commits > 0 and commits % interval == 0, before
// the next window's verify, one queue_swaps/resolve_swaps round runs while the window is idle.
inline constexpr int kSwapInterval = 4;

class SegmentWindow {
public:
    SegmentWindow();
    ~SegmentWindow();
    // The segment, pool and optional cache outlive this object. Call on the segment's device.
    // native_input is only for the in-process Verifier::set_next reference.
    // One-shot: call on a freshly constructed, idle window. On false the object may
    // hold partially initialized providers_/table_ and is unusable; its caller must
    // destroy it (RAII order). A retry would need a close/reset first. CUDA provider
    // initialization goes through model_startup, the same path generate.cpp uses.
    bool init(LayerSegment& seg, kernels::cpu::ExpertPool& pool, int64_t pos, std::string& err,
              const HandoffBuffer* native_input = nullptr, const core::ExpertCache* cache = nullptr, int64_t refills = 0);
    const core::ExpertDispatch& dispatch() const { return dispatch_; }
    double layer_wait_ms() const { return ver_.ms_wait; }   // layer_wait_ns / verify_layer_wait_ns
    double layer_host_ms() const { return ver_.ms_pool; }   // ms_pool -> layer_host_ns / verify_layer_pool_ns
    // --measure-verify-layers: forward the opt-in switch and expose the per-source-layer arrays.
    // Off leaves the arrays empty, as the verifier never allocates them.
    void set_measure_verify_layers(bool on) { ver_.set_measure_verify_layers(on); }
    void reset_verify_layer_timers();
    const std::vector<double>& verify_layer_wait_ms() const { return ver_.verify_layer_wait_ms(); }
    const std::vector<double>& verify_layer_pool_ms() const { return ver_.verify_layer_pool_ms(); }
    void observe_first_moe(core::Verifier::FirstMoEObserver record) { ver_.observe_first_moe(std::move(record)); }
    struct DmaStats {
        std::vector<int64_t> uploads;
        uint64_t bytes = 0, pinned = 0, gather_ns = 0;
    };
    bool enable_expert_dma(std::string& err, ExpertDma mode = ExpertDma::Blobs, bool measure = false);
    std::span<const core::VerifyDmaTotals> verify_dma_totals() const;
    const DmaStats* expert_dma() const;
    // Probe assertion over a completed run (counts by kind, no tail skip/refusal,
    // DMA groups agree and the full PCIe share). It is not a production invariant:
    // the production window only detects dispatch_.failed in verify().
    bool check_dispatch(int64_t windows, std::string& err) const;
    using Swap = core::async_promo::PromoSwap;
    bool enable_swaps(core::ExpertCache& cache, std::string& err);
    static bool plan_swaps(std::span<const float> usage, std::span<const int32_t> residency, SegmentRange range,
                           int64_t experts, int limit, bool multi, std::vector<Swap>& batch);
    bool queue_swaps(int limit, std::string& err, bool multi = false);
    std::span<const Swap> queued() const { return pending_; }
    size_t swap_map_bytes() const;
    bool resolve_swaps(bool publish, std::string& err, uint64_t* wait_ns = nullptr);
    // Zero the adaptive heat counters only. The cache slots and their residency stay in place:
    // the ExpertCache is a process-lifetime resource, and request boundaries may isolate its
    // heat memory, not refill the slots back to the initial ranking. Call only at a service
    // request boundary, after restart(), with no pending verify: if the cursor is not idle or
    // a verify's heat snapshot is still pending, this throws std::logic_error and changes nothing.
    void clear_heat();
    bool check_residency(std::span<const int32_t> expected, std::string& err) const;
    bool chain(SegmentWindow& tail, std::string& err);
    // After restoring the session, including its indexer, outside a pending window.
    bool resume(int64_t pos, std::string& err);
    // Service request-boundary restart. Unlike resume(), this is the one explicit path that also
    // repositions an adaptive (swap-enabled) window; it requires an idle window with no queued
    // swap. Non-service callers keep using resume(), whose adaptive guard is unchanged.
    bool restart(int64_t pos, std::string& err);
    bool cancel(const core::ConversationCheckpoint& prefix, std::string& err);
    bool idle() const { return cursor_.idle(); }
    int64_t position() const { return cursor_.position(); }
    bool verify(int64_t pos, std::span<const int32_t> tokens, std::span<const float> input,
                std::span<int32_t> predictions, std::string& err);
    // Only valid until commit. Packed [R for T][bo for T][inj for T].
    std::span<const float> output() const;
    bool copy_logits(int row, std::span<float> dst) const;
    bool commit(int64_t pos, int keep, std::string& err);

private:
    LayerSegment* seg_ = nullptr;
    const HandoffBuffer* native_input_ = nullptr;
    SegmentWindow* next_ = nullptr;
    WindowCursor cursor_{0};
    std::vector<int32_t> residency_;
    std::unique_ptr<core::DeviceArena> table_;
    core::ExpertDispatch dispatch_;
    struct DmaSource;
    std::unique_ptr<DmaSource> dma_;
    core::ExpertCache* adaptive_ = nullptr;
    std::vector<Swap> pending_;
    // dispatch_.usage at the start of the pending verify window, restored by cancel(); the
    // adaptive heat table belongs to the committed prefix, not to a rolled-back window.
    std::vector<float> prewindow_usage_;
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
    std::unique_ptr<cuda_provider::DeviceProviders> providers_;
#endif
    core::Verifier ver_;
};

}  // namespace strata::program
