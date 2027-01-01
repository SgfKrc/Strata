// include/strata/prefill/prefill_diag.hpp - H1/M7: the boundary between Prefill and probe/test diagnostics.
//
// Prefill keeps one optional PrefillDiag pointer (Prefill::set_diag); a caller that installs none gets the
// production path unchanged.  The probe owns the object: observation callbacks, the research prefetch mode,
// failure injection for the layer-major pinned host allocations and the layer-major flow sink all live here,
// not in the production prefill.hpp signatures or in Prefill's hot path.
#pragma once

#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace strata::prefill {

/// Layer-major expert prefetch research mode (--expert-prefetch); Default leaves the production rule alone.
enum class LmPrefetch { Default, Demand, All, Previous };

/// One layer's observation record, shared by the staged (run_impl) and layer-major (lm_run) walks.
struct LmLayer {
    int64_t layer, pos, capacity;
    bool device_rows;
    std::vector<int32_t> ids;
    std::vector<float> weights;
    std::vector<std::pair<int32_t, size_t>> uploads;
    std::vector<std::pair<int32_t, bool>> early_reads{};
    uint64_t early_wait_ns = 0, demand_wait_ns = 0, drain_ns = 0;
};

/// Probe option --fail-tail-pin: None = the real pinned allocations decide.
enum class PinFault { None, Tables, Rows };

/// STRATA_LM_FLOW=<path|1>: resolved once in Prefill::init (never a static local first-call capture).
struct LmFlowSpec {
    bool enabled = false;
    bool to_stderr = false;
    std::string path;
};
inline LmFlowSpec parse_lm_flow(const char* value) {
    LmFlowSpec spec;
    if (value == nullptr || value[0] == '\0') return spec;
    spec.enabled = true;
    if (std::strcmp(value, "1") == 0) spec.to_stderr = true;
    else spec.path = value;
    return spec;
}

/// M7: LmPrefetch::Previous requires one external layer-major hand-off stage walk and never a multi-prompt
/// (run_multi) read.  Prefill::init checks this before it allocates the second stager: no successor object;
/// the first stage hands rows out through set_external_handoff, a later stage reads them from its host buffer.
inline bool lm_previous_prefetch_stage(bool has_successor, int64_t stage_begin, bool has_external_handoff) {
    if (has_successor) return false;
    return stage_begin == 0 ? has_external_handoff : !has_external_handoff;
}

/// The one diagnostic object a probe or test driver installs on a Prefill (Prefill::set_diag).  Fields are
/// read at Prefill::init and during the walks; an installed object with all fields at their defaults changes
/// nothing.  Incompatible settings are refused by Prefill::init, not silently given another meaning.
class PrefillDiag {
public:
    /// Which walk may invoke `on_layer`: a probe sets only the bits that match its path, so installing a
    /// layer-major observer does not silently turn the staged observer on (and vice versa).
    enum Observe : unsigned { ObserveStaged = 1u, ObserveLayerMajor = 2u };

    /// The layer-major walk's pinned host allocations that a test double can refuse.
    enum class PinnedAlloc { RoutingTables, ResidualRows };

    /// Diagnostic only: observe all FP32 streams at this layer input (same semantics as before).
    int64_t observe_before_layer = -1;
    std::function<bool(const float* R_rows, int64_t T, int64_t pos0, std::string& err)> on_layer_rows;

    /// Single layer observer for both whatever walk(s) `observe` selects; the record fields are unchanged.
    std::function<void(LmLayer&&)> on_layer;
    unsigned observe = 0;
    bool observes(Observe walk) const { return (observe & (unsigned) walk) != 0 && (bool) on_layer; }

    /// Research prefetch mode (Default: the production rule, including STRATA_LM_PREFETCH at init).
    LmPrefetch lm_prefetch = LmPrefetch::Default;

    /// Explicit layer-major flow sink; empty: STRATA_LM_FLOW is read at each Prefill::init.
    std::string lm_flow;

    /// Failure injection: returns true to refuse that pinned allocation (unset: the real allocation decides).
    std::function<bool(PinnedAlloc)> fail_pin;
    bool refuses_pin(PinnedAlloc alloc) const { return fail_pin && fail_pin(alloc); }
    void set_pin_fault(PinFault fault) {
        fail_pin = nullptr;
        if (fault == PinFault::None) return;
        fail_pin = [fault](PinnedAlloc alloc) {
            return (fault == PinFault::Tables && alloc == PinnedAlloc::RoutingTables) ||
                   (fault == PinFault::Rows && alloc == PinnedAlloc::ResidualRows);
        };
    }
};

}  // namespace strata::prefill
