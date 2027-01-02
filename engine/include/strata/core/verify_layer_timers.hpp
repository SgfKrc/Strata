// Per-source-layer verifier timing arrays for --measure-verify-layers.
// Header-only and vector-only so the accumulate/clear/merge/reject rules can be tested without CUDA.
// Values are double milliseconds: wait_ms mirrors Verifier::ms_wait (reported as
// layer_wait_ns / verify_layer_wait_ns); pool_ms mirrors Verifier::ms_pool (the host time after the
// layer doorbell, reported as layer_host_ns / verify_layer_pool_ns).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::core {

/// Closed per-layer accumulator. The two vectors always share one length while enabled; a zero
/// layer count or an explicit disable leaves both empty. add_wait/add_pool return false for an
/// out-of-range source layer without touching either vector, so the caller can close the
/// measurement instead of silently attributing the sample or breaking the scalar sum contract.
struct VerifyLayerTimers {
    bool enabled = false;
    std::vector<double> wait_ms;
    std::vector<double> pool_ms;

    /// Turn the accumulator off and release both arrays (the default, unmeasured state).
    void clear() {
        enabled = false;
        wait_ms.clear();
        pool_ms.clear();
    }

    /// Allocate n_layers zeros only while requested with a positive layer count. Any other call
    /// clears both vectors; disabled measurement never allocates them.
    void configure(bool on, int64_t n_layers) {
        if (!on || n_layers <= 0) {
            clear();
            return;
        }
        enabled = true;
        wait_ms.assign((size_t) n_layers, 0.0);
        pool_ms.assign((size_t) n_layers, 0.0);
    }

    /// Zero both arrays in place; the measured request baseline uses this.
    void reset() {
        std::fill(wait_ms.begin(), wait_ms.end(), 0.0);
        std::fill(pool_ms.begin(), pool_ms.end(), 0.0);
    }

    /// Accumulate one layer. Disabled is a no-op (true); enabled out-of-range is rejected (false).
    bool add_wait(int64_t layer, double ms) { return add(wait_ms, pool_ms, layer, ms); }
    bool add_pool(int64_t layer, double ms) { return add(pool_ms, wait_ms, layer, ms); }

    /// Merge another accumulator into this one. Success adds both arrays and zeroes the source
    /// arrays while keeping both accumulators enabled. If either side is disabled or the array
    /// lengths disagree, both sides are cleared and disabled so the caller never reports a
    /// per-layer sum that can disagree with its independently merged scalar ms_wait/ms_pool.
    bool merge_from(VerifyLayerTimers& o) {
        const bool same_shape = wait_ms.size() == pool_ms.size() &&
                                o.wait_ms.size() == o.pool_ms.size() &&
                                wait_ms.size() == o.wait_ms.size();
        if (!enabled && !o.enabled) {
            clear();
            o.clear();
            return false;
        }
        if (!enabled || !o.enabled || !same_shape) {
            clear();
            o.clear();
            return false;
        }
        for (size_t i = 0; i < wait_ms.size(); ++i) {
            wait_ms[i] += o.wait_ms[i];
            pool_ms[i] += o.pool_ms[i];
            o.wait_ms[i] = 0.0;
            o.pool_ms[i] = 0.0;
        }
        return true;
    }

private:
    bool add(std::vector<double>& target, const std::vector<double>& peer, int64_t layer, double ms) {
        if (!enabled) return true;
        if (layer < 0 || (size_t) layer >= target.size() || peer.size() != target.size()) return false;
        target[(size_t) layer] += ms;
        return true;
    }
};

}  // namespace strata::core

