// CPU-only guard checks for SegmentWindow's gating contract. No device or model I/O: every
// call here must reject before touching CUDA, so a fresh window's failure messages stay defined.
#include "strata/program/segment_window.hpp"

#include <cstdio>
#include <string>

using strata::core::ExpertCache;
using strata::program::SegmentWindow;

static_assert(strata::program::kSwapInterval == 4, "F11 and the fixed-GPU service share the swap cadence");

static int failures = 0;
static void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

static bool failed_with(const std::string& got, const std::string& want, const char* what) {
    const bool ok = got.find(want) != std::string::npos;
    if (!ok) std::printf("FAIL: %s got '%s'\n", what, got.c_str());
    return ok;
}

static void check_swap_plan() {
    const std::vector<float> heat{0, 0, 9, 9, 9, 9, 0, 0, 2, 4, 4, 3, 1, 2, 0, 5, 2, 1};
    const std::vector<int32_t> slots{0, 1, -1, -1, -1, -1, 5, 4, 3, -1, -1, -1, 8, 7, 6, -1, -1, -1};
    std::vector<SegmentWindow::Swap> batch;
    const auto plan = [&](int limit, bool multi) {
        return SegmentWindow::plan_swaps(heat, slots, {1, 3}, 6, limit, multi, batch);
    };
    expect(plan(5, false) && batch.size() == 2 && batch[0].layer == 2 && batch[0].gain == 5 &&
           batch[1].layer == 1 && batch[1].in_e == 3 && batch[1].out_e == 0, "single winner per layer");
    expect(plan(5, true) && batch.size() == 3 && batch[0].slot == 6 && batch[1].slot == 5 &&
           batch[2].slot == 4 && batch[2].in_e == 4 && batch[2].out_e == 1 && batch[2].out_layer == 1,
           "multi pairs distinct slots in heat and ID order, stops below the margin");
    expect(plan(2, true) && batch.size() == 2 && batch[0].slot == 6 && batch[1].slot == 5,
           "segment limit cuts across layers and ties");
    expect(!plan(0, true) && batch.empty(), "reject a zero budget without leaving a stale plan");
    expect(!SegmentWindow::plan_swaps(heat, slots, {0, 4}, 6, 1, true, batch), "reject truncated heat");
    expect(SegmentWindow::plan_swaps(std::vector<float>(heat.size(), 1), slots, {0, 3}, 6, 2, true, batch)
           && batch.empty(), "one use never promotes a candidate");
}

int main() {
    check_swap_plan();
    SegmentWindow window;
    std::string err;
    expect(window.idle() && window.position() == 0, "a fresh window is idle at position 0");
    expect(window.verify_layer_wait_ms().empty() && window.verify_layer_pool_ms().empty(),
           "layer timing arrays stay unallocated while the measurement is off");
    window.reset_verify_layer_timers();
    window.set_measure_verify_layers(true);
    expect(window.verify_layer_wait_ms().empty() && window.verify_layer_pool_ms().empty(),
           "layer timing arrays allocate only in init");
    window.set_measure_verify_layers(false);
    expect(!window.enable_expert_dma(err) &&
           failed_with(err, "window: expert DMA needs", "DMA gate rejects an unbound window"),
           "DMA gate rejects an unbound window");
    ExpertCache cache;
    expect(!window.enable_swaps(cache, err) &&
           failed_with(err, "window: swaps need a fresh standalone cache", "swap gate rejects an unbound window"),
           "swap gate rejects an unbound window");
    expect(!window.queue_swaps(1, err) &&
           failed_with(err, "window: invalid swap budget or cache", "queue rejects a window without swaps"),
           "queue rejects a window without swaps");
    expect(!window.check_dispatch(1, err) &&
           failed_with(err, "window: dispatch check requires a completed run", "dispatch check rejects an unbound window"),
           "dispatch check rejects an unbound window");
    expect(!window.check_residency({}, err) &&
           failed_with(err, "window: unexpected host residency", "residency check rejects an unbound window"),
           "residency check rejects an unbound window");
    SegmentWindow other;
    expect(!window.chain(other, err) &&
           failed_with(err, "window: incompatible native chain", "chain rejects an unbound window"),
           "chain rejects an unbound window");
    expect(!window.verify(0, {}, {}, {}, err) &&
           failed_with(err, "window: invalid input", "verify rejects an unbound window"),
           "verify rejects an unbound window");
    expect(!window.restart(0, err) &&
           failed_with(err, "window: cannot restart", "restart rejects an unbound window"),
           "restart rejects an unbound window");
    // An unbound window is idle and has no pending verify heat snapshot: clear_heat is a no-op.
    // (A non-idle/pending window requires a bound GPU segment, so only this path is unit-tested.)
    window.clear_heat();
    window.clear_heat();
    expect(window.idle() && window.position() == 0, "clear_heat leaves an idle unbound window unchanged");
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("segment_window_gate_test: all checks passed\n");
    return 0;
}
