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

int main() {
    SegmentWindow window;
    std::string err;
    expect(window.idle() && window.position() == 0, "a fresh window is idle at position 0");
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
