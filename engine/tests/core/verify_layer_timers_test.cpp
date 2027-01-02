// CPU-only unit checks for the vector-only per-layer verifier timing helper.
#include "strata/core/verify_layer_timers.hpp"

#include <cstdio>

using strata::core::VerifyLayerTimers;

static int failures = 0;

static void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

static bool all_zero(const std::vector<double>& v) {
    for (double x : v)
        if (x != 0.0) return false;
    return true;
}

static bool clear_and_disabled(const VerifyLayerTimers& t) {
    return !t.enabled && t.wait_ms.empty() && t.pool_ms.empty();
}

int main() {
    VerifyLayerTimers t;
    expect(clear_and_disabled(t), "fresh helper is disabled and unallocated");
    expect(t.add_wait(-1, 5.0) && t.add_pool(3, 7.0) && clear_and_disabled(t),
           "disabled add is a no-op without allocation");
    t.configure(false, 40);
    expect(clear_and_disabled(t), "configure(false) leaves no arrays");
    t.configure(true, 0);
    expect(clear_and_disabled(t), "zero layer count does not allocate");
    t.configure(true, 4);
    expect(t.enabled && t.wait_ms.size() == 4 && t.pool_ms.size() == 4 && all_zero(t.wait_ms) &&
           all_zero(t.pool_ms), "configure(true, 4) allocates four zero layers");
    expect(t.add_wait(2, 1.5) && t.add_wait(2, 0.5) && t.add_pool(2, 2.0) && t.add_pool(3, 4.0),
           "in-range wait/pool updates accepted");
    expect(t.wait_ms[2] == 2.0 && t.wait_ms[3] == 0.0 && t.pool_ms[2] == 2.0 && t.pool_ms[3] == 4.0,
           "accumulates into the matching source layer");
    const auto wait_before = t.wait_ms;
    const auto pool_before = t.pool_ms;
    expect(!t.add_wait(-1, 1.0) && !t.add_wait(4, 1.0) && !t.add_pool(-1, 1.0) &&
           !t.add_pool(4, 1.0), "negative and past-end layers are rejected explicitly");
    expect(t.wait_ms == wait_before && t.pool_ms == pool_before,
           "rejected updates leave both vectors unchanged");
    t.reset();
    expect(t.enabled && t.wait_ms.size() == 4 && t.pool_ms.size() == 4 && all_zero(t.wait_ms) &&
           all_zero(t.pool_ms), "reset zeros both arrays in place");

    t.configure(true, 4);
    expect(t.add_wait(1, 1.25) && t.add_pool(1, 2.5), "prepare destination");
    VerifyLayerTimers o;
    o.configure(true, 4);
    expect(o.add_wait(1, 0.75) && o.add_pool(2, 3.0), "prepare source");
    expect(t.merge_from(o), "equal enabled shapes merge");
    expect(t.wait_ms[1] == 2.0 && t.wait_ms[2] == 0.0 && t.pool_ms[1] == 2.5 && t.pool_ms[2] == 3.0,
           "merge sums both arrays by layer");
    expect(o.enabled && o.wait_ms.size() == 4 && o.pool_ms.size() == 4 && all_zero(o.wait_ms) &&
           all_zero(o.pool_ms), "merge keeps source enabled and clears its arrays");

    VerifyLayerTimers a, b;
    a.configure(true, 4);
    expect(a.add_wait(0, 1.0) && a.add_pool(0, 1.0), "prepare enabled side");
    b.configure(false, 4);
    expect(!a.merge_from(b), "merge rejects a disabled peer");
    expect(clear_and_disabled(a) && clear_and_disabled(b),
           "disabled-peer merge clears and disables both sides");

    a.configure(false, 4);
    b.configure(true, 4);
    expect(b.add_wait(0, 1.0), "prepare enabled source with disabled destination");
    expect(!a.merge_from(b), "merge rejects a disabled destination");
    expect(clear_and_disabled(a) && clear_and_disabled(b),
           "disabled-destination merge clears and disables both sides");

    a.configure(true, 4);
    expect(a.add_wait(0, 1.0), "prepare four-layer side");
    b.configure(true, 5);
    expect(b.add_pool(0, 1.0), "prepare five-layer side");
    expect(!a.merge_from(b), "merge rejects mismatched vector lengths");
    expect(clear_and_disabled(a) && clear_and_disabled(b),
           "length mismatch clears and disables both sides");

    a.configure(false, 4);
    b.configure(false, 4);
    expect(!a.merge_from(b) && clear_and_disabled(a) && clear_and_disabled(b),
           "two disabled sides remain clear after merge");

    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("verify_layer_timers_test: all checks passed\n");
    return 0;
}
