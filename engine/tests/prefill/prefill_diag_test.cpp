// prefill_diag.hpp: H1/M7 diagnostic boundary - observer scope/fields, pin failure double, flow target parsing
// and the layer-major prefetch stage prerequisite.  Header-only, no GPU.
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "strata/prefill/prefill_diag.hpp"

using strata::prefill::LmFlowSpec;
using strata::prefill::LmLayer;
using strata::prefill::LmPrefetch;
using strata::prefill::PinFault;
using strata::prefill::PrefillDiag;
using strata::prefill::lm_previous_prefetch_stage;
using strata::prefill::parse_lm_flow;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    // M7: STRATA_LM_FLOW is resolved at init; empty/unset disabled, "1" stderr, anything else a file.
    {
        const LmFlowSpec none = parse_lm_flow(nullptr);
        CHECK(!none.enabled && !none.to_stderr && none.path.empty());
        const LmFlowSpec empty = parse_lm_flow("");
        CHECK(!empty.enabled);
        const LmFlowSpec err = parse_lm_flow("1");
        CHECK(err.enabled && err.to_stderr && err.path.empty());
        const LmFlowSpec file = parse_lm_flow("C:/tmp/lm.jsonl");
        CHECK(file.enabled && !file.to_stderr && file.path == "C:/tmp/lm.jsonl");
    }
    // M7: Previous prefetch requires one external layer-major stage walk, never a successor chain or a
    // non-external stage (the first external stage hands rows out; a later one reads them from its host buffer).
    CHECK(lm_previous_prefetch_stage(false, 0, true));    // external head
    CHECK(!lm_previous_prefetch_stage(false, 0, false));  // single full-model Prefill
    CHECK(!lm_previous_prefetch_stage(true, 0, true));    // native split's head (successor object)
    CHECK(!lm_previous_prefetch_stage(true, 3, false));   // native split's tail (successor object)
    CHECK(lm_previous_prefetch_stage(false, 3, false));   // external tail
    CHECK(!lm_previous_prefetch_stage(false, 3, true));   // a later stage with a hand-off is not external

    // The object with no fields set changes nothing; the probe installs it explicitly.
    {
        PrefillDiag d;
        CHECK(d.observe_before_layer == -1);
        CHECK(d.lm_prefetch == LmPrefetch::Default);
        CHECK(d.observe == 0 && !d.observes(PrefillDiag::ObserveStaged) && !d.observes(PrefillDiag::ObserveLayerMajor));
        CHECK(!d.refuses_pin(PrefillDiag::PinnedAlloc::RoutingTables));
        CHECK(!d.refuses_pin(PrefillDiag::PinnedAlloc::ResidualRows));
        CHECK(d.lm_flow.empty() && !d.on_layer && !d.on_layer_rows && !d.fail_pin);
    }
    // One observer callback, two explicit walk scopes: installing LayerMajor does not turn Staged on.
    {
        PrefillDiag d;
        int calls = 0;
        int64_t layer = 0, pos = 0, capacity = 0;
        bool device = false;
        size_t early_reads = 0, uploads = 0;
        uint64_t early = 0, demand = 0, drain = 0;
        d.on_layer = [&](LmLayer&& r) {
            ++calls;
            layer = r.layer; pos = r.pos; capacity = r.capacity; device = r.device_rows;
            early_reads = r.early_reads.size(); uploads = r.uploads.size();
            early = r.early_wait_ns; demand = r.demand_wait_ns; drain = r.drain_ns;
        };
        CHECK(!d.observes(PrefillDiag::ObserveStaged));
        d.observe = PrefillDiag::ObserveLayerMajor;
        CHECK(d.observes(PrefillDiag::ObserveLayerMajor) && !d.observes(PrefillDiag::ObserveStaged));
        d.observe |= PrefillDiag::ObserveStaged;
        CHECK(d.observes(PrefillDiag::ObserveLayerMajor) && d.observes(PrefillDiag::ObserveStaged));
        LmLayer record{2, 3, 8, true, {1, 2}, {0.5f, 0.25f}, {{3, 1234}}, {{3, true}}, 5, 6, 7};
        d.on_layer(std::move(record));
        CHECK(calls == 1 && layer == 2 && pos == 3 && capacity == 8 && device);
        CHECK(uploads == 1 && early_reads == 1);
        CHECK(early == 5 && demand == 6 && drain == 7);
        LmLayer defaults{1, 2, 4, false, {}, {}, {}};
        CHECK(defaults.early_reads.empty() && defaults.early_wait_ns == 0 &&
              defaults.demand_wait_ns == 0 && defaults.drain_ns == 0);
        PrefillDiag no_callback;
        no_callback.observe = PrefillDiag::ObserveStaged | PrefillDiag::ObserveLayerMajor;
        CHECK(!no_callback.observes(PrefillDiag::ObserveStaged));
    }
    // Failure injection is a callback on the diagnostic object, not a production argument.
    {
        PrefillDiag d;
        d.set_pin_fault(PinFault::Tables);
        CHECK(d.refuses_pin(PrefillDiag::PinnedAlloc::RoutingTables));
        CHECK(!d.refuses_pin(PrefillDiag::PinnedAlloc::ResidualRows));
        d.set_pin_fault(PinFault::Rows);
        CHECK(!d.refuses_pin(PrefillDiag::PinnedAlloc::RoutingTables));
        CHECK(d.refuses_pin(PrefillDiag::PinnedAlloc::ResidualRows));
        d.set_pin_fault(PinFault::None);
        CHECK(!d.refuses_pin(PrefillDiag::PinnedAlloc::RoutingTables));
        CHECK(!d.refuses_pin(PrefillDiag::PinnedAlloc::ResidualRows));
        d.fail_pin = [](PrefillDiag::PinnedAlloc alloc) { return alloc == PrefillDiag::PinnedAlloc::ResidualRows; };
        CHECK(!d.refuses_pin(PrefillDiag::PinnedAlloc::RoutingTables));
        CHECK(d.refuses_pin(PrefillDiag::PinnedAlloc::ResidualRows));
        d.fail_pin = nullptr;
        CHECK(!d.refuses_pin(PrefillDiag::PinnedAlloc::ResidualRows));
    }
    // A reused Prefill can be reconfigured between inits: the mode and flow target are object state.
    {
        PrefillDiag d;
        d.lm_prefetch = LmPrefetch::Previous;
        d.lm_flow = "first.jsonl";
        CHECK(d.lm_prefetch == LmPrefetch::Previous && parse_lm_flow(d.lm_flow.c_str()).path == "first.jsonl");
        d.lm_prefetch = LmPrefetch::All;
        d.lm_flow = "1";
        CHECK(d.lm_prefetch == LmPrefetch::All && parse_lm_flow(d.lm_flow.c_str()).to_stderr);
        d.lm_flow.clear();
    }

    if (failed) { std::fprintf(stderr, "prefill_diag_test: %d failed\n", failed); return 1; }
    std::printf("prefill_diag_test: ok\n");
    return 0;
}
