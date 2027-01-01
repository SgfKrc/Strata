// Probe-side parity, page and snapshot-view helper checks. No device, model or file I/O.
// The pure protocol / window / segment planning rules live in segment_plan_test.cpp; this
// file keeps the coverage of the probe-only helpers that moved out of that test.
#include "strata/program/segment.hpp"
#include "strata/program/segment_wire.hpp"
#include "../../src/program/segment_probe.hpp"

#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace parity = strata::program::parity;

static int failures = 0;
static void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

static void check_pages() {
    strata::core::ConversationKv kv;
    kv.page_size = 4;
    kv.heads = 2;
    kv.head_dim = 1;
    std::vector<uint8_t> live;
    std::string err;
    for (int n : {1, 3, 4, 5, 7, 8, 2047, 2048, 2049}) {
        kv.cells = (n + 3) / 4 * 4;
        kv.k.resize((size_t) kv.cells * 4);
        kv.k.visit(0, kv.k.size(), [](uint8_t* p, size_t size, size_t off) {
            for (size_t i = 0; i < size; ++i) p[i] = (uint8_t) (off + i);
            return true;
        });
        std::vector<uint8_t> expected;
        for (int page = 0; page < kv.cells / 4; ++page)
            for (int head = 0; head < 2; ++head)
                for (int cell = 0; cell < 4 && page * 4 + cell < n; ++cell) {
                    const int offset = page * 16 + head * 8 + cell * 2;
                    expected.push_back((uint8_t) offset);
                    expected.push_back((uint8_t) (offset + 1));
                }
        expect(parity::live_kv(kv.k, kv, n, live, err) && live == expected, "exclude padding separately per head");
    }
    kv.k.pop_back();
    expect(!parity::live_kv(kv.k, kv, 2049, live, err), "truncated KV pool");
    kv.head_dim = INT64_MAX;
    expect(!parity::live_kv(kv.k, kv, 2049, live, err), "overflowing KV pool");
}

static void check_parity() {
    std::string err;
    parity::Result ref(5, 4, 2, true);
    auto& rows = ref.boundary;
    auto zero = [](float* p, size_t bytes) { std::memset(p, 0, bytes); return true; };
    expect(!rows.append(1, 4, zero, err) && !rows.append(0, 3, zero, err), "gap or short first chunk");
    expect(!rows.append(0, 4, [](float*, size_t) { return false; }, err), "failed residual copy");
    for (float bad : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        expect(!rows.append(0, 4, [bad](float* p, size_t) { p[0] = bad; return true; }, err), "non-finite rows");
        ref.logits = {1, bad};
        expect(!ref.predict(err), "non-finite logits");
    }
    expect(rows.append(0, 4, zero, err) && !ref.complete(err), "missing tail");
    expect(!rows.append(0, 4, zero, err) && !rows.append(4, 2, zero, err), "overlap or excess rows");
    expect(rows.append(4, 1, zero, err) && !rows.append(5, 1, zero, err), "4+1 exactly once");
    ref.output = rows;
    ref.state.push_back({3, "K", {1, 2, 3}});
    ref.logits = {0, 2, 2};
    expect(ref.predict(err) && ref.greedy == 1 && parity::compare(ref, ref, err), "equal results and first max tie");
    auto mismatch = [&](auto mutate, const char* where) {
        auto got = ref;
        mutate(got);
        expect(!parity::compare(ref, got, err) && err.find(where) != std::string::npos, where);
    };
    mismatch([](auto& r) { r.output.next--; }, "incomplete residual");
    mismatch([](auto& r) { r.boundary.data[8] = -0.0f; }, "boundary row 4");
    mismatch([](auto& r) { r.output.data[3] = 1; }, "output row 1");
    mismatch([](auto& r) { r.state.clear(); }, "state tensor count");
    mismatch([](auto& r) { r.state[0].layer++; }, "expected layer 3 K");
    mismatch([](auto& r) { r.state[0].bytes[1] ^= 1; }, "layer 3 K byte 1");
    mismatch([](auto& r) { r.logits[0] = 1; }, "logits"); // greedy unchanged
    mismatch([](auto& r) { r.greedy++; }, "greedy ID");
}

static void check_snapshot_views() {
    using strata::core::SessionIdentityBuilder;
    strata::core::ConversationCheckpoint saved;
    saved.gdn = {1, 2, 3, 4};
    saved.tails = {10, 11};
    SessionIdentityBuilder direct(42), owned(42);
    parity::SnapshotCapture views{saved, true, &direct}, copies{saved, true, nullptr};
    parity::Result streamed(0, 1, 1, false), retained(0, 1, 1, false);
    auto capture = [&](parity::Result& out, parity::SnapshotCapture& target) {
        parity::capture_field(out, &target, 2, "gdn", std::span(saved.gdn).subspan(1, 2));
        const auto first = out.state.size();
        out.state.push_back({3, "K", {5, 6}});
        out.state.push_back({3, "V", {7, 8}});
        out.state.push_back({3, "pooled", {9}});
        target.observe_kv(std::span(out.state).subspan(first));
        parity::capture_field(out, &target, 3, "tail", saved.tails);
    };
    capture(retained, copies);
    capture(streamed, views);
    expect(streamed.state.size() == 3 && streamed.state.front().name == "K" && streamed.state.back().name == "pooled",
           "views retain only the materialized KV and pooled rows");
    parity::Result reference(0, 1, 1, false);
    parity::capture_field(reference, nullptr, 2, "gdn", saved.gdn);
    saved.gdn[1] ^= 1;
    saved.tails.clear();
    streamed.state.clear();
    for (const auto& tensor : retained.state) parity::observe(owned, tensor);
    expect(reference.state.size() == 1 && reference.state.front().bytes[1] == 2 && retained.state.size() == 5 &&
           retained.state.front().bytes[0] == 2 && retained.state.back().bytes.size() == 2,
           "parity keeps independent copies");
    expect(direct.digest() == owned.digest(), "views consume checkpoint and live KV in source order");
    expect(views.copy_bytes == 0 && views.copy_ns == 0 && views.view_bytes == 4 &&
           copies.copy_bytes == 4 && copies.view_bytes == 0, "exclude KV from checkpoint copy accounting");
}


int main() {
    check_pages();
    check_parity();
    check_snapshot_views();
    if (failures != 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("segment_probe_test: all checks passed\n");
    return 0;
}
