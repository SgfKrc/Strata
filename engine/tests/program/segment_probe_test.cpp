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

static void fill_buffer(strata::core::ConversationBuffer& b, size_t bytes, uint8_t salt) {
    b.resize(bytes);
    const bool ok = b.visit(0, bytes, [salt](uint8_t* p, size_t n, size_t off) {
        for (size_t i = 0; i < n; ++i) {
            const size_t pos = off + i;
            p[i] = (uint8_t) (salt + pos * 13 + pos / 251);
        }
        return true;
    });
    expect(ok, "fill test buffer");
}

static void check_bytes_stream() {
    using strata::core::SessionIdentityBuilder;
    std::vector<uint8_t> data(200);
    for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t) (i * 37 + 11);
    for (size_t len : {size_t(0), size_t(1), size_t(17), size_t(31), size_t(32), size_t(33), size_t(37),
                       size_t(64), size_t(199), size_t(200)}) {
        SessionIdentityBuilder expected(123);
        expected.bytes("payload", data.data(), len);
        for (size_t cut : {size_t(1), size_t(7), size_t(31), size_t(32), size_t(33), len ? len : size_t(1)}) {
            SessionIdentityBuilder got(123);
            const bool ok = got.bytes_stream("payload", len, [&](const SessionIdentityBuilder::ByteSink& sink) {
                for (size_t at = 0; at < len;) {
                    const size_t end = std::min(len, at + cut);
                    if (!sink(data.data() + at, end - at)) return false;
                    at = end;
                }
                return true;
            });
            expect(ok && got.digest() == expected.digest(), "bytes_stream matches bytes() at fixed chunk size");
        }
        for (size_t cut = 0; cut <= len; ++cut) {
            SessionIdentityBuilder got(123);
            const bool ok = got.bytes_stream("payload", len, [&](const SessionIdentityBuilder::ByteSink& sink) {
                if (cut && !sink(data.data(), cut)) return false;
                if (len > cut && !sink(data.data() + cut, len - cut)) return false;
                return true;
            });
            expect(ok && got.digest() == expected.digest(), "bytes_stream matches bytes() at every split boundary");
        }
    }
    using Sink = SessionIdentityBuilder::ByteSink;
    SessionIdentityBuilder a(9), b(9), c(9), d(9), e(9);
    a.bytes("K", data.data(), 5);
    b.bytes("V", data.data(), 5);
    c.bytes("K", data.data() + 1, 5);
    d.i64("K", 5);
    e.bytes_stream("K", 5, [&](const Sink& sink) { return sink(data.data(), 5); });
    expect(e.digest() == a.digest(), "bytes_stream encodes tag, type and length like bytes()");
    expect(a.digest() != b.digest() && a.digest() != c.digest() && a.digest() != d.digest(),
           "tag, payload and type are part of the streamed field header");
    SessionIdentityBuilder short_feed(5), split_feed(5), long_feed(5);
    expect(!short_feed.bytes_stream("payload", 10, [&](const Sink& sink) { return sink(data.data(), 9); }),
           "bytes_stream rejects a short feed");
    expect(!split_feed.bytes_stream("payload", 10, [&](const Sink& sink) {
               sink(data.data(), 9);
               return false;
           }), "bytes_stream rejects a failed feed");
    expect(!long_feed.bytes_stream("payload", 10, [&](const Sink& sink) {
               sink(data.data(), 11);
               return true;
           }), "bytes_stream rejects an overlong piece");
}

static void check_stream_kv() {
    using strata::core::SessionIdentityBuilder;
    strata::core::ConversationCheckpoint saved;
    std::string err;
    for (int n : {1, 3, 4, 5, 7, 8, 2047, 2048, 2049}) {
        SessionIdentityBuilder expected(77), streamed(77), wrong(77);
        parity::SnapshotCapture target{saved, true, &streamed};
        parity::SnapshotReadStats detail;
        target.detail = &detail;
        bool ok = true;
        for (int64_t layer : {4, 8}) {
            strata::core::ConversationKv kv;
            kv.page_size = 4; kv.heads = 2; kv.head_dim = 3; kv.cells = (n + 3) / 4 * 4;
            kv.pooled_rows = n / 4 + 1; kv.idx_dim = 2;
            const size_t part = (size_t) kv.cells * (size_t) kv.heads * (size_t) kv.head_dim * sizeof(uint16_t);
            const size_t pooled = (size_t) kv.pooled_rows * (size_t) kv.idx_dim * sizeof(float);
            fill_buffer(kv.k, part, (uint8_t) (10 + layer));
            fill_buffer(kv.v, part, (uint8_t) (40 + layer));
            fill_buffer(kv.pooled, pooled, (uint8_t) (70 + layer));
            std::vector<uint8_t> k_bytes, v_bytes, pooled_bytes(pooled);
            if (!parity::live_kv(kv.k, kv, n, k_bytes, err) || !parity::live_kv(kv.v, kv, n, v_bytes, err) ||
                (pooled && !kv.pooled.read(pooled_bytes.data(), 0, pooled))) {
                ok = false;
                break;
            }
            parity::observe(expected, layer, "K", k_bytes);
            parity::observe(expected, layer, "V", v_bytes);
            parity::observe(expected, layer, "pooled", pooled_bytes);
            if (!target.stream_kv(layer, kv, n, err)) {
                ok = false;
                break;
            }
            // A different field order (K, pooled, V) must not hash the same.
            parity::observe(wrong, layer, "K", k_bytes);
            parity::observe(wrong, layer, "pooled", pooled_bytes);
            parity::observe(wrong, layer, "V", v_bytes);
        }
        expect(ok && expected.digest() == streamed.digest(),
               "streamed KV hash equals live_kv+observe for K/V/pooled in layer order");
        expect(target.view_bytes == 0 && target.copy_bytes == 0 && target.copy_ns == 0,
               "streamed KV does not enter checkpoint copy/view accounting");
        expect(detail.kv_live_bytes == 2 * 2 * (size_t) n * 2 * 3 * sizeof(uint16_t),
               "two layers of streamed K and V exclude page padding and pooled rows");
        expect(wrong.digest() != expected.digest(), "K/V/pooled tag order changes the digest");
    }
    strata::core::ConversationCheckpoint saved2;
    SessionIdentityBuilder direct2(1);
    parity::SnapshotCapture target{saved2, true, &direct2};
    parity::SnapshotReadStats detail;
    target.detail = &detail;
    strata::core::ConversationKv broken;
    broken.page_size = 4; broken.heads = 2; broken.head_dim = 3; broken.cells = 4; broken.pooled_rows = 2;
    broken.idx_dim = 2;
    fill_buffer(broken.k, (size_t) broken.cells * broken.heads * broken.head_dim * 2 - 1, 1);
    fill_buffer(broken.v, (size_t) broken.cells * broken.heads * broken.head_dim * 2, 2);
    fill_buffer(broken.pooled, (size_t) broken.pooled_rows * broken.idx_dim * 4, 3);
    expect(!target.stream_kv(4, broken, 1, err), "streamed KV rejects a truncated KV pool");
    expect(!detail.kv_live_bytes, "invalid KV contributes no live bytes");
}
static void check_kv_buffer_reuse() {
    strata::core::ConversationKv reused;
    for (size_t len : {size_t(1), size_t(4), size_t(5), size_t(8), size_t(2047), size_t(2048), size_t(2049), size_t(3)}) {
        const size_t part = ((len + 3) / 4) * 8;
        const size_t pooled = (len / 4 + 1) * 12;
        fill_buffer(reused.k, part, 1);
        fill_buffer(reused.v, part, 2);
        fill_buffer(reused.pooled, pooled, 3);
        strata::core::ConversationKv fresh;
        fill_buffer(fresh.k, part, 1);
        fill_buffer(fresh.v, part, 2);
        fill_buffer(fresh.pooled, pooled, 3);
        expect(reused.k == fresh.k && reused.v == fresh.v && reused.pooled == fresh.pooled,
               "reused KV buffers hold the bytes a fresh local save writes");
    }
    strata::core::ConversationBuffer buffer;
    fill_buffer(buffer, 16, 9);
    const auto before = buffer;
    buffer.resize(16);
    expect(buffer == before, "same-size resize of a reused KV buffer does not zero-fill");
    strata::core::ConversationBuffer zeroed;
    zeroed.resize(16);
    expect(!(zeroed == before), "a fresh KV buffer is zero-filled on its first resize");
}

static void check_deferred_hash_ops() {
    using strata::core::SessionIdentityBuilder;
    strata::core::ConversationCheckpoint saved;
    std::vector<uint8_t> gdn(137), ple(19);
    for (size_t i = 0; i < gdn.size(); ++i) gdn[i] = (uint8_t) (i * 29 + 3);
    for (size_t i = 0; i < ple.size(); ++i) ple[i] = (uint8_t) (i * 17 + 7);
    parity::Result out(0, 1, 1, false);
    std::vector<parity::SnapshotHashOp> ops;
    parity::SnapshotCapture deferred{saved, true, nullptr};
    deferred.deferred = &ops;
    parity::capture_field(out, &deferred, 3, "gdn", gdn);
    parity::capture_field(out, &deferred, 1, "ple", ple);
    expect(out.state.empty() && ops.size() == 2 && deferred.copy_bytes == 0 &&
           deferred.view_bytes == gdn.size() + ple.size(),
           "deferred capture records field descriptors without copying or hashing");

    strata::core::ConversationKv kv;
    kv.page_size = 4; kv.heads = 2; kv.head_dim = 3; kv.pooled_rows = 2; kv.idx_dim = 2; kv.cells = 4;
    const size_t part = (size_t) kv.cells * kv.heads * kv.head_dim * sizeof(uint16_t);
    const size_t pooled = (size_t) kv.pooled_rows * kv.idx_dim * sizeof(float);
    fill_buffer(kv.k, part, 11);
    fill_buffer(kv.v, part, 41);
    fill_buffer(kv.pooled, pooled, 71);
    const int64_t n = 3;
    std::vector<uint8_t> k_bytes, v_bytes, pooled_bytes(pooled);
    std::string err;
    if (!parity::live_kv(kv.k, kv, n, k_bytes, err) || !parity::live_kv(kv.v, kv, n, v_bytes, err) ||
        !kv.pooled.read(pooled_bytes.data(), 0, pooled)) {
        ++failures;
        std::printf("FAIL: deferred hash KV fixture could not be materialized\n");
        return;
    }
    parity::SnapshotHashOp kv_op;
    kv_op.streamed_kv = true; kv_op.layer = 4; kv_op.kv = &kv; kv_op.n = n;
    ops.push_back(kv_op);

    SessionIdentityBuilder expected(55), replayed(55);
    parity::observe(expected, 3, "gdn", gdn);
    parity::observe(expected, 1, "ple", ple);
    parity::observe(expected, 4, "K", k_bytes);
    parity::observe(expected, 4, "V", v_bytes);
    parity::observe(expected, 4, "pooled", pooled_bytes);
    for (const auto& op : ops) {
        if (op.streamed_kv) {
            expect(parity::hash_snapshot_kv(replayed, op.layer, *op.kv, op.n, err),
                   "deferred worker hashes a KV descriptor");
        } else {
            parity::observe(replayed, op.layer, op.name, {op.data, op.size});
        }
    }
    expect(replayed.digest() == expected.digest(),
           "deferred field and KV descriptors replay the synchronous digest in order");
}

static void check_snapshot_views() {
    using strata::core::SessionIdentityBuilder;
    strata::core::ConversationCheckpoint saved;
    saved.gdn = {1, 2, 3, 4};
    saved.tails = {10, 11};
    SessionIdentityBuilder direct(42), owned(42);
    parity::SnapshotCapture views{saved, true, &direct}, copies{saved, true, nullptr};
    parity::Result streamed(0, 1, 1, false), retained(0, 1, 1, false);
    parity::capture_field(streamed, &views, 2, "gdn", std::span(saved.gdn).subspan(1, 2));
    parity::capture_field(retained, &copies, 2, "gdn", std::span(saved.gdn).subspan(1, 2));
    expect(streamed.state.empty() && retained.state.size() == 1 && retained.state.front().bytes.size() == 2,
           "views do not materialize checkpoint fields; copies keep independent bytes");
    for (const auto& tensor : retained.state) parity::observe(owned, tensor);
    expect(direct.digest() == owned.digest(), "views consume checkpoint fields in source order");
    saved.gdn[1] ^= 1;
    saved.tails.clear();
    parity::capture_field(streamed, &views, 3, "tail", saved.tails);
    expect(retained.state.size() == 1 && retained.state.front().bytes[0] == 2,
           "parity keeps independent copies of checkpoint bytes");
    expect(views.copy_bytes == 0 && views.copy_ns == 0 && views.view_bytes == 2 &&
           copies.copy_bytes == 2 && copies.view_bytes == 0,
           "exclude KV from checkpoint copy/view accounting");
}
int main() {
    check_pages();
    check_parity();
    check_bytes_stream();
    check_stream_kv();
    check_deferred_hash_ops();
    check_kv_buffer_reuse();
    check_snapshot_views();
    if (failures != 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("segment_probe_test: all checks passed\n");
    return 0;
}
