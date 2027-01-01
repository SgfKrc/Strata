// Segment planning and probe comparisons. No device, model or file I/O.
#include "strata/program/segment.hpp"
#include "strata/program/segment_wire.hpp"
#include "../../src/program/segment_crc.hpp"
#include "../../src/program/segment_probe.hpp"

#include <cstdio>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using strata::program::SegmentRange;
using strata::program::plan_ranges;
using strata::program::validate_ranges;
using strata::program::validate_range;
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

static void check_windows() {
    using strata::program::WindowCursor;
    using strata::program::greedy_keep;
    std::string err;
    for (int t = 1; t <= 8; ++t) for (int k = 1; k <= t; ++k) {
        int calls = 0;
        auto ok = [&] { ++calls; return true; };
        WindowCursor c(5);
        std::vector<int32_t> tok(t, 2), pred(t, 2);
        if (k < t) tok[k] = 1;
        expect(greedy_keep(tok, pred) == k, "stop at first rejected draft");
        expect(!c.commit(5, 1, ok, err) && !c.verify(4, t, 8, 13, ok, err) &&
               !c.verify(5, 0, 8, 13, ok, err) && !c.verify(5, 9, 8, 14, ok, err) &&
               !c.verify(5, t, 8, 4 + t, ok, err), "reject before launch");
        expect(c.verify(5, t, 8, 13, ok, err) && c.pending() && !c.idle(), "pending window owns checkpoint");
        expect(!c.begin_update(ok, err), "cannot evict a slot while a window is pending");
        expect(!c.verify(5, t, 8, 13, ok, err) && !c.commit(4, k, ok, err) &&
               !c.commit(5, 0, ok, err) && !c.commit(5, t + 1, ok, err), "protect pending graph inputs");
        expect(c.commit(5, k, ok, err) && c.idle() && !c.pending() && c.position() == 5 + k &&
               !c.commit(5, k, ok, err) && calls == 2, "advance only once");
    }
    auto ok = [] { return true; };
    auto bad = [] { return false; };
    WindowCursor swap(3);
    expect(!swap.finish_update(ok, err) && swap.begin_update(ok, err) && swap.updating() &&
           !swap.begin_update(ok, err) && !swap.verify(3, 1, 1, 5, ok, err) && !swap.commit(3, 1, ok, err) &&
           !swap.cancel(ok, err) && swap.finish_update(ok, err) && !swap.finish_update(ok, err) &&
           swap.position() == 3 && swap.idle(), "a queued swap excludes all windows until publication or rollback");
    expect(swap.begin_update(ok, err) && !swap.finish_update(bad, err) && !swap.idle() &&
           !swap.verify(3, 1, 1, 5, ok, err), "failed publication quarantines the cache");
    WindowCursor issue(0);
    expect(!issue.begin_update(bad, err) && !issue.finish_update(ok, err) && !issue.idle(), "failed copy poisons cursor");
    WindowCursor a(0), b(0);
    expect(!a.verify(0, 1, 1, 1, bad, err) && !a.verify(0, 1, 1, 1, ok, err), "failed verification poisons cursor");
    expect(b.verify(0, 1, 1, 1, ok, err) && !b.commit(0, 1, bad, err) && !b.commit(0, 1, ok, err) &&
           !b.verify(0, 1, 1, 1, ok, err), "failed commit needs recovery");
    WindowCursor cancel(3);
    expect(!cancel.cancel(ok, err) && cancel.verify(3, 2, 2, 5, ok, err) && cancel.cancel(ok, err) &&
           !cancel.commit(3, 1, ok, err) && cancel.position() == 3 && cancel.verify(3, 1, 1, 5, ok, err),
           "cancel drops the pending graph without advancing");
    expect(!cancel.cancel(bad, err) && !cancel.idle() && !cancel.cancel(ok, err) && !cancel.verify(3, 1, 1, 5, ok, err),
           "failed checkpoint restore quarantines cursor");
}

static void check_wire() {
    using namespace strata::program::wire;
    auto rejects = [](auto try_it, const char* what) {
        try { try_it(); } catch (const std::runtime_error&) { return; }
        expect(false, what);
    };
    expect(crc32c(Bytes{'1','2','3','4','5','6','7','8','9'}) == 0xe3069283u, "Castagnoli check vector");
    const auto update = strata::program::service::snapshot_crc(true);
    expect(strata::program::service::snapshot_crc(false) == crc32c, "default checkpoint CRC");
    expect(update(Bytes{'1','2','3','4','5','6','7','8','9'}, 0) == 0xe3069283u, "checkpoint CRC vector");
    Bytes image(65547);
    for (size_t index = 0; index < image.size(); ++index) image[index] = uint8_t(index * 73 + index / 11);
    const auto bytes = std::span<const uint8_t>(image).subspan(1);
    const uint32_t seed = 0xed24326bu;
    const auto expected = crc32c(bytes, seed);
    for (size_t split = 0; split < 32; ++split) {
        const auto first = bytes.first(split);
        expect(update(first, seed) == crc32c(first, seed), "short unaligned checkpoint CRC");
        expect(update(bytes.subspan(split), update(first, seed)) == expected, "incremental checkpoint CRC");
    }
    image[256] ^= 1;
    expect(update(bytes, seed) != expected, "detect changed checkpoint byte");
    const Plan plan{45, 3, 32, 4, 5, 256, 8, 16};
    const Session id{1,2,3};
    Frame start{{id, 9, 1, 0, 0, Op::Hello}, hello(plan)};
    Frame chunk{{id, 9, 2, 0, 4, Op::Prefill}, Bytes(16)};
    Frame tail{{id, 9, 3, 4, 1, Op::Prefill}, Bytes(4)};
    Frame barrier{{id, 9, 4, 5, 0, Op::Drain}, Bytes(24)};
    Frame first{{id, 9, 5, 5, 1, Op::Verify}, Bytes(20)};
    Frame second{{id, 9, 6, 6, 3, Op::Verify}, Bytes(28)};
    put(second.data, 0, uint64_t{5}); put(second.data, 8, 1u);
    Frame end{{id, 9, 7, 8, 0, Op::Drain}, Bytes(24)};
    put(end.data, 0, uint64_t{6}); put(end.data, 8, 2u);
    const auto header = encode(plan, second);
    expect(header.size() == 80 && header[4] == 1 && header[6] == 5 && header[16] == 1 && header[32] == 9 &&
           header[40] == 6 && header[48] == 6 && header[56] == 3 && header[60] == 1 && header[64] == 28,
           "v1 byte offsets");
    for (int i : {0, 4, 6, 8, 12, 16, 32, 40, 48, 56, 60, 64, 72, 76}) {
        auto b = header;
        b[i] ^= 0x80;
        rejects([&] { decode(plan, b, id, 9); }, "damaged header");
        if (i == 12 || i == 72) continue;
        put(b, 12, 0u); put(b, 12, crc32c(b));
        if (i != 40) rejects([&] { decode(plan, b, id, 9); }, "invalid rechecksummed field");
    }
    auto b = header;
    put(b, 64, UINT64_MAX); put(b, 12, 0u); put(b, 12, crc32c(b));
    rejects([&] { decode(plan, b, id, 9); }, "oversized payload before allocation");
    rejects([&] { decode(plan, header, id, 10); }, "old epoch");
    rejects([&] { validate(plan, second, 0); }, "payload CRC");
    auto invalid = [&](Frame f, size_t off, uint32_t value) {
        put(f.data, off, value);
        rejects([&] { validate(plan, f, crc32c(f.data)); }, "invalid checksummed payload");
    };
    invalid(start, 0, 99); invalid(start, 44, 2); invalid(second, 12, 1); invalid(second, 16, plan.vocab);
    invalid(chunk, 12, UINT32_MAX);
    Frame result{response(second.label), Bytes(64)};
    for (size_t i : {16, 40, 60}) invalid(result, i, 0x7fc00000u);
    invalid({response(chunk.label), Bytes(32)}, 28, 0xff800000u);
    result.data.pop_back();
    rejects([&] { encode(plan, result); }, "short activation");
    Progress progress;
    Exchange cache;
    int calls = 0;
    auto execute = [&](const Frame& f) {
        progress.advance(plan, f);
        ++calls;
        return Bytes(shape(plan, response(f.label)).bytes, uint8_t(calls));
    };
    for (auto& f : {start, chunk, tail, barrier, first, second, end}) {
        auto h = encode(plan, f);
        expect(decode(plan, h, id, 9) == f.label, "decode request");
        validate(plan, f, get<uint32_t>(h, 72));
        if (f.label.op == Op::Verify) {
            auto wrong = f;
            put(wrong.data, 8, 2u);
            rejects([&] { progress.advance(plan, wrong); }, "bad keep");
        }
        if (f == barrier) rejects([&] { progress.advance(plan, first); }, "missing prompt drain");
        if (f == first) rejects([&] { progress.advance(plan, tail); }, "overlapping prefill");
        auto reply = cache.handle(f, execute);
        expect(cache.handle(f, execute) == reply && calls == (int) f.label.seq, "retry without execution");
        auto gap = cache;
        auto future = f;
        future.label.seq += 2;
        rejects([&] { gap.handle(future, execute); }, "sequence gap");
    }
    expect(progress.finished && progress.pos == 8 && cache.replays == 7, "drained prefix");
    rejects([&] { progress.advance(plan, first); }, "past final drain");
    auto conflict = end;
    conflict.data.back() ^= 1;
    rejects([&] { cache.handle(conflict, execute); }, "conflicting retry");
    rejects([&] { cache.handle(end, execute); }, "connection quarantined");
    Exchange broken;
    rejects([&] { broken.handle(start, [](const Frame&) -> Bytes { throw std::runtime_error("GPU"); }); }, "GPU failure");
    rejects([&] { broken.handle(start, execute); }, "no retry on failed GPU");

    auto layers = plan;
    layers.prefill = 9;
    layers.residual = 32;
    layers.super = 8;
    layers.frame = 97;
    Frame offer{start.label, hello(layers)};
    expect(offer.data.size() == 52 && get<uint32_t>(offer.data, 44) == 5 && get<uint32_t>(offer.data, 48) == 8,
           "layer-major capability and fixed layout");
    rejects([&] { decode(plan, encode(layers, offer), id, 9); }, "ordinary worker cannot accept fragments");
    rejects([&] { validate(layers, start, crc32c(start.data)); }, "no silent downgrade");
    for (size_t field : {16, 20, 40, 44, 48}) {
        auto other = offer;
        other.data[field] ^= 1;
        rejects([&] { validate(layers, other, crc32c(other.data)); }, "wrong split or frame plan");
    }
    auto incompatible = layers;
    incompatible.recovery = true;
    rejects([&] { hello(incompatible); }, "frame too small for a verification window");
    incompatible = layers;
    incompatible.super = 7;
    rejects([&] { hello(incompatible); }, "misaligned super-chunk");
    incompatible.super = 28;
    rejects([&] { hello(incompatible); }, "IDs exceed one frame");
    incompatible = layers;
    incompatible.residual = 100;
    rejects([&] { hello(incompatible); }, "need at least one full residual row");
    rejects([&] { encode(layers, first); }, "no windows in prefill-only mode");
    Frame block{{id, 9, 2, 0, 8, Op::Prefill}, Bytes(32)};
    const auto hidden = response(block.label);
    rejects([&] { shape(layers, hidden); }, "unfragmented block too large");
    Fragments parts{hidden};
    const auto initial = parts.next(layers);
    expect(initial.rows == 3 && !initial.pos, "frame floor excludes partial rows");
    parts.accept(layers, initial);
    for (auto changed : {initial, parts.next(layers)}) {
        if (changed.pos) changed.pos = 6;
        rejects([&] { parts.accept(layers, changed); }, "duplicate or missing fragment");
    }
    for (auto field : {0, 1, 2, 3, 4, 5}) {
        auto changed = parts.next(layers);
        if (field == 0) ++changed.seq;
        if (field == 1) ++changed.epoch;
        if (field == 2) --changed.pos;
        if (field == 3) changed.rows = 0;
        if (field == 4) --changed.rows;
        if (field == 5) changed.op = Op::Prefill;
        rejects([&] { parts.accept(layers, changed); }, "wrong fragment identity, position or length");
    }
    expect(parts.received == 3 && !parts.complete(), "no advancement on bad fragments");
    parts.accept(layers, parts.next(layers));
    expect(parts.next(layers).pos == 6 && parts.next(layers).rows == 2, "short final frame");
    parts.accept(layers, parts.next(layers));
    expect(parts.complete(), "complete block coverage");
    rejects([&] { parts.accept(layers, initial); }, "extra fragment");
    Progress blocks;
    blocks.advance(layers, offer);
    rejects([&] { blocks.advance(layers, chunk); }, "one subchunk is not a request");
    blocks.advance(layers, block);
    expect(!blocks.pos && blocks.pending == 2 && !blocks.committed, "sending is not confirmation");
    auto finish = barrier;
    finish.label.pos = 9;
    rejects([&] { blocks.advance(layers, finish); }, "early prompt drain");
    auto remainder = tail;
    remainder.label.pos = 8;
    blocks.advance(layers, remainder);
    expect(blocks.pos == 8 && blocks.pending == 3 && blocks.committed == 2, "next request confirms previous block");
    auto abort = finish;
    abort.label.op = Op::Cancel;
    abort.label.pos = 8;
    auto interrupted = blocks;
    rejects([&] { interrupted.advance(layers, abort); }, "cancel must name in-flight request");
    put(abort.data, 0, uint64_t{3});
    interrupted.advance(layers, abort);
    expect(interrupted.finished && interrupted.pos == 8 && !interrupted.pending && interrupted.committed == 2,
           "cancel terminates at the last confirmed prefix");
    rejects([&] { interrupted.advance(layers, finish); }, "cancelled worker cannot continue");
    blocks.advance(layers, finish);
    expect(blocks.finished && blocks.pos == 9 && blocks.committed == 3 && !blocks.pending, "drain confirms short tail");

    auto session = layers;
    session.recovery = true;
    session.frame = 160;
    const Frame connected{start.label, hello(session)};
    expect(get<uint32_t>(connected.data, 44) == 6 && connected.data.size() == 52, "recoverable layer plan");
    auto only = session;
    only.recovery = false;
    rejects([&] { validate(only, connected, crc32c(connected.data)); }, "prefill-only peer cannot enter windows");
    expect(shape(session, {id, 9, 2, 0, 0, Op::Status}).bytes == 52 &&
           shape(session, {id, 9, 2, 0, 0, Op::State}).bytes == 48, "recovery frame sizes");
    Progress walk;
    walk.advance(session, connected);
    walk.advance(session, block);
    const auto partial = walk.status(session, block, 42);
    expect(!walk.pos && walk.executed() == 8 && get<uint64_t>(partial, 16) == 0 &&
           get<uint64_t>(partial, 24) == 42 && get<uint64_t>(partial, 32) == 2 &&
           get<uint32_t>(partial, 40) == 1, "reconnect describes the confirmed prefix, not the executed block");
    walk.advance(session, remainder);
    auto window = first;
    window.label.pos = 9;
    window.data.resize(28);
    rejects([&] { walk.advance(session, abort); }, "no window cancellation during prefill");
    rejects([&] { walk.advance(session, window); }, "must confirm the last block before a window");
    walk.advance(session, finish);
    expect(walk.prompt_done && !walk.finished && !walk.pending && walk.committed == 3 && walk.pos == 9,
           "layer drain opens the first window");
    walk.advance(session, window);
    expect(walk.pending == 5 && walk.executed() == 9, "speculative window does not advance the prefix");

    auto recovery = plan;
    recovery.recovery = true;
    Frame status{{id, 9, 6, 6, 0, Op::Status}, hello(recovery)};
    rejects([&] { encode(plan, status); }, "status needs recovery capability");
    rejects([&] { validate(recovery, start, crc32c(start.data)); }, "refuse legacy handshake");
    rejects([&] { encode(recovery, second); }, "missing prefix on verify");
    first.data.resize(28);
    second.data.resize(36);
    Progress live;
    for (const auto& frame : {chunk, tail, barrier, first}) live.advance(recovery, frame);
    const auto before = live.status(recovery, first, 100);
    live.advance(recovery, second);
    const auto after = live.status(recovery, second, 101);
    expect(!reconcile(before, before, after) && reconcile(after, before, after), "retry vs cached response");
    for (size_t field : {0, 8, 16, 24, 32, 40, 44}) {
        auto corrupt = after;
        corrupt[field] ^= 1;
        rejects([&] { reconcile(corrupt, before, after); }, "divergent peer status");
    }
    auto alternate = second;
    alternate.data.back() ^= 1;
    rejects([&] { reconcile(live.status(recovery, alternate, 101), before, after); }, "different pending tokens");
    Frame cancel{{id, 9, 7, 6, 0, Op::Cancel}, end.data};
    rejects([&] { live.advance(recovery, cancel); }, "cancel cannot commit rows");
    put(cancel.data, 8, 0u);
    live.advance(recovery, cancel);
    expect(live.finished && live.committed == 5 && !live.pending && live.pos == 6, "cancel preserves prefix");
    rejects([&] { live.advance(recovery, second); }, "no implicit continuation");
    Frame resume{{id, 9, 8, 6, 0, Op::Resume}, Bytes(8)};
    live.advance(recovery, resume);
    rejects([&] { live.advance(recovery, resume); }, "no double resume");
    rejects([&] { live.advance(recovery, second); }, "stale decision after resume");

    DecisionLog log;
    const std::vector<int32_t> ids{42, 42, 1, 0};
    std::vector<int32_t> received;
    auto deliver = [&](size_t index, int32_t token) {
        received.push_back(token);
        return index == received.size();
    };
    expect(log.record(5, ids, 1, 4) == 3, "include EOS but not suffix");
    log.publish(deliver);
    expect(received.empty(), "no output before ACK");
    rejects([&] { log.confirm(4); }, "stale ACK");
    rejects([&] { log.record(6, ids, 1, 1); }, "only one outstanding decision");
    log.confirm(5);
    log.publish(deliver);
    log.confirm(5);
    log.publish(deliver);
    expect(received == std::vector<int32_t>({42, 42, 1}) && log.cursor() == 3, "deduplicate by index, not token");
    rejects([&] { log.record(5, ids, 1, 4); }, "no duplicate decision");
    rejects([&] { log.record(6, ids, 1, 0); }, "no zero length commit");
    expect(log.record(6, ids, 1, 1) == 1, "quota before EOS");
    log.confirm(6);
    rejects([&] { log.publish([](size_t, int32_t) { return false; }); }, "missing client ACK");
    rejects([&] { log.publish(deliver); }, "never resend an ambiguous delivery");
}

static void check_service() {
    using namespace strata::program::wire;
    namespace service = strata::program::service;
    auto rejects = [](auto attempt, const char* what) {
        try { attempt(); } catch (const std::exception&) { return; }
        expect(false, what);
    };
    const auto request = service::parse("GEN 3 0,2", 4, 3);
    expect(request.limit == 3 && request.prompt == std::vector<int64_t>{0,2}, "last prediction need not fit as input");
    for (const auto* invalid : {"", "GEN 1", "GEN 0 1", "GEN 1 ", "GEN 1 -1", "GEN 1 3", "GEN 1 1,", "GEN 4 0,2",
                                "GEN 1 1 2", "GEN 4294967296 1", "ACK 1 1"})
        rejects([&] { service::parse(invalid, 4, 3); }, "invalid GEN");
    std::istringstream stream("QUIT\nhello\n");
    expect(service::line(stream, 4) == "QUIT", "bounded command");
    rejects([&] { service::line(stream, 4); }, "oversized input");
    expect(!service::stop("ACK 2 1", 2, 1) && service::stop("STOP 2 1", 2, 1), "client acknowledgement");
    for (const auto* invalid : {"STOP 1 1", "ACK 2 0", "ACK 2 2", "ACK 2 1 x", "QUIT"})
        rejects([&] { service::stop(invalid, 2, 1); }, "unconfirmed or stale output");
    Plan plan{45, 3, 32, 4, 0, 256, 8, 16, true, true};
    Session session{1};
    Frame start{{session, 2, 1, 0, 0, Op::Hello}, hello(plan)};
    put(start.data, 20, 5u);
    admit(plan, start, crc32c(start.data));
    expect(plan.prefill == 5, "admit new prompt length");
    auto demand = plan;
    demand.expert_pcie = true;
    auto cached = demand;
    cached.expert_slots = 128;
    cached.placement = 0x123456789abcdef0ull;
    for (auto kind : {Op::Hello, Op::Ready, Op::Status}) {
        auto request = start;
        request.label.op = kind;
        request.data = hello(cached);
        expect(shape(cached, request.label).bytes == 60 && get<uint32_t>(request.data, 44) == 9 &&
               get<uint32_t>(request.data, 48) == 128 && get<uint64_t>(request.data, 52) == cached.placement,
               "GPU expert handshake layout");
        const auto crc = crc32c(request.data);
        validate(cached, request, crc);
        rejects([&] { validate(plan, request, crc); }, "no implicit GPU placement");
        rejects([&] { validate(demand, request, crc); }, "no implicit static slots");
        auto other = cached;
        other.placement ^= 1;
        rejects([&] { validate(other, request, crc); }, "different ranking");
        other = cached;
        ++other.expert_slots;
        rejects([&] { validate(other, request, crc); }, "different slot count");
        other = cached;
        other.defer_checks = true;
        rejects([&] { validate(other, request, crc); }, "different GPU recovery policy");
    }
    auto gpu_offer = start;
    gpu_offer.data = hello(demand);
    put(gpu_offer.data, 20, 0u);
    rejects([&] { admit(cached, gpu_offer, crc32c(gpu_offer.data)); }, "no change of placement on new epoch");
    expect(cached.prefill == 5, "preserve prompt on failed admission");
    admit(demand, gpu_offer, crc32c(gpu_offer.data));
    expect(demand.prefill == 0, "GPU service accepts a single-token prompt");
    demand.placement = 1;
    rejects([&] { hello(demand); }, "no ranking without slots");
    cached.service_cap = 4;
    rejects([&] { hello(cached); }, "no GPU expert layer-major service");
    cached.service_cap = 0;
    cached.service = false;
    rejects([&] { hello(cached); }, "no GPU expert multi-row recovery");
    auto deferred = plan;
    deferred.defer_checks = true;
    rejects([&] { admit(deferred, start, crc32c(start.data)); }, "reject eager peer");
    auto lazy = start;
    lazy.data = hello(deferred);
    admit(deferred, lazy, crc32c(lazy.data));
    rejects([&] { admit(plan, lazy, crc32c(lazy.data)); }, "reject deferred peer");
    deferred.service = false;
    rejects([&] { hello(deferred); }, "no deferred checks on reference probes");
    for (auto [offset, value] : {std::pair{20, 32u}, {8, 2u}, {44, 2u}, {36, 8u}}) {
        auto wrong = start;
        put(wrong.data, offset, value);
        rejects([&] { admit(plan, wrong, crc32c(wrong.data)); }, "refuse incompatible service plan");
        expect(plan.prefill == 5, "failed handshake cannot change plan");
    }
    rejects([&] { shape(plan, {session, 2, 2, 0, 2, Op::Verify}); }, "service requires T=1");
    rejects([&] { shape(plan, {session, 2, 2, 0, 0, Op::Resume}); }, "no implicit service history");
    rejects([&] { shape(plan, {session, 2, 2, 0, 0, Op::Quit}); }, "no mid-request shutdown");
    expect(shape(plan, {session, 2, 4, 1, 0, Op::Closed}).bytes == 8, "echo prefix before retiring epoch");
    auto layers = plan;
    layers.residual = 32;
    layers.service_cap = 12;
    layers.frame = 97;
    layers.service_prompt(0);
    auto client = layers;
    auto offer = start;
    rejects([&] { admit(layers, start, crc32c(start.data)); }, "no silent downgrade for an empty prompt");
    for (auto [rows, size] : {std::pair{25u, 12u}, {0u, 0u}, {3u, 0u}, {4u, 4u}, {13u, 8u}}) {
        client.service_prompt(rows);
        offer.data = hello(client);
        expect(offer.data.size() == 52 && get<uint32_t>(offer.data, 44) == 7 && get<uint32_t>(offer.data, 36) == 1 &&
               get<uint32_t>(offer.data, 48) == size, "service negotiates an even layout for this prompt only");
        admit(layers, offer, crc32c(offer.data));
        expect(layers.prefill == rows && layers.super == size, "admitted service prompt");
    }
    expect(layers.fragmented() && layers.split_position() == 8, "partial reply at the second block");
    expect(shape(layers, {session, 2, 2, 0, 1, Op::Result}).bytes == 40, "single native result fits");
    rejects([&] { shape(layers, {session, 2, 2, 0, 2, Op::Verify}); }, "layer service is T=1 only");
    rejects([&] { shape(layers, {session, 2, 2, 0, 0, Op::Resume}); }, "layer service cannot resume");
    for (auto [offset, value] : {std::pair{20u, 0u}, {40u, 96u}, {44u, 6u}, {44u, 8u}, {48u, 0u}, {48u, 12u}}) {
        auto wrong = offer;
        put(wrong.data, offset, value);
        rejects([&] { admit(layers, wrong, crc32c(wrong.data)); }, "refuse inconsistent layer service plan");
        expect(layers.prefill == 13 && layers.super == 8, "failed admission cannot mutate the live plan");
    }
    client.defer_checks = true;
    offer.data = hello(client);
    expect(get<uint32_t>(offer.data, 44) == 8, "deferred layer service");
    rejects([&] { admit(layers, offer, crc32c(offer.data)); }, "refuse deferred layer service on eager peer");
    layers.defer_checks = true;
    offer.label.op = Op::Status;
    admit(layers, offer, crc32c(offer.data));
    client.service_prompt(4);
    offer.data = hello(client);
    rejects([&] { validate(layers, offer, crc32c(offer.data)); }, "mid-request STATUS cannot renegotiate layout");
    client.service_prompt(3);
    client.frame = 95;
    rejects([&] { hello(client); }, "short ordinary prefix must fit one frame");
    plan.service = false;
    rejects([&] { shape(plan, {session, 2, 4, 1, 0, Op::Closed}); }, "service reply on probe channel");
    rejects([&] { decode(plan, encode(plan, start), session, 3); }, "previous service request");
}

int main() {
    check_service();
    check_wire();
    check_windows();
    check_pages();
    check_parity();
    check_snapshot_views();
    std::string err;
    std::vector<SegmentRange> r;

    // F01 valid cuts: 3, 19, 20, 21 (each covers [0, 40) exactly, two ranges).
    for (int64_t k : {3, 19, 20, 21}) {
        r.clear(); err.clear();
        expect(plan_ranges(40, {k}, r, err), "a valid cut plans");
        expect(r.size() == 2 && r[0].begin == 0 && r[0].end == k && r[1].begin == k && r[1].end == 40,
               "the two ranges cover [0, 40) exactly");
        expect(validate_ranges(40, r, err), "its ranges validate");
        expect(r.size() == 2 && r[0].contains(k - 1) && !r[0].contains(k) && !r[1].contains(k - 1) &&
               r[1].contains(k) && !r[1].contains(40), "each cut has exactly one owner");
    }
    // F01 invalid cuts: 1 (splits the PLE from its head), 40 (not a layer), 0, negative, descending, duplicate.
    for (int64_t k : {0, 1, 40, 41, -1}) {
        r.clear(); err.clear();
        expect(!plan_ranges(40, {k}, r, err), "an invalid cut is refused");
    }
    expect(!plan_ranges(40, {20, 20}, r, err), "equal cuts are refused");
    expect(!plan_ranges(40, {21, 20}, r, err), "descending cuts are refused");
    expect(plan_ranges(40, {10, 20, 35}, r, err), "three valid cuts plan four ranges");
    expect(r.size() == 4 && r[3].end == 40, "four ranges from three cuts");
    r.clear(); err.clear();
    expect(plan_ranges(40, {}, r, err) && r.size() == 1 && r[0].begin == 0 && r[0].end == 40,
           "no cuts is the whole model in one range");

    // Explicit lists: a gap, an overlap, a wrong model and an empty list are all refused.
    err.clear();
    expect(!validate_ranges(40, {{0, 20}, {21, 40}}, err), "a gap is refused");
    expect(!validate_ranges(40, {{0, 20}, {19, 40}}, err), "an overlap is refused");
    expect(!validate_ranges(48, {{0, 20}, {20, 40}}, err), "a plan of another model is refused");
    expect(!validate_ranges(40, {{0, 40}, {40, 40}}, err), "an empty range is refused");
    expect(!validate_ranges(40, {{1, 40}}, err), "a list that starts at 1 is refused");
    expect(!validate_ranges(40, {{0, 1}, {1, 40}}, err), "a split at layer 1 is refused (the head range lacks layer 1)");
    expect(!validate_range(40, 0, 1, err), "a head range [0,1) is refused");
    expect(!validate_range(40, 1, 40, err), "a single range that starts at 1 is refused");
    expect(validate_range(40, 0, 2, err) && validate_range(40, 2, 40, err), "head [0,2) and tail [2,40) pass");
    r.clear();
    expect(!plan_ranges(40, {1, 40}, r, err) && r.empty(), "a failed plan leaves out empty");
    expect(!validate_ranges(40, {}, err), "an empty list is refused");
    expect(validate_ranges(40, {{0, 20}, {20, 40}}, err), "an adjacent covering list is accepted");
    // A cut before the PLE lands in the same place: layer 1 is always in the first range.
    err.clear();
    expect(!plan_ranges(40, {1}, r, err), "cut 1 would put the PLE in a range without its head");

    if (failures != 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("segment_plan_test: all checks passed\n");
    return 0;
}
