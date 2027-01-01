// Segment planning, window cursor and wire protocol rules. No device, model or file I/O.
#include "strata/program/segment.hpp"
#include "strata/program/segment_wire.hpp"
#include "../../src/program/segment_crc.hpp"
#include "../../src/program/segment_service.hpp"

#include <algorithm>
#include <cstdio>
#include <span>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using strata::program::SegmentRange;
using strata::program::plan_ranges;
using strata::program::validate_ranges;
using strata::program::validate_range;

static int failures = 0;
static void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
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
    expect(header.size() == header::size && header[header::version] == 1 && header[header::op] == 5 &&
           header[header::session] == 1 && header[header::epoch] == 9 && header[header::seq] == 6 &&
           header[header::pos] == 6 && header[header::rows] == 3 && header[header::format] == 1 &&
           header[header::bytes] == 28, "v1 byte offsets");
    for (size_t i : {header::magic, header::version, header::op, header::flags, header::crc, header::session,
                    header::epoch, header::seq, header::pos, header::rows, header::format, header::bytes,
                    header::payload_crc, header::reserved}) {
        auto b = header;
        b[i] ^= 0x80;
        rejects([&] { decode(plan, b, id, 9); }, "damaged header");
        if (i == header::crc || i == header::payload_crc) continue;
        put(b, header::crc, 0u); put(b, header::crc, crc32c(b));
        if (i != header::seq) rejects([&] { decode(plan, b, id, 9); }, "invalid rechecksummed field");
    }
    auto b = header;
    put(b, header::bytes, UINT64_MAX); put(b, header::crc, 0u); put(b, header::crc, crc32c(b));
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
        validate(plan, f, get<uint32_t>(h, header::payload_crc));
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
    expect(offer.data.size() == Plan::kHelloLayerBytes &&
               get<uint32_t>(offer.data, Plan::Field::capability) == Plan::kCapLayer &&
               get<uint32_t>(offer.data, Plan::Field::super) == 8,
           "layer-major capability and fixed layout");
    rejects([&] { decode(plan, encode(layers, offer), id, 9); }, "ordinary worker cannot accept fragments");
    rejects([&] { validate(layers, start, crc32c(start.data)); }, "no silent downgrade");
    for (size_t field : {Plan::Field::chunk, Plan::Field::prefill, Plan::Field::frame,
                         Plan::Field::capability, Plan::Field::super}) {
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
    expect(get<uint32_t>(connected.data, Plan::Field::capability) == Plan::kCapLayerRecovery &&
               connected.data.size() == Plan::kHelloLayerBytes,
           "recoverable layer plan");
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

static void check_plan_table() {
    using namespace strata::program::wire;
    auto rejected = [](auto attempt) {
        try { attempt(); } catch (const std::runtime_error&) { return true; }
        return false;
    };
    Plan base{};
    base.model = 0x1122334455667788ull;
    base.cut = 3; base.context = 32; base.chunk = 4; base.prefill = 5;
    base.vocab = 256; base.residual = 8; base.native = 16;

    // Legal plan families: every capability code, hello length and optional field group in one table.
    struct Combo { const char* name; Plan plan; uint32_t capability; Plan::HelloLayout layout; };
    std::vector<Combo> combos;
    combos.push_back({"base", base, Plan::kCapBase, {Plan::kHelloBaseBytes, false, false}});
    auto base_recovery = base; base_recovery.recovery = true;
    combos.push_back({"base recovery", base_recovery, Plan::kCapRecovery, {Plan::kHelloBaseBytes, false, false}});
    auto service = base; service.service = true;
    combos.push_back({"service eager", service, Plan::kCapService, {Plan::kHelloBaseBytes, false, false}});
    auto service_deferred = service; service_deferred.recovery = true; service_deferred.defer_checks = true;
    combos.push_back({"service deferred", service_deferred, Plan::kCapServiceDeferred, {Plan::kHelloBaseBytes, false, false}});
    auto layer = base; layer.residual = 32; layer.prefill = 9; layer.super = 8; layer.frame = 97;
    combos.push_back({"layer", layer, Plan::kCapLayer, {Plan::kHelloLayerBytes, false, true}});
    auto layer_recovery = layer; layer_recovery.recovery = true; layer_recovery.frame = 160;
    combos.push_back({"layer recovery", layer_recovery, Plan::kCapLayerRecovery, {Plan::kHelloLayerBytes, false, true}});
    auto service_layer = base; service_layer.residual = 32; service_layer.service = true;
    service_layer.recovery = true; service_layer.service_cap = 12; service_layer.frame = 97;
    service_layer.service_prompt(13);
    combos.push_back({"service layer", service_layer, Plan::kCapServiceLayer, {Plan::kHelloLayerBytes, false, true}});
    auto service_layer_deferred = service_layer; service_layer_deferred.defer_checks = true;
    combos.push_back({"service layer deferred", service_layer_deferred, Plan::kCapServiceLayerDeferred,
                      {Plan::kHelloLayerBytes, false, true}});
    auto service_layer_short = service_layer; service_layer_short.service_prompt(3);
    combos.push_back({"service layer short prompt", service_layer_short, Plan::kCapServiceLayer,
                      {Plan::kHelloLayerBytes, false, true}});
    auto expert = base; expert.service = true; expert.recovery = true; expert.expert_pcie = true;
    expert.expert_slots = 128; expert.placement = 0x123456789abcdef0ull;
    combos.push_back({"expert", expert, Plan::kCapExpert, {Plan::kHelloExpertBytes, true, false}});
    auto expert_deferred = expert; expert_deferred.defer_checks = true;
    combos.push_back({"expert deferred", expert_deferred, Plan::kCapExpertDeferred, {Plan::kHelloExpertBytes, true, false}});
    auto expert_static = expert; expert_static.expert_slots = 0; expert_static.placement = 0;
    combos.push_back({"expert static", expert_static, Plan::kCapExpert, {Plan::kHelloExpertBytes, true, false}});

    for (const auto& c : combos) {
        c.plan.validate();
        const auto bytes = hello(c.plan);
        expect(bytes.size() == c.layout.bytes && c.plan.hello_bytes() == c.layout.bytes, c.name);
        expect(get<uint32_t>(bytes, Plan::Field::capability) == c.capability &&
               c.plan.capability() == c.capability, c.name);
        const auto layout = c.plan.hello_layout();
        expect(layout.bytes == c.layout.bytes && layout.expert == c.layout.expert &&
               layout.layered == c.layout.layered, c.name);
    }

    // Field offsets and sizes come from Plan::Field, never copied literals.
    struct FieldCase { const char* name; size_t offset, size; uint64_t expected; };
    auto read_le = [](std::span<const uint8_t> bytes, size_t offset, size_t size) {
        uint64_t value = 0;
        for (size_t i = 0; i < size; ++i) value |= uint64_t(bytes[offset + i]) << (8 * i);
        return value;
    };
    auto check_fields = [&](const Plan& p, const std::vector<FieldCase>& fields, const char* what) {
        const auto bytes = hello(p);
        size_t end = 0;
        for (const auto& f : fields) {
            expect(f.offset + f.size <= bytes.size(), what);
            expect(read_le(bytes, f.offset, f.size) == f.expected, what);
            end = std::max(end, f.offset + f.size);
        }
        expect(end == bytes.size(), "field table covers the whole hello frame");
        const Session session{1};
        const Label label{session, 9, 1, 0, 0, Op::Hello};
        validate(p, Frame{label, bytes}, crc32c(bytes));
        for (const auto& f : fields) {
            auto changed = bytes;
            changed[f.offset] ^= 0x80;
            expect(rejected([&] { validate(p, Frame{label, changed}, crc32c(changed)); }),
                   "changed plan field");
        }
    };
    check_fields(base, {
        {"model", Plan::Field::model, 8, base.model},
        {"cut", Plan::Field::cut, 4, base.cut},
        {"context", Plan::Field::context, 4, base.context},
        {"chunk", Plan::Field::chunk, 4, base.chunk},
        {"prefill", Plan::Field::prefill, 4, base.prefill},
        {"vocab", Plan::Field::vocab, 4, base.vocab},
        {"residual", Plan::Field::residual, 4, base.residual},
        {"native", Plan::Field::native, 4, base.native},
        {"window_width", Plan::Field::window_width, 4, base.window_width()},
        {"frame", Plan::Field::frame, 4, base.frame},
        {"capability", Plan::Field::capability, 4, base.capability()},
    }, "base plan fields");
    check_fields(layer, {
        {"model", Plan::Field::model, 8, layer.model},
        {"cut", Plan::Field::cut, 4, layer.cut},
        {"context", Plan::Field::context, 4, layer.context},
        {"chunk", Plan::Field::chunk, 4, layer.chunk},
        {"prefill", Plan::Field::prefill, 4, layer.prefill},
        {"vocab", Plan::Field::vocab, 4, layer.vocab},
        {"residual", Plan::Field::residual, 4, layer.residual},
        {"native", Plan::Field::native, 4, layer.native},
        {"window_width", Plan::Field::window_width, 4, layer.window_width()},
        {"frame", Plan::Field::frame, 4, layer.frame},
        {"capability", Plan::Field::capability, 4, layer.capability()},
        {"super", Plan::Field::super, 4, layer.super},
    }, "layer plan fields");
    check_fields(expert, {
        {"model", Plan::Field::model, 8, expert.model},
        {"cut", Plan::Field::cut, 4, expert.cut},
        {"context", Plan::Field::context, 4, expert.context},
        {"chunk", Plan::Field::chunk, 4, expert.chunk},
        {"prefill", Plan::Field::prefill, 4, expert.prefill},
        {"vocab", Plan::Field::vocab, 4, expert.vocab},
        {"residual", Plan::Field::residual, 4, expert.residual},
        {"native", Plan::Field::native, 4, expert.native},
        {"window_width", Plan::Field::window_width, 4, expert.window_width()},
        {"frame", Plan::Field::frame, 4, expert.frame},
        {"capability", Plan::Field::capability, 4, expert.capability()},
        {"expert_slots", Plan::Field::expert_slots, 4, expert.expert_slots},
        {"placement", Plan::Field::placement, 8, expert.placement},
    }, "expert plan fields");

    // Illegal combinations, all refused by Plan::validate before any byte is written.
    struct Invalid { const char* name; Plan plan; };
    std::vector<Invalid> invalid;
    auto bad_frame = base; bad_frame.frame = Plan::cap - 1;
    invalid.push_back({"frame override outside layer-major", bad_frame});
    auto stray_slots = base; stray_slots.expert_slots = 1;
    invalid.push_back({"expert slots without GPU expert mode", stray_slots});
    auto expert_noservice = expert; expert_noservice.service = false;
    invalid.push_back({"GPU expert mode requires service recovery", expert_noservice});
    auto expert_norecovery = expert; expert_norecovery.recovery = false;
    invalid.push_back({"GPU expert mode requires recovery", expert_norecovery});
    auto expert_rank = expert; expert_rank.expert_slots = 0;
    invalid.push_back({"GPU placement without slots", expert_rank});
    auto expert_layer = expert; expert_layer.super = 8;
    invalid.push_back({"GPU expert mode cannot be layer-major", expert_layer});
    auto cap_noservice = base; cap_noservice.service_cap = 4;
    invalid.push_back({"service cap without service", cap_noservice});
    auto no_service_recovery = service_layer; no_service_recovery.recovery = false;
    invalid.push_back({"layer service requires recovery", no_service_recovery});
    auto deferred_norecovery = service_deferred; deferred_norecovery.recovery = false;
    invalid.push_back({"deferred checks require service recovery", deferred_norecovery});
    auto misaligned = layer; misaligned.super = 7;
    invalid.push_back({"layer-major super not a chunk multiple", misaligned});
    auto small_window = layer_recovery; small_window.frame = 97;
    invalid.push_back({"layer-major recovery frame too small", small_window});
    auto stale_super = service_layer; stale_super.prefill = 21;
    invalid.push_back({"layer service super must match the prompt", stale_super});
    for (const auto& c : invalid)
        expect(rejected([&] { hello(c.plan); }), c.name);

    // Verify/Drain/Cancel requests carry a reserved decision word at offset 12; Ack responses
    // carry [position u64][prefix u64] there instead, so a nonzero prefix high word is valid.
    const Frame drain{Label{Session{1}, 9, 1, 5, 0, Op::Drain}, Bytes(24)};
    const auto ack_label = response(drain.label);
    expect(ack_label.op == Op::Ack && shape(base, ack_label).bytes == base.decision_bytes(), "ack decision shape");
    Frame ack{ack_label, Bytes(base.decision_bytes())};
    put(ack.data, 0, 5ull);
    put(ack.data, 8, 0x1122334455667788ull);
    validate(base, ack, crc32c(ack.data));
    Frame drain_bad = drain;
    put(drain_bad.data, 12, 1u);
    expect(rejected([&] { validate(base, drain_bad, crc32c(drain_bad.data)); }), "drain reserved decision field");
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
    put(start.data, Plan::Field::prefill, 5u);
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
        expect(shape(cached, request.label).bytes == Plan::kHelloExpertBytes &&
               get<uint32_t>(request.data, Plan::Field::capability) == Plan::kCapExpert &&
               get<uint32_t>(request.data, Plan::Field::expert_slots) == 128 &&
               get<uint64_t>(request.data, Plan::Field::placement) == cached.placement,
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
    put(gpu_offer.data, Plan::Field::prefill, 0u);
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
    for (auto [offset, value] : {std::pair{Plan::Field::prefill, 32u}, {Plan::Field::cut, 2u},
                                 {Plan::Field::capability, 2u}, {Plan::Field::window_width, 8u}}) {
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
        expect(offer.data.size() == Plan::kHelloLayerBytes &&
               get<uint32_t>(offer.data, Plan::Field::capability) == Plan::kCapServiceLayer &&
               get<uint32_t>(offer.data, Plan::Field::window_width) == 1 &&
               get<uint32_t>(offer.data, Plan::Field::super) == size,
               "service negotiates an even layout for this prompt only");
        admit(layers, offer, crc32c(offer.data));
        expect(layers.prefill == rows && layers.super == size, "admitted service prompt");
    }
    expect(layers.fragmented() && layers.split_position() == 8, "partial reply at the second block");
    expect(shape(layers, {session, 2, 2, 0, 1, Op::Result}).bytes == 40, "single native result fits");
    rejects([&] { shape(layers, {session, 2, 2, 0, 2, Op::Verify}); }, "layer service is T=1 only");
    rejects([&] { shape(layers, {session, 2, 2, 0, 0, Op::Resume}); }, "layer service cannot resume");
    for (auto [offset, value] : {std::pair{Plan::Field::prefill, 0u}, {Plan::Field::frame, 96u},
                                 {Plan::Field::capability, Plan::kCapLayerRecovery},
                                 {Plan::Field::capability, Plan::kCapServiceLayerDeferred},
                                 {Plan::Field::super, 0u}, {Plan::Field::super, 12u}}) {
        auto wrong = offer;
        put(wrong.data, offset, value);
        rejects([&] { admit(layers, wrong, crc32c(wrong.data)); }, "refuse inconsistent layer service plan");
        expect(layers.prefill == 13 && layers.super == 8, "failed admission cannot mutate the live plan");
    }
    client.defer_checks = true;
    offer.data = hello(client);
    expect(get<uint32_t>(offer.data, Plan::Field::capability) == Plan::kCapServiceLayerDeferred,
               "deferred layer service");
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
    check_plan_table();
    check_service();
    check_wire();
    check_windows();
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
