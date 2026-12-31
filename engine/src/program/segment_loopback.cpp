// The loopback probes and the single-sequence service share one transport and executor.
#include "segment_tcp.hpp"
#include "segment_probe.hpp"
#include "segment_crc.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/program/segment_window.hpp"

#include <charconv>
#include <iostream>
#include <optional>

namespace strata::program::parity {
namespace {
using namespace wire;
using Tokens = std::vector<int32_t>;
using History = std::vector<int64_t>;
using prefill::Prefill;

uint64_t prefix(const History& history) {
    return core::session_hash64(history.data(), history.size() * sizeof(int64_t), 0);
}
void check(bool ok, const std::string& err) {
    if (!ok) throw std::runtime_error(err);
}

auto checkpoint_fields(const core::ConversationCheckpoint& saved) {
    return std::array{&saved.gdn, &saved.ple, &saved.tails, &saved.dead, &saved.block_pos};
}

auto checkpoint_storage(const core::ConversationCheckpoint& saved) {
    const auto fields = checkpoint_fields(saved);
    std::array<uintptr_t, fields.size()> addresses{};
    std::transform(fields.begin(), fields.end(), addresses.begin(),
                   [](const auto* field) { return reinterpret_cast<uintptr_t>(field->data()); });
    return addresses;
}

uint32_t checksum(const core::ConversationCheckpoint& saved, decltype(&crc32c) update = crc32c,
                  uint64_t* bytes = nullptr) {
    uint32_t crc = 0;
    for (const auto* field : checkpoint_fields(saved)) {
        crc = update(*field, crc);
        if (bytes) *bytes += field->size();
    }
    return crc;
}

struct SnapshotStats {
    unsigned count = 0, reuses = 0;
    uint64_t copy_bytes = 0, view_bytes = 0;
    uint64_t total_ns = 0, read_ns = 0, copy_ns = 0, hash_ns = 0, crc_ns = 0, crc_bytes = 0;
    core::SessionIdentityBuilder trace{0};
};

struct Stage {
    std::string err;
    LayerSegment segment;
    kernels::cpu::ExpertPool pool{4, false};
    SegmentWindow window;
    std::unique_ptr<Prefill> prompt;
    History history;
    core::SessionIdentityBuilder head_state{0};
    core::ConversationCheckpoint saved;
    uint64_t base_state = 0;
    uint32_t saved_crc = 0;
    unsigned commits = 0, chunks = 0, cancels = 0, timeouts = 0;
    uint64_t state_checks = 0, state_check_ns = 0, client_ack_ns = 0;
    SnapshotStats snapshot;
    decltype(&crc32c) snapshot_crc = crc32c;
    bool reuse_checkpoint = false, snapshot_views = false;
    std::optional<size_t> stop_pos;
    std::string scenario;
    bool serving = false, initialized = false;

    void reset() {
        check(window.resume(0, err) && segment.reset_session(err), err);
        history.clear();
        saved = {};
        base_state = saved_crc = 0;
        commits = chunks = cancels = timeouts = 0;
        state_checks = state_check_ns = client_ack_ns = 0;
        snapshot = {};
        stop_pos.reset();
    }

    uint64_t digest(bool before_window = false) {
        if (scenario.empty() && !serving) return 0;
        const auto started = Clock::now();
        core::SessionIdentityBuilder state(prefix(history));
        SnapshotCapture target{saved, reuse_checkpoint, before_window && snapshot_views ? &state : nullptr};
        const auto reading = Clock::now();
        Result got(0, 1, 1, false);
        check(capture(segment, history, got, err, before_window ? &target : nullptr), err);
        const auto captured = Clock::now();
        if (!target.direct) {
            for (const auto& tensor : got.state) observe(state, tensor);
        }
        const auto value = state.digest();
        const auto hashed = Clock::now();
        ++state_checks;
        state_check_ns += elapsed_ns(started, hashed);
        if (before_window) {
            snapshot.read_ns += elapsed_ns(reading, captured) - target.copy_ns - target.hash_ns;
            snapshot.copy_ns += target.copy_ns;
            snapshot.hash_ns += elapsed_ns(started, reading) + target.hash_ns + elapsed_ns(captured, hashed);
            snapshot.copy_bytes += target.copy_bytes;
            snapshot.view_bytes += target.view_bytes;
        }
        return value;
    }
    void verify(const Tokens& ids, std::span<const float> input, std::span<int32_t> predictions) {
        if (!scenario.empty() || (serving && !segment.layer_begin())) {
            require(window.idle(), "pending window owns checkpoint");
            const auto previous = checkpoint_storage(saved);
            const auto started = Clock::now();
            base_state = digest(true);
            const auto captured = Clock::now();
            saved_crc = checksum(saved, snapshot_crc, &snapshot.crc_bytes);
            const auto finished = Clock::now();
            snapshot.crc_ns += elapsed_ns(captured, finished);
            snapshot.total_ns += elapsed_ns(started, finished);
            ++snapshot.count;
            if (previous == checkpoint_storage(saved)) ++snapshot.reuses;
            snapshot.trace.u64("state", base_state);
            snapshot.trace.u64("crc", saved_crc);
        }
        check(window.verify(history.size(), ids, input, predictions, err), err);
    }
    void cancel() {
        require(std::equal(history.begin(), history.end(), saved.ids.begin(), saved.ids.end()) &&
                saved_crc == checksum(saved), "invalid base checkpoint");
        check(window.cancel(saved, err), err);
        require(window.output().empty() && digest() == base_state, "cancel changed committed state");
        ++cancels;
    }

    uint64_t open(SegmentOptions opts, int64_t cut, bool head) {
        if (head) opts.layer_end = cut;
        else opts.layer_begin = cut;
        check(segment.open(opts, err) && segment.open_experts(err), err);
        core::SessionInputs inputs;
        inputs.native_dense = gguf_split_paths(opts.native_dense_gguf);
        inputs.ple = opts.ple_gguf;
        inputs.pack = opts.pack;
        inputs.experts = segment.experts()->model_inputs();
        auto files = core::session_model_inputs(inputs);
        files.push_back({"pack index", opts.pack + "/index.txt"});
        files.push_back({"pack dense", opts.pack + "/dense.bin"});
        uint64_t model;
        check(core::session_model_fingerprint(files, model, err), err);
        return model;
    }
    void init_prompt(const Plan& p, Prefill::ExternalHandoff handoff, Result* rows = nullptr) {
        if (!p.prefill) return;
        prompt = std::make_unique<Prefill>();
        prompt->set_stage(segment.layer_begin(), segment.layer_end(), nullptr);
        if (handoff) prompt->set_external_handoff(std::move(handoff));
        if (rows) {
            prompt->observe_before_layer = p.cut;
            prompt->on_layer_rows = record(rows->boundary);
            prompt->on_chunk = record(rows->output);
        }
        check(prompt->init(segment.weights(), segment.geometry(), segment.session(), segment.experts(), nullptr,
                           nullptr, p.chunk, segment.stream(), err), err);
    }
    void chunk(const Plan& p, std::span<const int64_t> ids, const float* input = nullptr) {
        const bool single = p.prefill <= p.chunk;
        if (input) prompt->set_external_rows(input, single);
        else prompt->force_chunk(p.chunk, single, false);
        check(prompt->run(ids.data(), ids.size(), history.size(), err), err);
        history.insert(history.end(), ids.begin(), ids.end());
        const auto& stats = prompt->stats();
        ++chunks;
        require(stats.chunk_major_rows == (int64_t) history.size() && stats.chunks == chunks &&
                !stats.experts_cpu && !stats.experts_resident, "unexpected prefill path");
    }
    void begin_windows() {
        prompt.reset();
        if (initialized) check(window.resume(history.size(), err), err);
        else {
            check(window.init(segment, pool, history.size(), err), err);
            initialized = true;
        }
    }
    void commit(const Tokens& ids, uint32_t keep, Result* got = nullptr) {
        check(window.commit(history.size(), keep, err), err);
        history.insert(history.end(), ids.begin(), ids.begin() + keep);
        require(window.position() == (int64_t) history.size(), "wrong commit position");
        if (got) check(capture(segment, history, *got, err), err);
        ++commits;
    }
    void done(const Plan& plan, const Channel& channel, unsigned replays, const char* finish = nullptr,
              size_t cursor = 0) const {
        if (finish) std::printf("DONE ");
        std::printf("{\"event\":\"service\",\"role\":\"%s\",\"epoch\":%llu,\"cut\":%u,\"n\":%u,\"chunk\":%u,"
                    "\"chunks\":%u,\"commits\":%u,\"pos\":%zu,\"replays\":%u,\"reconnects\":%u,\"bytes_tx\":%llu,"
                    "\"bytes_rx\":%llu,\"model\":\"%016llx\",\"prefix\":\"%016llx\","
                    "\"state_checks\":%llu,\"state_check_ns\":%llu",
                    finish ? "tail" : "head", (unsigned long long) channel.epoch, plan.cut, plan.prefill + 1,
                    plan.chunk, chunks, commits, history.size(), replays, channel.reconnects,
                    (unsigned long long) channel.sent, (unsigned long long) channel.received,
                    (unsigned long long) plan.model, (unsigned long long) prefix(history),
                    (unsigned long long) state_checks, (unsigned long long) state_check_ns);
        if (finish) std::printf(",\"finish\":\"%s\",\"cursor\":%zu,\"client_ack_ns\":%llu",
                                finish, cursor, (unsigned long long) client_ack_ns);
        else std::printf(",\"cancels\":%u,\"snapshots\":%u,\"snapshot_ns\":%llu,\"snapshot_read_ns\":%llu,"
                         "\"snapshot_copy_ns\":%llu,\"snapshot_hash_ns\":%llu,\"snapshot_crc_ns\":%llu,"
                         "\"snapshot_crc_bytes\":%llu,\"snapshot_trace\":\"%016llx\",\"snapshot_crc\":\"%s\","
                         "\"snapshot_reuses\":%u,\"snapshot_copy_bytes\":%llu,\"snapshot_view_bytes\":%llu",
                         cancels, snapshot.count, (unsigned long long) snapshot.total_ns,
                         (unsigned long long) snapshot.read_ns, (unsigned long long) snapshot.copy_ns,
                         (unsigned long long) snapshot.hash_ns, (unsigned long long) snapshot.crc_ns,
                         (unsigned long long) snapshot.crc_bytes, (unsigned long long) snapshot.trace.digest(),
                         snapshot_crc == crc32c ? "scalar" : "sse42", snapshot.reuses,
                         (unsigned long long) snapshot.copy_bytes, (unsigned long long) snapshot.view_bytes);
        std::puts("}");
        require(std::fflush(stdout) == 0, "service output failed");
    }
    void report(const Plan& p, const Channel& ch, unsigned replays, const Tokens& greedy, size_t count,
                const DecisionLog* log = nullptr) const {
        std::printf("{\"event\":\"loopback\",\"ok\":true,\"role\":\"%s\",\"cut\":%u,\"n\":%u,\"chunk\":%u,\"chunks\":%u,"
                    "\"commits\":%u,\"pos\":%zu,\"replays\":%u,\"bytes_tx\":%llu,\"bytes_rx\":%llu,\"model\":\"%016llx\","
                    "\"head_state\":\"%016llx\",\"prefix\":\"%016llx\"", segment.layer_begin() ? "tail" : "head",
                    p.cut, p.prefill + 1, p.chunk, chunks, commits, history.size(), replays,
                    (unsigned long long) ch.sent, (unsigned long long) ch.received, (unsigned long long) p.model,
                    (unsigned long long) head_state.digest(), (unsigned long long) prefix(history));
        if (p.recovery) {
            std::printf(",\"scenario\":\"%s\",\"reconnects\":%u,\"cancels\":%u,\"stop_pos\":%zu",
                        scenario.c_str(), ch.reconnects, cancels, stop_pos.value());
            if (log) {
                std::printf(",\"cursor\":%zu,\"timeouts\":%u,\"decisions\":[", log->cursor(), timeouts);
                for (const auto& entry : log->entries())
                    std::printf("%s[%llu,%zu]", &entry == &log->entries().front() ? "" : ",",
                                (unsigned long long) entry.seq, entry.end);
                std::printf("]");
            }
        }
        if (log) {
            std::printf(",\"state_tensors\":%zu,\"vocab\":%u,\"greedy\":[", count, p.vocab);
            for (size_t i = 0; i < greedy.size(); ++i) std::printf("%s%d", i ? "," : "", greedy[i]);
            std::printf("]");
        }
        std::puts("}");
    }
};

bool worker(Stage& a, const Plan& p, Channel& ch, service::Fault fault = service::Fault::None) {
    Progress progress;
    Exchange cache;
    Tokens pending;
    Bytes hidden;
    auto execute = [&](const Frame& f) -> Bytes {
        const auto& h = f.label;
        const auto keep = progress.advance(p, f);
        if (h.op == Op::Hello) {
            a.init_prompt(p, [&](const float* r, int64_t n, int64_t pos, std::string& e) {
                if (!hidden.empty() || pos != (int64_t) a.history.size() || pos + n != (int64_t) progress.pos)
                    return fail(e, "unexpected handoff");
                hidden.resize(n * p.residual);
                std::memcpy(hidden.data(), r, hidden.size());
                return true;
            });
            if (!p.prefill) a.begin_windows();
            return f.data;
        }
        if (h.op == Op::Prefill) {
            History ids(h.rows);
            for (size_t i = 0; i < ids.size(); ++i) ids[i] = get<int32_t>(f.data, i * 4);
            a.chunk(p, ids);
            return std::exchange(hidden, {});
        }
        if (keep) {
            if (h.op == Op::Drain || p.recovery) {
                auto next = a.history;
                next.insert(next.end(), pending.begin(), pending.begin() + keep);
                require(get<uint64_t>(f.data, 16) == prefix(next), "wrong decision prefix");
            }
            if (p.service) a.commit(pending, keep);
            else {
                Result got(0, 1, 1, false);
                a.commit(pending, keep, &got);
                for (const auto& t : got.state) observe(a.head_state, t);
            }
        }
        require(h.pos == a.history.size(), "head position mismatch");
        Bytes out(p.decision_bytes());
        if (p.recovery) put(out, 16, p.service ? prefix(a.history) : a.head_state.digest());
        if (h.op == Op::Drain || h.op == Op::Cancel || h.op == Op::Resume) {
            require(get<uint64_t>(f.data, h.op == Op::Resume ? 0 : 16) == prefix(a.history), "wrong prefix");
            if (h.op == Op::Cancel) {
                a.cancel();
                pending.clear();
            } else if (h.op == Op::Drain && !keep) a.begin_windows();
            put(out, 0, h.pos); put(out, 8, prefix(a.history));
            return out;
        }
        if (p.recovery) require(get<uint64_t>(f.data, 16) == prefix(a.history), "wrong verify prefix");
        pending.resize(h.rows);
        std::memcpy(pending.data(), f.data.data() + p.decision_bytes(), h.rows * 4);
        a.verify(pending, {}, {});
        const auto hand = a.window.output();
        put(out, 0, get<uint64_t>(f.data, 0)); put(out, 8, h.pos);
        out.resize(p.decision_bytes() + hand.size_bytes());
        std::memcpy(out.data() + p.decision_bytes(), hand.data(), hand.size_bytes());
        return out;
    };
    Frame request;
    auto status = progress.status(p, {}, prefix(a.history));
    std::optional<uint64_t> state;
    if (!p.defer_checks) state = a.digest();
    bool recovering = false, stalled = false, opening = p.service;
    uint64_t retry_seq = 0;
    for (;;) {
        try {
            if (!ch.receive(request, nullptr, progress.finished && !p.recovery, opening)) break;
            const auto h = request.label;
            if (opening && h.op == Op::Quit && !recovering) return false;
            opening = false;
            if (recovering) {
                const auto last = get<uint64_t>(status, 0);
                require(h.op == Op::Status && (h.seq == last || h.seq == last + 1) && state && *state == a.digest(),
                        "reconnect requires matching session state");
                if (fault == service::Fault::Retry && ch.reconnects == 1) throw Disconnect("injected STATE loss");
                ch.send({response(h), status});
                retry_seq = h.seq;
                recovering = false;
                continue;
            }
            require(!retry_seq || retry_seq == h.seq, "wrong request after status");
            retry_seq = 0;
            if (h.op == Op::Close) {
                require(progress.finished && h.seq == get<uint64_t>(status, 0) + 1 && h.pos == progress.pos &&
                        get<uint64_t>(request.data, 0) == prefix(a.history), "unconfirmed close");
                break;
            }
            if (a.scenario == "reconnect" && h.op == Op::Verify && h.rows == 3 && !stalled) {
                stalled = true;
                continue;
            }
            bool drop = false;
            const auto& reply = cache.handle(std::move(request), [&](const Frame& frame) {
                auto out = execute(frame);
                if (p.recovery) {
                    status = progress.status(p, frame, prefix(a.history));
                    if (p.defer_checks) state.reset();
                    else state = a.digest();
                    if (progress.finished && !a.stop_pos) a.stop_pos = progress.pos;
                    drop = !p.service && (h.op == Op::Cancel || (a.scenario == "reconnect" &&
                           ((h.op == Op::Prefill && !h.pos) || (h.op == Op::Verify && h.rows == 8) || progress.finished)));
                    if (fault == service::Fault::Retry)
                        drop = (h.op == Op::Prefill && !h.pos) || (h.op == Op::Verify && !a.commits) || progress.finished;
                }
                return out;
            });
            if (drop) throw Disconnect("injected response loss");
            ch.send(reply);
        } catch (const Disconnect&) {
            if (!state) state = a.digest();
            ch.connect();
            recovering = true;
        }
    }
    if (p.service) {
        require(fault != service::Fault::Closed, "injected CLOSED loss");
        request.label.op = Op::Closed;
        ch.send(request);
        a.done(p, ch, cache.replays);
    } else a.report(p, ch, cache.replays, {}, 0);
    return true;
}

struct Peer {
    Stage& tail;
    const Plan& plan;
    Channel& channel;
    Session session;
    Progress progress{};
    Bytes status = progress.status(plan, {}, prefix({}));
    uint64_t seq = 0;
    unsigned replays = 0;
    uint64_t decision = 0;
    uint32_t keep = 0;

    Bytes call(Op op, uint32_t rows, Bytes data) {
        const Frame request{{session, channel.epoch, ++seq, tail.history.size(), rows, op}, std::move(data)};
        const auto answer = response(request.label);
        Frame reply;
        if (!plan.recovery) {
            Frame first;
            if (op == Op::Hello) channel.send_hello_twice(request);
            else channel.send(request);
            channel.receive(first, &answer);
            if (op != Op::Hello) channel.send(request);
            channel.receive(reply, &answer);
            require(first == reply, "retry changed response");
            ++replays;
            return std::move(reply.data);
        }
        std::optional<uint64_t> local;
        if (!plan.defer_checks) local = tail.digest();
        auto next = tail.history;
        if (op == Op::Prefill)
            for (uint32_t row = 0; row < rows; ++row) next.push_back(get<int32_t>(request.data, row * 4));
        progress.advance(plan, request);
        require(progress.pos == next.size(), "coordinator history disagrees with decision");
        auto after = progress.status(plan, request, prefix(next));
        bool reconnect = false;
        for (;;) {
            try {
                if (reconnect) {
                    channel.connect();
                    const Frame query{{session, channel.epoch, seq, tail.history.size(), 0, Op::Status}, hello(plan)};
                    const auto expected = response(query.label);
                    channel.send(query);
                    channel.receive(reply, &expected);
                    require(local && *local == tail.digest(), "tail changed while disconnected");
                    if (reconcile(reply.data, status, after)) ++replays;
                }
                channel.send(request);
                if (!reconnect && tail.scenario == "reconnect" && op == Op::Verify && rows == 3)
                    channel.timeout(250);
                channel.receive(reply, &answer);
                if (answer.op == Op::Ack || answer.op == Op::Result) {
                    const auto expected = plan.service ? prefix(tail.history) : tail.head_state.digest();
                    require(get<uint64_t>(reply.data, 16) == expected, "head commit state mismatch");
                }
                status = std::move(after);
                return std::move(reply.data);
            } catch (const Disconnect& failure) {
                if (failure.timeout) ++tail.timeouts;
                if (!local) local = tail.digest();
                reconnect = true;
            }
        }
    }
    void barrier(Op op) {
        Bytes data(op == Op::Resume ? 8 : 24);
        if (op != Op::Resume) {
            put(data, 0, decision);
            put(data, 8, keep);
        }
        put(data, data.size() - 8, prefix(tail.history));
        auto ack = call(op, 0, std::move(data));
        require(get<uint64_t>(ack, 0) == tail.history.size() && get<uint64_t>(ack, 8) == prefix(tail.history), "wrong ACK");
        decision = keep = 0;
    }
    void start(const History& prompt, Result* expected = nullptr) {
        call(Op::Hello, 0, hello(plan));
        if (plan.prefill) {
            Result got(expected ? plan.prefill : 0, plan.chunk, plan.residual / 4, true);
            tail.init_prompt(plan, {}, expected ? &got : nullptr);
            for (uint32_t pos = 0; pos < plan.prefill; pos += plan.chunk) {
                const auto count = std::min(plan.chunk, plan.prefill - pos);
                Bytes data(count * 4);
                for (uint32_t row = 0; row < count; ++row) put<int32_t>(data, row * 4, int32_t(prompt[pos + row]));
                auto hidden = call(Op::Prefill, count, std::move(data));
                std::vector<float> rows(hidden.size() / sizeof(float));
                std::memcpy(rows.data(), hidden.data(), hidden.size());
                tail.chunk(plan, {prompt.data() + pos, count}, rows.data());
            }
            if (expected) {
                const auto width = expected->output.width;
                check(got.complete(tail.err) && expected->complete(tail.err) &&
                      same(expected->boundary.data, got.boundary.data, "boundary", tail.err, width) &&
                      same(expected->output.data, got.output.data, "output", tail.err, width), tail.err);
            }
            barrier(Op::Drain);
        }
        tail.begin_windows();
    }
    std::vector<float> verify(const Tokens& ids) {
        const size_t offset = plan.decision_bytes();
        Bytes data(offset + ids.size() * 4);
        put(data, 0, decision); put(data, 8, keep);
        if (plan.recovery) put(data, 16, prefix(tail.history));
        std::memcpy(data.data() + offset, ids.data(), ids.size() * 4);
        auto answer = call(Op::Verify, uint32_t(ids.size()), std::move(data));
        require(get<uint64_t>(answer, 0) == decision && get<uint64_t>(answer, 8) == tail.history.size(), "wrong decision ACK");
        std::vector<float> hand((answer.size() - offset) / sizeof(float));
        std::memcpy(hand.data(), answer.data() + offset, hand.size() * sizeof(float));
        return hand;
    }
    void close() {
        if (!plan.recovery) return;
        require(progress.finished, "missing terminal ACK");
        Bytes data(8);
        put(data, 0, prefix(tail.history));
        Frame close{{session, channel.epoch, seq + 1, tail.history.size(), 0, Op::Close}, std::move(data)};
        channel.send(close);
        if (plan.service) {
            close.label.op = Op::Closed;
            Frame confirmation;
            try {
                channel.receive(confirmation, &close.label);
            } catch (const Disconnect&) {
                throw std::runtime_error("missing CLOSED");
            }
            require(confirmation == close, "unconfirmed service close");
        }
    }
};

void coordinator(Stage& b, const Plan& p, Channel& ch, Session session, const History& prompt,
                 Result& expected, std::vector<Result>& ref) {
    Peer peer{b, p, ch, session};
    DecisionLog log;
    Tokens greedy;
    auto publish = [&](uint64_t decision) {
        if (decision) log.confirm(decision);
        log.publish([&](size_t index, int32_t id) {
            if (index != greedy.size() + 1 || id != ref.at(index - 1).greedy) return false;
            greedy.push_back(id);
            return true;
        });
    };
    auto barrier = [&](Op op) {
        const auto decision = peer.decision;
        peer.barrier(op);
        if (op == Op::Drain) publish(decision);
    };
    peer.start(prompt, &expected);
    const size_t state_count = ref.front().state.size();
    const auto eos = b.scenario == "eos-first" ? ref.front().greedy : b.scenario == "eos-window" ? ref.at(3).greedy : -1;
    const size_t limit = b.scenario == "limit" ? 1 : ref.size();
    auto step = [&](int t, int accepted, bool continuation) {
        const auto offset = log.output().size();
        Tokens ids(t), pred(t);
        ids[0] = offset ? log.output().back() : int32_t(prompt.back());
        for (int i = 1; i < t; ++i) ids[i] = int32_t(ref.at(offset + i - 1).greedy);
        if (accepted < t) ids[accepted] = (ids[accepted] + 1) % p.vocab;
        auto hand = peer.verify(ids);
        publish(peer.decision);
        b.verify(ids, hand, pred);
        require(greedy_keep(ids, pred) == accepted, "wrong acceptance");
        peer.decision = peer.seq;
        if (!continuation && (b.scenario == "cancel-first" || b.scenario == "bad-checkpoint" ||
                              (b.scenario == "cancel" && t == 8))) {
            if (b.scenario == "bad-checkpoint") b.saved.gdn.at(0) ^= 1;
            b.cancel();
            peer.keep = 0;
            barrier(Op::Cancel);
            return false;
        }
        peer.keep = log.record(peer.decision, std::span(pred).first(accepted), continuation ? -1 : int32_t(eos),
                               continuation ? 1 : limit - offset);
        Result got(0, 1, 1, false);
        got.logits.resize(p.vocab);
        for (uint32_t i = 0; i < peer.keep; ++i) {
            const auto& serial = ref.at(offset + i);
            require(b.window.copy_logits(i, got.logits), "missing logits");
            check(same(serial.logits, got.logits, "logits", b.err), b.err);
            require(serial.greedy == pred[i], "wrong greedy ID");
        }
        b.commit(ids, peer.keep, &got);
        const auto& serial = ref.at(log.output().size() - 1);
        auto split = std::find_if(serial.state.begin(), serial.state.end(), [&](const Tensor& x) {return x.layer >= p.cut;});
        for (auto it = serial.state.begin(); it != split; ++it) observe(b.head_state, *it);
        check(compare_state({split, serial.state.end()}, got.state, b.err), b.err);
        return log.output().size() < limit && log.output().back() != eos;
    };
    for (auto [t, accepted] : {std::pair{1,1}, {3,1}, {8,6}, {2,2}}) {
        if (!step(t, accepted, false)) break;
    }
    if (peer.decision) barrier(Op::Drain);
    b.stop_pos = b.history.size();
    if (log.output().size() < ref.size()) {
        barrier(Op::Resume);
        step(1, 1, true);
        barrier(Op::Drain);
    }
    peer.close();
    require(greedy == log.output(), "missing client output");
    b.report(p, ch, peer.replays, greedy, state_count, &log);
}

void generate(Peer& peer, const service::Request& request, const History& eos) {
    auto& tail = peer.tail;
    auto& channel = peer.channel;
    DecisionLog log;
    bool stop = false;
    auto publish = [&](uint64_t seq) {
        log.confirm(seq);
        log.publish([&](size_t index, int32_t id) {
            std::printf("T %d %llu %zu\n", id, (unsigned long long) channel.epoch, index);
            if (std::fflush(stdout)) return false;
            const auto started = Clock::now();
            stop = service::stop(service::line(std::cin, 64), channel.epoch, index);
            tail.client_ack_ns += elapsed_ns(started);
            return true;
        });
    };
    peer.start(request.prompt);
    Tokens ids{int32_t(request.prompt.back())}, pred(1);
    const char* finish = "length";
    for (;;) {
        auto hand = peer.verify(ids);
        if (peer.decision) publish(peer.decision);
        peer.decision = peer.seq;
        if (stop) {
            peer.keep = 0;
            peer.barrier(Op::Cancel);
            finish = "cancel";
            break;
        }
        tail.verify(ids, hand, pred);
        require(pred.front() >= 0 && uint32_t(pred.front()) < peer.plan.vocab, "invalid greedy prediction");
        peer.keep = log.record(peer.decision, pred, -1, request.limit - log.output().size());
        tail.commit(ids, peer.keep);
        ids.front() = pred.front();
        const bool ended = std::find(eos.begin(), eos.end(), pred.front()) != eos.end();
        if (ended || log.output().size() == request.limit) {
            const auto last = peer.decision;
            peer.barrier(Op::Drain);
            publish(last);
            if (ended) finish = "stop";
            break;
        }
    }
    require(log.output().size() == log.cursor() && tail.history.size() == peer.plan.prefill + log.cursor(),
            "unconfirmed service output");
    peer.close();
    tail.done(peer.plan, channel, peer.replays, finish, log.cursor());
}

void serve(Stage& stage, Plan& plan, Channel& channel, Session session, const service::Options& options, bool head) {
    require(core::Verifier::nan_guard_on(), "service requires the non-finite logits guard");
    if (!head) {
        std::printf("READY %u ack\n", plan.context);
        std::fflush(stdout);
    }
    for (;;) {
        if (head) {
            if (!worker(stage, plan, channel, options.fault)) return;
        } else {
            const auto command = service::line(std::cin, 32 + 12 * plan.context);
            if (command == "QUIT") {
                channel.send({{session, channel.epoch, 1, 0, 0, Op::Quit}, {}});
                return;
            }
            const auto request = service::parse(command, plan.context, plan.vocab);
            plan.prefill = uint32_t(request.prompt.size() - 1);
            Peer peer{stage, plan, channel, session};
            generate(peer, request, options.eos);
        }
        stage.reset();
        channel.next_epoch();
    }
}
}  // namespace

void loopback(const SegmentOptions& base, int64_t cut, const History& prompt, int64_t chunk,
              const std::string& hex, uint16_t port, const std::string& scenario, const service::Options& options) {
    require(scenario.empty() || scenario == "bad-checkpoint" || scenario == "reconnect" || scenario == "limit" ||
            scenario == "eos-first" || scenario == "eos-window" || scenario == "cancel-first" || scenario == "cancel",
            "unknown recovery scenario");
    Session session{};
    for (size_t i = 0; i < session.size(); ++i) {
        const char* at = hex.data() + i * 2;
        auto parsed = std::from_chars(at, at + 2, session[i], 16);
        if (parsed.ec != std::errc{} || parsed.ptr != at + 2) throw std::invalid_argument("invalid session ID");
    }
    const auto& g = core::kCompiledGeometry;
    const bool serving = !options.eos.empty();
    const auto n = serving ? 0u : uint32_t(prompt.size() - 1);
    if ((!serving && prompt.size() + Plan::width + 1 > (size_t) base.max_context) || session == Session{})
        throw std::invalid_argument("invalid context or empty session");
    Plan p{0, uint32_t(cut), uint32_t(base.max_context), uint32_t(chunk), n, uint32_t(g.n_vocab),
           uint32_t(g.hc_dim() * 4), uint32_t(core::Verifier::handoff_floats(g) * 4), serving || !scenario.empty(),
           serving, options.defer_checks};
    require(uint64_t(p.chunk) * p.residual <= p.cap, "chunk exceeds frame cap");
    Result rows(port ? n : 0, chunk, g.hc_dim(), true);
    std::vector<Result> ref;
    if (port && !serving) ref = serial_reference(base, cut, prompt, chunk, &rows);
    // The listener holds no GPU allocations while the peer computes its reference.
    Channel ch(port, p, session);
    Stage stage;
    stage.scenario = scenario;
    stage.serving = serving;
    if (!port) {
        stage.snapshot_crc = service::snapshot_crc(options.fast_snapshot_crc);
        stage.reuse_checkpoint = options.reuse_checkpoint;
        stage.snapshot_views = options.snapshot_views;
    }
    p.model = stage.open(base, cut, !port);
    if (serving) serve(stage, p, ch, session, options, !port);
    else if (port) coordinator(stage, p, ch, session, prompt, rows, ref);
    else worker(stage, p, ch);
}
}  // namespace strata::program::parity
