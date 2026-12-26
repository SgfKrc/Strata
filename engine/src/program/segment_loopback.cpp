// Loopback probe. The head handles v1 requests only. The tail runs the serial
// reference before opening the connection, then drives a single sequence.
#include "segment_tcp.hpp"
#include "segment_probe.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/program/segment_window.hpp"

#include <charconv>
#include <optional>

namespace strata::program::parity {
namespace {
using namespace wire;
using Tokens = std::vector<int32_t>;
using History = std::vector<int64_t>;
using prefill::Prefill;

// Compare head tensors on the measurement channel. No KV, checkpoints or
// reference logits enter the activation stream.
void observe(core::SessionIdentityBuilder& digest, const Tensor& t) {
    digest.i64("layer", t.layer);
    digest.bytes(t.name, t.bytes.data(), t.bytes.size());
}
uint64_t prefix(const History& history) {
    return core::session_hash64(history.data(), history.size() * sizeof(int64_t), 0);
}
void check(bool ok, const std::string& err) {
    if (!ok) throw std::runtime_error(err);
}

uint32_t checksum(const core::ConversationCheckpoint& saved) {
    uint32_t crc = 0;
    for (const auto* field : {&saved.gdn, &saved.ple, &saved.tails, &saved.dead, &saved.block_pos})
        crc = crc32c(*field, crc);
    return crc;
}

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
    std::optional<size_t> stop_pos;
    std::string scenario;

    uint64_t digest(core::ConversationCheckpoint* checkpoint = nullptr) {
        if (scenario.empty()) return 0;
        Result got(0, 1, 1, false);
        check(capture(segment, history, got, err, checkpoint), err);
        core::SessionIdentityBuilder state(prefix(history));
        for (const auto& tensor : got.state) observe(state, tensor);
        return state.digest();
    }
    void verify(const Tokens& ids, std::span<const float> input, std::span<int32_t> predictions) {
        if (!scenario.empty()) {
            base_state = digest(&saved);
            saved_crc = checksum(saved);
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
        check(window.init(segment, pool, history.size(), err), err);
    }
    void commit(const Tokens& ids, uint32_t keep, Result& got) {
        check(window.commit(history.size(), keep, err), err);
        history.insert(history.end(), ids.begin(), ids.begin() + keep);
        require(window.position() == (int64_t) history.size(), "wrong commit position");
        check(capture(segment, history, got, err), err);
        ++commits;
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

void worker(Stage& a, const Plan& p, Channel& ch) {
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
            Result got(0, 1, 1, false);
            a.commit(pending, keep, got);
            for (const auto& t : got.state) observe(a.head_state, t);
        }
        require(h.pos == a.history.size(), "head position mismatch");
        Bytes out(p.decision_bytes());
        if (p.recovery) put(out, 16, a.head_state.digest());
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
    uint64_t state = a.digest();
    bool recovering = false, stalled = false;
    uint64_t retry_seq = 0;
    for (;;) {
        try {
            if (!ch.receive(request, nullptr, progress.finished && !p.recovery)) break;
            const auto h = request.label;
            if (recovering) {
                const auto last = get<uint64_t>(status, 0);
                require(h.op == Op::Status && (h.seq == last || h.seq == last + 1) && state == a.digest(),
                        "reconnect requires matching session state");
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
                    state = a.digest();
                    if (progress.finished && !a.stop_pos) a.stop_pos = progress.pos;
                    drop = h.op == Op::Cancel || (a.scenario == "reconnect" &&
                           ((h.op == Op::Prefill && !h.pos) || (h.op == Op::Verify && h.rows == 8) || progress.finished));
                }
                return out;
            });
            if (drop) throw Disconnect("injected response loss");
            ch.send(reply);
        } catch (const Disconnect&) {
            ch.connect();
            recovering = true;
        }
    }
    a.report(p, ch, cache.replays, {}, 0);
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

    Bytes call(Op op, uint32_t rows, Bytes data) {
        const Frame request{{session, 1, ++seq, tail.history.size(), rows, op}, std::move(data)};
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
        const auto local = tail.digest();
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
                    const Frame query{{session, 1, seq, tail.history.size(), 0, Op::Status}, hello(plan)};
                    const auto expected = response(query.label);
                    channel.send(query);
                    channel.receive(reply, &expected);
                    require(local == tail.digest(), "tail changed while disconnected");
                    if (reconcile(reply.data, status, after)) ++replays;
                }
                channel.send(request);
                if (!reconnect && tail.scenario == "reconnect" && op == Op::Verify && rows == 3)
                    channel.timeout(250);
                channel.receive(reply, &answer);
                if (answer.op == Op::Ack || answer.op == Op::Result)
                    require(get<uint64_t>(reply.data, 16) == tail.head_state.digest(), "head commit state mismatch");
                status = std::move(after);
                return std::move(reply.data);
            } catch (const Disconnect& failure) {
                if (failure.timeout) ++tail.timeouts;
                reconnect = true;
            }
        }
    }
    void close() {
        if (!plan.recovery) return;
        require(progress.finished, "missing terminal ACK");
        Bytes data(8);
        put(data, 0, prefix(tail.history));
        channel.send({{session, 1, seq + 1, tail.history.size(), 0, Op::Close}, std::move(data)});
    }
};

void coordinator(Stage& b, const Plan& p, Channel& ch, Session session, const History& prompt,
                 Result& expected, std::vector<Result>& ref) {
    Peer peer{b, p, ch, session};
    DecisionLog log;
    Tokens greedy;
    uint64_t decision = 0;
    uint32_t keep = 0;
    auto publish = [&] {
        if (decision) log.confirm(decision);
        log.publish([&](size_t index, int32_t id) {
            if (index != greedy.size() + 1 || id != ref.at(index - 1).greedy) return false;
            greedy.push_back(id);
            return true;
        });
    };
    auto barrier = [&](Op op) {
        Bytes data(op == Op::Resume ? 8 : 24);
        if (op != Op::Resume) {
            put(data, 0, decision);
            put(data, 8, keep);
        }
        put(data, data.size() - 8, prefix(b.history));
        auto ack = peer.call(op, 0, std::move(data));
        require(get<uint64_t>(ack, 0) == b.history.size() && get<uint64_t>(ack, 8) == prefix(b.history), "wrong ACK");
        if (op == Op::Drain) publish();
        decision = keep = 0;
    };
    peer.call(Op::Hello, 0, hello(p));
    if (p.prefill) {
        Result got(p.prefill, p.chunk, p.residual / 4, true);
        b.init_prompt(p, {}, &got);
        for (uint32_t pos = 0; pos < p.prefill; pos += p.chunk) {
            const auto n = std::min(p.chunk, p.prefill - pos);
            Bytes data(n * 4);
            for (uint32_t i = 0; i < n; ++i) put<int32_t>(data, i * 4, int32_t(prompt[pos + i]));
            auto hidden = peer.call(Op::Prefill, n, std::move(data));
            std::vector<float> rows(hidden.size() / sizeof(float));
            std::memcpy(rows.data(), hidden.data(), hidden.size());
            b.chunk(p, {prompt.data() + pos, n}, rows.data());
        }
        const auto width = expected.output.width;
        check(got.complete(b.err) && expected.complete(b.err) &&
              same(expected.boundary.data, got.boundary.data, "boundary", b.err, width) &&
              same(expected.output.data, got.output.data, "output", b.err, width), b.err);
        barrier(Op::Drain);
    }
    b.begin_windows();
    const size_t state_count = ref.front().state.size();
    const auto eos = b.scenario == "eos-first" ? ref.front().greedy : b.scenario == "eos-window" ? ref.at(3).greedy : -1;
    const size_t limit = b.scenario == "limit" ? 1 : ref.size();
    auto step = [&](int t, int accepted, bool continuation) {
        const auto offset = log.output().size();
        Tokens ids(t), pred(t);
        ids[0] = offset ? log.output().back() : int32_t(prompt.back());
        for (int i = 1; i < t; ++i) ids[i] = int32_t(ref.at(offset + i - 1).greedy);
        if (accepted < t) ids[accepted] = (ids[accepted] + 1) % p.vocab;
        Bytes data(p.decision_bytes() + ids.size() * 4);
        put(data, 0, decision); put(data, 8, keep);
        if (p.recovery) put(data, 16, prefix(b.history));
        std::memcpy(data.data() + p.decision_bytes(), ids.data(), ids.size() * 4);
        auto answer = peer.call(Op::Verify, t, std::move(data));
        require(get<uint64_t>(answer, 0) == decision && get<uint64_t>(answer, 8) == b.history.size(), "wrong decision ACK");
        publish();
        std::vector<float> hand((answer.size() - p.decision_bytes()) / 4);
        std::memcpy(hand.data(), answer.data() + p.decision_bytes(), hand.size() * sizeof(float));
        b.verify(ids, hand, pred);
        require(greedy_keep(ids, pred) == accepted, "wrong acceptance");
        decision = peer.seq;
        if (!continuation && (b.scenario == "cancel-first" || (b.scenario == "cancel" && t == 8))) {
            b.cancel();
            keep = 0;
            barrier(Op::Cancel);
            return false;
        }
        keep = log.record(decision, std::span(pred).first(accepted), continuation ? -1 : int32_t(eos),
                          continuation ? 1 : limit - offset);
        Result got(0, 1, 1, false);
        got.logits.resize(p.vocab);
        for (uint32_t i = 0; i < keep; ++i) {
            const auto& serial = ref.at(offset + i);
            require(b.window.copy_logits(i, got.logits), "missing logits");
            check(same(serial.logits, got.logits, "logits", b.err), b.err);
            require(serial.greedy == pred[i], "wrong greedy ID");
        }
        b.commit(ids, keep, got);
        const auto& serial = ref.at(log.output().size() - 1);
        auto split = std::find_if(serial.state.begin(), serial.state.end(), [&](const Tensor& x) {return x.layer >= p.cut;});
        for (auto it = serial.state.begin(); it != split; ++it) observe(b.head_state, *it);
        check(compare_state({split, serial.state.end()}, got.state, b.err), b.err);
        return log.output().size() < limit && log.output().back() != eos;
    };
    for (auto [t, accepted] : {std::pair{1,1}, {3,1}, {8,6}, {2,2}}) {
        if (!step(t, accepted, false)) break;
    }
    if (decision) barrier(Op::Drain);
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
}  // namespace

void loopback(const SegmentOptions& base, int64_t cut, const History& prompt, int64_t chunk,
              const std::string& hex, uint16_t port, const std::string& scenario) {
    require(scenario.empty() || scenario == "reconnect" || scenario == "limit" || scenario == "eos-first" ||
            scenario == "eos-window" || scenario == "cancel-first" || scenario == "cancel", "unknown recovery scenario");
    Session session{};
    for (size_t i = 0; i < session.size(); ++i) {
        const char* at = hex.data() + i * 2;
        auto parsed = std::from_chars(at, at + 2, session[i], 16);
        if (parsed.ec != std::errc{} || parsed.ptr != at + 2) throw std::invalid_argument("invalid session ID");
    }
    const auto& g = core::kCompiledGeometry;
    const auto n = uint32_t(prompt.size() - 1);
    if (prompt.size() + Plan::width + 1 > (size_t) base.max_context || session == Session{})
        throw std::invalid_argument("invalid context or empty session");
    Plan p{0, uint32_t(cut), uint32_t(base.max_context), uint32_t(chunk), n, uint32_t(g.n_vocab),
           uint32_t(g.hc_dim() * 4), uint32_t(core::Verifier::handoff_floats(g) * 4), !scenario.empty()};
    require(uint64_t(p.chunk) * p.residual <= p.cap, "chunk exceeds frame cap");
    Result rows(port ? n : 0, chunk, g.hc_dim(), true);
    std::vector<Result> ref;
    if (port) ref = serial_reference(base, cut, prompt, chunk, &rows);
    // The listener holds no GPU allocations while the peer computes its reference.
    Channel ch(port, p, session);
    Stage stage;
    stage.scenario = scenario;
    p.model = stage.open(base, cut, !port);
    if (port) coordinator(stage, p, ch, session, prompt, rows, ref);
    else worker(stage, p, ch);
}
}  // namespace strata::program::parity
