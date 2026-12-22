// P2.1 probe. The head handles v1 requests only. The tail runs the serial
// reference before opening the connection, then drives a single sequence.
#include "segment_tcp.hpp"
#include "segment_probe.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/program/segment_window.hpp"

#include <charconv>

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

struct Stage {
    std::string err;
    LayerSegment segment;
    kernels::cpu::ExpertPool pool{4, false};
    SegmentWindow window;
    std::unique_ptr<Prefill> prompt;
    History history;
    core::SessionIdentityBuilder head_state{0};
    unsigned commits = 0, chunks = 0;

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
    void report(const Plan& p, const Channel& ch, unsigned replays, const Tokens& greedy, size_t count) const {
        std::printf("{\"event\":\"loopback\",\"ok\":true,\"role\":\"%s\",\"cut\":%u,\"n\":%u,\"chunk\":%u,\"chunks\":%u,"
                    "\"commits\":%u,\"pos\":%zu,\"replays\":%u,\"bytes_tx\":%llu,\"bytes_rx\":%llu,\"model\":\"%016llx\","
                    "\"head_state\":\"%016llx\",\"prefix\":\"%016llx\"", segment.layer_begin() ? "tail" : "head",
                    p.cut, p.prefill + 1, p.chunk, chunks, commits, history.size(), replays,
                    (unsigned long long) ch.sent, (unsigned long long) ch.received, (unsigned long long) p.model,
                    (unsigned long long) head_state.digest(), (unsigned long long) prefix(history));
        if (!greedy.empty()) {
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
            if (h.op == Op::Drain) {
                auto next = a.history;
                next.insert(next.end(), pending.begin(), pending.begin() + keep);
                require(get<uint64_t>(f.data, 16) == prefix(next), "wrong final prefix");
            }
            Result got(0, 1, 1, false);
            a.commit(pending, keep, got);
            for (const auto& t : got.state) observe(a.head_state, t);
        }
        require(h.pos == a.history.size(), "head position mismatch");
        Bytes out(16);
        if (h.op == Op::Drain) {
            require(get<uint64_t>(f.data, 16) == prefix(a.history), "wrong prefix");
            if (!keep) a.begin_windows();
            put(out, 0, h.pos); put(out, 8, prefix(a.history));
            return out;
        }
        pending.resize(h.rows);
        std::memcpy(pending.data(), f.data.data() + 16, h.rows * 4);
        check(a.window.verify(h.pos, pending, {}, {}, a.err), a.err);
        const auto hand = a.window.output();
        put(out, 0, get<uint64_t>(f.data, 0)); put(out, 8, h.pos);
        out.resize(16 + hand.size_bytes());
        std::memcpy(out.data() + 16, hand.data(), hand.size_bytes());
        return out;
    };
    Frame request;
    while (ch.receive(request, nullptr, progress.finished)) ch.send(cache.handle(std::move(request), execute));
    a.report(p, ch, cache.replays, {}, 0);
}

// Each exchange deliberately loses the first answer at the application
// boundary. The second response must be identical, including the final ACK.
void coordinator(Stage& b, const Plan& p, Channel& ch, Session session, const History& prompt,
                 Result& expected, std::vector<Result>& ref) {
    uint64_t seq = 0, decision = 0;
    uint32_t keep = 0;
    auto call = [&](Op op, uint32_t rows, Bytes data) {
        const Frame request{{session, 1, ++seq, b.history.size(), rows, op}, std::move(data)};
        const auto answer = response(request.label);
        Frame first, retry;
        if (op == Op::Hello) ch.send_hello_twice(request);
        else ch.send(request);
        ch.receive(first, &answer);
        if (op != Op::Hello) ch.send(request);
        ch.receive(retry, &answer);
        require(first == retry, "retry changed response");
        return std::move(retry.data);
    };
    auto drain = [&] {
        Bytes data(24);
        put(data, 0, decision); put(data, 8, keep); put(data, 16, prefix(b.history));
        auto ack = call(Op::Drain, 0, std::move(data));
        require(get<uint64_t>(ack, 0) == b.history.size() && get<uint64_t>(ack, 8) == prefix(b.history), "wrong ACK");
    };
    call(Op::Hello, 0, hello(p));
    if (p.prefill) {
        Result got(p.prefill, p.chunk, p.residual / 4, true);
        b.init_prompt(p, {}, &got);
        for (uint32_t pos = 0; pos < p.prefill; pos += p.chunk) {
            const auto n = std::min(p.chunk, p.prefill - pos);
            Bytes data(n * 4);
            for (uint32_t i = 0; i < n; ++i) put<int32_t>(data, i * 4, int32_t(prompt[pos + i]));
            auto hidden = call(Op::Prefill, n, std::move(data));
            std::vector<float> rows(hidden.size() / sizeof(float));
            std::memcpy(rows.data(), hidden.data(), hidden.size());
            b.chunk(p, {prompt.data() + pos, n}, rows.data());
        }
        const auto width = expected.output.width;
        check(got.complete(b.err) && expected.complete(b.err) &&
              same(expected.boundary.data, got.boundary.data, "boundary", b.err, width) &&
              same(expected.output.data, got.output.data, "output", b.err, width), b.err);
        drain();
    }
    b.begin_windows();
    Tokens greedy;
    const size_t state_count = ref.front().state.size();
    for (auto [t, accepted] : {std::pair{1,1}, {3,1}, {8,6}, {2,2}}) {
        const auto offset = greedy.size();
        Tokens ids(t), pred(t);
        for (int i = 0; i < t; ++i) {
            const size_t index = offset + i;
            ids[i] = int32_t(index ? ref.at(index - 1).greedy : prompt.back());
        }
        if (accepted < t) ids[accepted] = (ids[accepted] + 1) % p.vocab;
        Bytes data(16 + ids.size() * 4);
        put(data, 0, decision); put(data, 8, keep);
        std::memcpy(data.data() + 16, ids.data(), ids.size() * 4);
        auto answer = call(Op::Verify, t, std::move(data));
        require(get<uint64_t>(answer, 0) == decision && get<uint64_t>(answer, 8) == b.history.size(), "wrong decision ACK");
        std::vector<float> hand((answer.size() - 16) / 4);
        std::memcpy(hand.data(), answer.data() + 16, hand.size() * sizeof(float));
        check(b.window.verify(b.history.size(), ids, hand, pred, b.err), b.err);
        require(greedy_keep(ids, pred) == accepted, "wrong acceptance");
        decision = seq;
        keep = accepted;
        Result got(0, 1, 1, false);
        got.logits.resize(p.vocab);
        for (int i = 0; i < accepted; ++i) {
            const auto& serial = ref.at(offset + i);
            require(b.window.copy_logits(i, got.logits), "missing logits");
            check(same(serial.logits, got.logits, "logits", b.err), b.err);
            require(serial.greedy == pred[i], "wrong greedy ID");
            greedy.push_back(pred[i]);
        }
        got.greedy = greedy.back();
        b.commit(ids, keep, got);
        const auto& serial = ref.at(greedy.size() - 1);
        auto split = std::find_if(serial.state.begin(), serial.state.end(), [&](const Tensor& x) {return x.layer >= p.cut;});
        for (auto it = serial.state.begin(); it != split; ++it) observe(b.head_state, *it);
        check(compare_state({split, serial.state.end()}, got.state, b.err), b.err);
    }
    drain();
    b.report(p, ch, (unsigned) seq, greedy, state_count);
}
}  // namespace

void loopback(const SegmentOptions& base, int64_t cut, const History& prompt, int64_t chunk,
              const std::string& hex, uint16_t port) {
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
           uint32_t(g.hc_dim() * 4), uint32_t(core::Verifier::handoff_floats(g) * 4)};
    require(uint64_t(p.chunk) * p.residual <= p.cap, "chunk exceeds frame cap");
    Result rows(port ? n : 0, chunk, g.hc_dim(), true);
    std::vector<Result> ref;
    if (port) ref = serial_reference(base, cut, prompt, chunk, &rows);
    // The listener holds no GPU allocations while the peer computes its reference.
    Channel ch(port, p, session);
    Stage stage;
    p.model = stage.open(base, cut, !port);
    if (port) coordinator(stage, p, ch, session, prompt, rows, ref);
    else worker(stage, p, ch);
}
}  // namespace strata::program::parity
