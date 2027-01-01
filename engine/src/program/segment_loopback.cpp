// The loopback probes and the single-sequence service share one transport and executor.
#include "segment_tcp.hpp"
#include "segment_probe.hpp"
#include "segment_layer_major.hpp"
#include "segment_crc.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/prefill/prefill_diag.hpp"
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
using prefill::PrefillDiag;

uint64_t prefix(std::span<const int64_t> history) {
    return core::session_hash64(history.data(), history.size_bytes(), 0);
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

struct ServiceTiming {
    uint64_t prefill_ns = 0, close_ns = 0, service_ns = 0;
    std::vector<uint64_t> window_ns;

    void report() const {
        std::printf(",\"prefill_ns\":%llu", (unsigned long long) prefill_ns);
        if (window_ns.empty()) return;
        std::printf(",\"service_ns\":%llu,\"close_ns\":%llu,\"window_ns\":[",
                    (unsigned long long) service_ns, (unsigned long long) close_ns);
        for (size_t index = 0; index < window_ns.size(); ++index)
            std::printf("%s%llu", index ? "," : "", (unsigned long long) window_ns[index]);
        std::printf("]");
    }
};

uint64_t route_digest(std::span<const prefill::LmLayer> trace, int64_t begin, int64_t end, int64_t rows);

struct GpuExperts {
    StaticExperts experts;
    CacheStats stats;
    SegmentWindow::DmaStats previous;
    int64_t windows = 0, entries = 0, hits = 0;
    uint64_t before_prompt = 0, before_decode = 0;

    const core::ExpertCache* cache() const { return stats.slots ? &experts.cache : nullptr; }

    void open(Plan& plan, LayerSegment& segment, const Ranking& ranking, std::string& err) {
        plan.expert_pcie = true;
        if (!ranking.empty()) {
            plan.expert_slots = uint32_t(ranking.size() / 2);
            core::SessionIdentityBuilder placement(0);
            for (const auto& [layer, expert] : ranking) {
                placement.i64("layer", layer);
                placement.i64("expert", expert);
            }
            plan.placement = placement.digest();
            check(experts.fill(segment, ranking, plan.expert_slots, stats, err), err);
        }
        before_prompt = segment.expert_storage().file_bytes;
        previous.uploads.resize(segment.layer_end() - segment.layer_begin());
    }

    void report(const Plan& plan, LayerSegment& segment, const SegmentWindow& window, unsigned executed,
                bool first, std::string& err) {
        windows += executed;
        check(window.check_dispatch(windows, err), err);
        const auto& dispatch = window.dispatch();
        const auto& current = *window.expert_dma();
        const auto after = segment.expert_storage();
        require(!after.resident_bytes && !after.ram_reads && before_prompt <= before_decode &&
                after.file_bytes >= before_decode && after.file_bytes - before_decode == current.bytes - previous.bytes &&
                (!cache() || cache()->fills() == stats.fills), "unexpected GPU expert traffic");
        std::printf(",\"experts\":{\"placement\":\"%016llx\",\"slots\":%lld,\"fills\":%lld,\"fill_bytes\":%llu,\"fill_ns\":%llu,"
                    "\"streamed\":%lld,\"resident\":%lld,\"prompt_file_bytes\":%llu,\"pcie_num\":%d,\"gpu\":%lld,\"cpu\":%lld,"
                    "\"cache_hits\":%lld,\"bounce_bytes\":%llu,\"gather_ns\":%llu,\"decode_dma_bytes\":%llu,\"decode_file_bytes\":%llu",
                    (unsigned long long) plan.placement, (long long) stats.slots, (long long) stats.fills,
                    (unsigned long long) stats.fill_bytes, (unsigned long long) stats.fill_ns,
                    (long long) stats.misses, (long long) stats.hits, (unsigned long long) (before_decode - before_prompt),
                    dispatch.pcie_num, (long long) (dispatch.experts - entries),
                    (long long) dispatch.multi_entries, (long long) (dispatch.cache_hits - hits),
                    (unsigned long long) current.pinned, (unsigned long long) (current.gather_ns - previous.gather_ns),
                    (unsigned long long) (current.bytes - previous.bytes), (unsigned long long) (after.file_bytes - before_decode));
        if (first) {
            std::printf(",\"initial_experts\":[");
            for (size_t slot = 0; slot < experts.selected.size(); ++slot) {
                const auto [layer, expert] = experts.selected[slot];
                std::printf("%s[%d,%d]", slot ? "," : "", layer, expert);
            }
            std::printf("]");
        }
        std::printf(",\"decode_uploads\":[");
        for (size_t index = 0; index < current.uploads.size(); ++index)
            std::printf("%s%lld", index ? "," : "", (long long) (current.uploads[index] - previous.uploads[index]));
        std::printf("]}");
        previous = current;
        entries = dispatch.experts;
        hits = dispatch.cache_hits;
        before_prompt = after.file_bytes;
    }
};

struct Stage {
    std::string err;
    LayerSegment segment;
    kernels::cpu::ExpertPool pool{4, false};
    std::optional<GpuExperts> gpu;
    SegmentWindow window;
    PrefillDiag diag;
    std::unique_ptr<Prefill> prompt;
    History history;
    LayerCheck* layer = nullptr;
    LayerCheck::Trace trace;
    bool measure_prefill = false;
    uint64_t prefill_bytes = 0;
    std::vector<std::pair<size_t, uint64_t>> layer_flow;
    int64_t fit = 0, uploads = 0;
    uint64_t head_routes = 0, tail_routes = 0, hlen = 0;
    uint64_t boundary = 0;
    uint64_t interrupted_pos = 0, interrupted_rows = 0;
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
        if (layer) {
            layer->size = fit = uploads = 0;
            prefill_bytes = 0;
            layer_flow.clear();
            boundary = hlen = 0;
            head_routes = tail_routes = interrupted_pos = interrupted_rows = 0;
            trace.clear();
        }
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
    void observe_rows(const Plan& plan, Result& rows, int64_t base = 0) {
        diag.observe_before_layer = plan.cut;
        diag.on_layer_rows = record(rows.boundary, base);
        prompt->on_chunk = record(rows.output, base);
    }
    void init_prompt(const Plan& p, Prefill::ExternalHandoff handoff, Result* rows = nullptr) {
        if (!p.prefill) return;
        prompt = std::make_unique<Prefill>();
        diag = PrefillDiag{};
        prompt->set_diag(&diag);
        prompt->set_stage(segment.layer_begin(), segment.layer_end(), nullptr);
        if (handoff) prompt->set_external_handoff(std::move(handoff));
        if (rows) observe_rows(p, *rows);
        auto collect = [this](prefill::LmLayer&& record) { trace.push_back(std::move(record)); };
        if (p.super) {
            diag.on_layer = collect;
            diag.observe |= PrefillDiag::ObserveLayerMajor;
        } else if (measure_prefill) {
            diag.on_layer = collect;
            diag.observe |= PrefillDiag::ObserveStaged;
        }
        const auto* cache = gpu ? gpu->cache() : nullptr;
        check(prompt->init(segment.weights(), segment.geometry(), segment.session(), segment.experts(), cache,
                           cache ? gpu->experts.residency.data() : nullptr, p.chunk, segment.stream(), err), err);
        if (p.super) {
            require(layer && (p.service || layer->size == p.super), "missing layer plan");
            layer->size = p.super;
            fit = prompt->prepare_external_lm(p.prefill, segment.layer_begin() ? layer->tail_cap : layer->head_cap, err);
            check(fit >= p.super && prompt->agree_external_lm(p.prefill, p.cut, p.chunk, p.super, err), err);
        } else if (measure_prefill) {
            layer->size = p.chunk;
        }
    }
    void observe_boundary(std::span<const float> rows) {
        boundary = history.empty() ? residual_checksum(rows) : residual_checksum(rows, boundary);
    }
    std::span<const float> chunk(const Plan& p, std::span<const int64_t> ids, std::span<const float> input = {}) {
        if (p.super) {
            std::span<const float> output;
            check(prompt->run_external_lm(ids, history.size(), input, output, err), err);
            if (p.service) observe_boundary(input.empty() ? output : input);
            history.insert(history.end(), ids.begin(), ids.end());
            const auto& stats = prompt->stats();
            require(!prompt->layer_major_mid() && stats.tokens == int64_t(history.size()) &&
                    stats.chunks == (stats.tokens + p.chunk - 1) / p.chunk && !stats.chunk_major_rows &&
                    !stats.experts_cpu && !stats.experts_resident && !stats.experts_dma &&
                    output.size_bytes() == (input.empty() ? ids.size() * p.residual : 0), "invalid layer-major execution");
            ++chunks;
            return output;
        }
        const bool single = p.prefill <= p.chunk;
        if (!input.empty()) prompt->set_external_rows(input.data(), single);
        else prompt->force_chunk(p.chunk, single, false);
        check(prompt->run(ids.data(), ids.size(), history.size(), err), err);
        if (measure_prefill && !input.empty()) observe_boundary(input);
        history.insert(history.end(), ids.begin(), ids.end());
        const auto& stats = prompt->stats();
        ++chunks;
        require(stats.chunk_major_rows == (int64_t) history.size() && stats.chunks == chunks &&
                !stats.experts_cpu && (p.expert_slots || !stats.experts_resident) &&
                (!gpu || !stats.experts_dma), "unexpected prefill path");
        return {};
    }
    Bytes head_block(const Plan& plan, const Frame& request, Bytes& hidden) {
        require(request.label.pos == history.size(), "head block position mismatch");
        History ids(request.label.rows);
        for (size_t row = 0; row < ids.size(); ++row) ids[row] = get<int32_t>(request.data, row * 4);
        const auto output = chunk(plan, ids);
        if (plan.super) {
            hidden.resize(output.size_bytes());
            std::memcpy(hidden.data(), output.data(), hidden.size());
        }
        return std::exchange(hidden, {});
    }
    void finish_layer(const Plan& plan, Result* reference = nullptr) {
        const auto executed = int64_t(history.size());
        const auto begin = segment.layer_begin(), end = segment.layer_end();
        uploads = prompt->stats().experts_streamed;
        const std::span<const int32_t> residency = gpu ? std::span(gpu->experts.residency) : std::span<const int32_t>{};
        check(layer->check(trace, begin && !plan.service, executed, uploads, err, begin, end,
                           residency, prompt->stats().experts_resident), err);
        if (plan.super) prompt->release_external_lm();
        if (!plan.recovery) return;
        require(executed == plan.prefill && bool(reference) == (begin && !plan.service), "incomplete prompt");
        (begin ? tail_routes : head_routes) = route_digest(trace, begin, end, executed);
        if (measure_prefill) {
            for (const auto& record : trace) {
                for (const auto& upload : record.uploads) prefill_bytes += upload.second;
                layer_flow.emplace_back(record.uploads.size(), route_digest({&record, 1}, begin, end, executed));
            }
        }
        trace.clear();
        if (plan.service) return;
        Result local(0, 1, 1, false);
        check(capture(segment, history, local, err), err);
        if (reference) {
            const auto split = std::find_if(reference->state.begin(), reference->state.end(),
                                            [&](const Tensor& tensor) { return tensor.layer >= begin; });
            for (auto it = reference->state.begin(); it != split; ++it) observe(head_state, *it);
            check(compare_state({split, reference->state.end()}, local.state, err), err);
            head_routes = route_digest(layer->reference, 0, begin, executed);
        } else {
            for (const auto& tensor : local.state) observe(head_state, tensor);
        }
        head_state.u64("prompt-routes", head_routes);
    }
    void begin_windows() {
        if (gpu) {
            gpu->stats.misses = prompt ? prompt->stats().experts_streamed : 0;
            gpu->stats.hits = prompt ? prompt->stats().experts_resident : 0;
            gpu->before_decode = segment.expert_storage().file_bytes;
        }
        prompt.reset();
        if (initialized) check(window.resume(history.size(), err), err);
        else {
            check(window.init(segment, pool, history.size(), err, nullptr, gpu ? gpu->cache() : nullptr), err);
            if (gpu) check(window.enable_expert_dma(err), err);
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
    void layer_report(const Plan& plan, const Channel& channel) const {
        std::printf(",\"super\":%u,\"frame\":%u,\"fit\":%lld,\"uploads\":%lld,\"fragments\":%u,\"payload\":%llu,"
                    "\"interrupted_pos\":%llu,\"interrupted_rows\":%llu",
                    plan.super, plan.frame, (long long) fit, (long long) uploads, channel.fragments,
                    (unsigned long long) channel.payload, (unsigned long long) interrupted_pos,
                    (unsigned long long) interrupted_rows);
        if (measure_prefill) {
            std::printf(",\"prefill_bytes\":%llu,\"layer_flow\":[", (unsigned long long) prefill_bytes);
            for (size_t index = 0; index < layer_flow.size(); ++index) {
                const auto [count, digest] = layer_flow[index];
                std::printf("%s[%zu,\"%016llx\"]", index ? "," : "", count, (unsigned long long) digest);
            }
            std::printf("]");
        }
        if (!plan.super && !(measure_prefill && plan.prefill)) return;
        if (plan.service) {
            std::printf(",\"boundary\":%llu", (unsigned long long) boundary);
            if (segment.layer_begin()) std::printf(",\"hlen\":%llu", (unsigned long long) hlen);
        }
        if (!plan.service || !segment.layer_begin())
            std::printf(",\"head_routes\":\"%016llx\"", (unsigned long long) head_routes);
        if (segment.layer_begin()) std::printf(",\"tail_routes\":\"%016llx\"", (unsigned long long) tail_routes);
    }
    void done(const Plan& plan, const Channel& channel, unsigned replays, const char* finish = nullptr,
              size_t cursor = 0, const ServiceTiming* timing = nullptr) {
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
        if (plan.service_cap || measure_prefill) layer_report(plan, channel);
        if (gpu) gpu->report(plan, segment, window, commits + cancels, channel.epoch == 1, err);
        if (timing) timing->report();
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
        if (p.super) {
            layer_report(p, ch);
            if (log) std::printf(",\"hlen\":%llu", (unsigned long long) hlen);
        }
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
                if (a.measure_prefill) a.observe_boundary({r, hidden.size() / sizeof(float)});
                std::memcpy(hidden.data(), r, hidden.size());
                return true;
            });
            if (!p.prefill) a.begin_windows();
            return f.data;
        }
        if (h.op == Op::Prefill) {
            return a.head_block(p, f, hidden);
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
        if ((p.super || a.measure_prefill) && h.op == Op::Drain && !keep) a.finish_layer(p);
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
            bool drop = false, interrupt_block = false;
            const auto& reply = cache.handle(std::move(request), [&](const Frame& frame) {
                auto out = execute(frame);
                if (p.recovery) {
                    require(progress.executed() == a.history.size(), "wrong executed position");
                    status = progress.status(p, frame, prefix(std::span(a.history).first(progress.pos)));
                    if (p.defer_checks) state.reset();
                    else state = a.digest();
                    if (progress.finished && !a.stop_pos) a.stop_pos = progress.pos;
                    const bool retry = fault == service::Fault::Retry;
                    if (a.scenario == "reconnect" || retry) {
                        interrupt_block = p.fragmented() && h.op == Op::Prefill && h.pos == p.split_position();
                    }
                    if (a.scenario == "reconnect") {
                        drop = (!p.super && h.op == Op::Prefill && !h.pos) || (h.op == Op::Verify && h.rows == 8) ||
                               (p.super && ((h.op == Op::Drain && !progress.finished) || (h.op == Op::Verify && h.rows == 1))) ||
                               progress.finished;
                    } else drop = !p.service && h.op == Op::Cancel;
                    if (retry)
                        drop = (h.op == Op::Prefill && !h.pos && !p.fragmented()) || (p.super && h.op == Op::Drain) ||
                               (h.op == Op::Verify && !a.commits) || progress.finished;
                }
                return out;
            });
            if (drop) throw Disconnect("injected response loss");
            if (p.super && h.op == Op::Prefill) {
                ch.send_block(reply, interrupt_block ? "retry" : "");
                if (interrupt_block) {
                    a.interrupted_pos = progress.pos;
                    a.interrupted_rows = p.frame / p.residual;
                    throw Disconnect("injected partial HIDDEN loss");
                }
            } else ch.send(reply);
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

    Bytes call(Op op, uint32_t rows, Bytes data, std::span<float> block = {}) {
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
        require(progress.executed() == next.size(), "coordinator history disagrees with decision");
        auto after = progress.status(plan, request, prefix(std::span(next).first(progress.pos)));
        bool reconnect = false;
        for (;;) {
            Fragments parts{answer};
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
                if (plan.super && op == Op::Prefill) {
                    require(!block.empty(), "missing layer-major receive buffer");
                    while (!parts.complete()) channel.receive_part(parts, reply, block);
                    status = std::move(after);
                    return {};
                }
                channel.receive(reply, &answer);
                if (answer.op == Op::Ack || answer.op == Op::Result) {
                    const auto expected = plan.service ? prefix(tail.history) : tail.head_state.digest();
                    require(get<uint64_t>(reply.data, 16) == expected, "head commit state mismatch");
                }
                status = std::move(after);
                return std::move(reply.data);
            } catch (const Disconnect& failure) {
                if (parts.received) {
                    require(!parts.complete() && tail.history.size() == progress.pos && tail.prompt &&
                            tail.prompt->stats().tokens == int64_t(progress.pos), "tail consumed a partial block");
                    tail.interrupted_pos = progress.pos;
                    tail.interrupted_rows = parts.received;
                    std::fill(block.begin(), block.end(), std::numeric_limits<float>::quiet_NaN());
                }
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
            const bool observe = plan.service && (plan.super || tail.measure_prefill);
            for (uint32_t pos = 0; pos < plan.prefill; pos += plan.block()) {
                const auto count = std::min(plan.block(), plan.prefill - pos);
                Bytes data(count * 4);
                for (uint32_t row = 0; row < count; ++row) put<int32_t>(data, row * 4, int32_t(prompt[pos + row]));
                std::vector<float> rows(size_t(count) * plan.residual / sizeof(float));
                auto hidden = call(Op::Prefill, count, std::move(data), rows);
                if (!plan.super) std::memcpy(rows.data(), hidden.data(), hidden.size());
                if (observe) {
                    got = Result(count, plan.chunk, plan.residual / 4, true);
                    tail.observe_rows(plan, got, pos);
                }
                tail.chunk(plan, {prompt.data() + pos, count}, rows);
                if (observe) {
                    check(got.complete(tail.err) && same(rows, got.boundary.data, "boundary at " + std::to_string(pos),
                                                         tail.err, got.boundary.width), tail.err);
                    tail.hlen = pos ? residual_checksum(got.output.data, tail.hlen) : residual_checksum(got.output.data);
                }
            }
            if (expected) {
                const auto width = expected->output.width;
                check(got.complete(tail.err) && expected->complete(tail.err) &&
                      same(expected->boundary.data, got.boundary.data, "boundary", tail.err, width) &&
                      same(expected->output.data, got.output.data, "output", tail.err, width), tail.err);
            }
            if (plan.super || tail.measure_prefill) {
                tail.finish_layer(plan, expected);
                if (expected) tail.hlen = residual_checksum(got.output.data);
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

struct LayerTransfer {
    Stage& stage;
    const Plan& plan;
    Channel& channel;
    const std::string& fault;
    unsigned replays = 0;
    uint64_t confirmed = 0;

    void head() {
        Progress progress;
        Exchange cache;
        Frame request;
        while (channel.receive(request, nullptr, progress.finished)) {
            bool inject = false;
            const auto& reply = cache.handle(std::move(request), [&](const Frame& frame) -> Bytes {
                const auto& label = frame.label;
                progress.advance(plan, frame);
                if (label.op == Op::Hello) return frame.data;
                if (label.op == Op::Prefill) {
                    Bytes data;
                    inject = !fault.empty() && fault != "cancel" && label.pos == plan.super;
                    return stage.head_block(plan, frame, data);
                }
                confirmed = progress.pos;
                require(progress.finished && confirmed <= stage.history.size(), "unfinished block exchange");
                const auto hash = prefix(std::span(stage.history).first(confirmed));
                require(hash == get<uint64_t>(frame.data, 16), "wrong layer-major prefix");
                Bytes ack(plan.decision_bytes());
                put(ack, 0, confirmed); put(ack, 8, hash);
                return ack;
            });
            if (reply.label.op == Op::Hidden) channel.send_block(reply, inject ? fault.c_str() : "");
            else channel.send(reply);
        }
        replays = cache.replays;
    }

    void cancel(Fragments& parts, bool drain) {
        auto label = parts.block;
        label.op = Op::Cancel;
        label.rows = 0;
        ++label.seq;
        const auto hash = prefix(stage.history);
        Frame request{label, Bytes(24)};
        put(request.data, 0, parts.block.seq);
        put(request.data, 16, hash);
        const auto expected = response(label);
        channel.send(request);
        Frame reply;
        if (drain) while (!parts.complete()) channel.receive_part(parts, reply);
        channel.receive(reply, &expected);
        require(get<uint64_t>(reply.data, 0) == confirmed && get<uint64_t>(reply.data, 8) == hash,
                "unconfirmed layer cancellation");
    }

    bool receive_block(const Frame& request, std::vector<float>& rows, bool repeat, bool inject) {
        Fragments parts{response(request.label)};
        Frame part;
        channel.send(request);
        while (!parts.complete()) {
            try {
                channel.receive_part(parts, part, rows, repeat);
            } catch (const FragmentGap&) {
                if (!inject || (fault != "duplicate" && fault != "missing")) throw;
                cancel(parts, false);
                return false;
            }
            if (inject && (fault == "retry" || fault == "cancel")) {
                require(!parts.complete(), "fault needs a partial block");
                if (fault == "cancel") cancel(parts, true);
                return false;
            }
        }
        return true;
    }

    void tail(Session session, std::span<const int64_t> prompt, Result& got) {
        Peer peer{stage, plan, channel, session};
        peer.call(Op::Hello, 0, hello(plan));
        while (confirmed < prompt.size()) {
            const auto tokens = prompt.subspan(confirmed, std::min<size_t>(plan.super, prompt.size() - confirmed));
            Frame request{{session, channel.epoch, ++peer.seq, confirmed, uint32_t(tokens.size()), Op::Prefill},
                          Bytes(tokens.size() * 4)};
            for (size_t row = 0; row < tokens.size(); ++row) put<int32_t>(request.data, row * 4, int32_t(tokens[row]));
            const bool inject = !fault.empty() && confirmed == plan.super;
            std::vector<float> rows(tokens.size() * plan.residual / sizeof(float));
            const bool complete = receive_block(request, rows, false, inject);
            require(complete != inject, "unexpected fragment completion");
            if (!complete) {
                require(stage.history.size() == confirmed && stage.prompt->stats().tokens == int64_t(confirmed) &&
                        got.boundary.next == int64_t(confirmed) && got.output.next == int64_t(confirmed),
                        "tail advanced before reassembly");
                if (fault != "retry") {
                    replays = peer.replays;
                    return;
                }
                std::fill(rows.begin(), rows.end(), std::numeric_limits<float>::quiet_NaN());
                require(receive_block(request, rows, false, false), "incomplete restarted response");
                ++peer.replays;
            }
            require(receive_block(request, rows, true, false), "incomplete cached response");
            ++peer.replays;
            stage.chunk(plan, tokens, rows);
            confirmed += tokens.size();
            require(got.boundary.next == int64_t(confirmed) && got.output.next == int64_t(confirmed), "missing tail rows");
        }
        peer.barrier(Op::Drain);
        replays = peer.replays;
    }
};

uint64_t route_digest(std::span<const prefill::LmLayer> trace, int64_t begin, int64_t end, int64_t rows) {
    core::SessionIdentityBuilder digest(0);
    for (const auto& layer : trace) {
        if (layer.layer < begin || layer.layer >= end || layer.pos >= rows) continue;
        digest.i64("pos", layer.pos);
        digest.i64("layer", layer.layer);
        digest.bytes("ids", layer.ids.data(), layer.ids.size() * sizeof(int32_t));
        digest.bytes("weights", layer.weights.data(), layer.weights.size() * sizeof(float));
    }
    return digest.digest();
}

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

void generate(Peer& peer, const service::Request& request, const service::Options& options) {
    auto& tail = peer.tail;
    auto& channel = peer.channel;
    const auto& eos = options.eos;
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
    ServiceTiming timing;
    if (options.time_service) timing.window_ns.reserve(request.limit);
    const bool timed = options.time_service || tail.measure_prefill;
    const auto started = Clock::now();
    peer.start(request.prompt);
    auto previous = timed ? Clock::now() : started;
    if (timed) timing.prefill_ns = elapsed_ns(started, previous);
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
        if (options.time_service) {
            const auto committed = Clock::now();
            timing.window_ns.push_back(elapsed_ns(previous, committed));
            previous = committed;
        }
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
    if (options.time_service) {
        const auto closed = Clock::now();
        timing.close_ns = elapsed_ns(previous, closed);
        timing.service_ns = elapsed_ns(started, closed);
        require(timing.window_ns.size() == log.cursor(), "incomplete window timing");
    }
    tail.done(peer.plan, channel, peer.replays, finish, log.cursor(), timed ? &timing : nullptr);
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
            plan.service_prompt(uint32_t(request.prompt.size() - 1));
            Peer peer{stage, plan, channel, session};
            generate(peer, request, options);
        }
        stage.reset();
        channel.next_epoch();
    }
}
}  // namespace

Session session_id(const std::string& hex) {
    Session session{};
    if (hex.size() != session.size() * 2) throw std::invalid_argument("invalid session length");
    for (size_t i = 0; i < session.size(); ++i) {
        const char* at = hex.data() + i * 2;
        auto parsed = std::from_chars(at, at + 2, session[i], 16);
        if (parsed.ec != std::errc{} || parsed.ptr != at + 2) throw std::invalid_argument("invalid session ID");
    }
    if (session == Session{}) throw std::invalid_argument("empty session");
    return session;
}

void layer_loopback(const SegmentOptions& base, int64_t cut, const History& prompt, int64_t chunk,
                    Session session, uint16_t port, const FragmentOptions& options, LayerCheck& layer,
                    const Result* reference) {
    const auto& geometry = core::kCompiledGeometry;
    Plan plan{0, uint32_t(cut), uint32_t(base.max_context), uint32_t(chunk), uint32_t(prompt.size()),
              uint32_t(geometry.n_vocab), uint32_t(geometry.hc_dim() * 4), 0};
    plan.super = uint32_t(layer.size);
    plan.frame = options.frame;
    Channel channel(port, plan, session);
    Result got(port ? plan.prefill : 0, chunk, geometry.hc_dim(), true);
    Stage stage;
    stage.layer = &layer;
    plan.model = stage.open(base, cut, !port);
    if (port) stage.init_prompt(plan, {}, &got);
    else stage.init_prompt(plan, [](const float*, int64_t, int64_t, std::string& err) {
        return fail(err, "unexpected ordinary handoff");
    });
    LayerTransfer transfer{stage, plan, channel, options.fault};
    if (port) transfer.tail(session, prompt, got);
    else transfer.head();
    const auto executed = int64_t(stage.history.size());
    const auto begin = stage.segment.layer_begin(), end = stage.segment.layer_end();
    stage.finish_layer(plan);
    const auto& trace = stage.trace;
    const auto confirmed = transfer.confirmed;
    const bool complete = confirmed == prompt.size();
    const auto head_rows = complete ? plan.prefill : std::min(plan.prefill, 2 * plan.super);
    require(executed == int64_t(port ? confirmed : head_rows) && complete == (options.fault.empty() || options.fault == "retry"),
            "wrong terminal block position");
    if (port && !complete) {
        const auto bytes = confirmed * plan.residual;
        require(!std::memcmp(reference->boundary.data.data(), got.boundary.data.data(), bytes) &&
                !std::memcmp(reference->output.data.data(), got.output.data.data(), bytes), "cancelled prefix mismatch");
    }
    if (complete) {
        check(capture(stage.segment, stage.history, got, stage.err), stage.err);
        if (port) {
            const auto split = std::find_if(reference->state.begin(), reference->state.end(),
                                            [&](const Tensor& tensor) { return tensor.layer >= cut; });
            for (auto it = reference->state.begin(); it != split; ++it) observe(stage.head_state, *it);
            check(got.complete(stage.err) && same(reference->boundary.data, got.boundary.data, "boundary", stage.err, got.boundary.width) &&
                  same(reference->output.data, got.output.data, "output", stage.err, got.output.width) &&
                  compare_state({split, reference->state.end()}, got.state, stage.err) && project(stage.segment, got, stage.err) &&
                  same(reference->logits, got.logits, "logits", stage.err), stage.err);
            require(got.greedy == reference->greedy, "wrong layer-major prediction");
        } else for (const auto& tensor : got.state) observe(stage.head_state, tensor);
    }
    const auto head_routes = port ? route_digest(layer.reference, 0, cut, head_rows) : route_digest(trace, begin, end, executed);
    std::printf("{\"event\":\"fragments\",\"ok\":true,\"role\":\"%s\",\"cut\":%u,\"n\":%u,\"chunk\":%u,\"super\":%u,\"frame\":%u,"
                "\"fault\":\"%s\",\"fit\":%lld,\"executed\":%lld,\"confirmed\":%llu,\"blocks\":%u,\"uploads\":%lld,\"replays\":%u,"
                "\"fragments\":%u,\"payload\":%llu,\"bytes_tx\":%llu,\"bytes_rx\":%llu,\"model\":\"%016llx\",\"prefix\":\"%016llx\","
                "\"head_routes\":\"%016llx\"", port ? "tail" : "head", plan.cut, plan.prefill, plan.chunk, plan.super, plan.frame,
                options.fault.c_str(), (long long) stage.fit, (long long) executed, (unsigned long long) confirmed, stage.chunks,
                (long long) stage.uploads, transfer.replays, channel.fragments, (unsigned long long) channel.payload,
                (unsigned long long) channel.sent, (unsigned long long) channel.received, (unsigned long long) plan.model,
                (unsigned long long) prefix(std::span(stage.history).first(confirmed)), (unsigned long long) head_routes);
    if (port) std::printf(",\"tail_routes\":\"%016llx\"", (unsigned long long) route_digest(trace, begin, end, executed));
    if (complete) {
        std::printf(",\"head_state\":\"%016llx\"", (unsigned long long) stage.head_state.digest());
        if (port) std::printf(",\"hlen\":%llu,\"greedy\":%lld,\"state_tensors\":%zu,\"vocab\":%zu",
                              (unsigned long long) residual_checksum(got.output.data), (long long) got.greedy,
                              reference->state.size(), got.logits.size());
    }
    std::puts("}");
}

void loopback(const SegmentOptions& base, int64_t cut, const History& prompt, int64_t chunk,
              const std::string& hex, uint16_t port, const std::string& scenario, const service::Options& options,
              LayerCheck* layer, uint32_t frame, const Ranking* gpu_experts) {
    require(scenario.empty() || (layer && scenario == "clean") || scenario == "bad-checkpoint" ||
            scenario == "reconnect" || scenario == "limit" ||
            scenario == "eos-first" || scenario == "eos-window" || scenario == "cancel-first" || scenario == "cancel",
            "unknown recovery scenario");
    const auto session = session_id(hex);
    const auto& g = core::kCompiledGeometry;
    const bool serving = !options.eos.empty();
    const auto n = serving ? 0u : uint32_t(prompt.size() - 1);
    if (!serving && prompt.size() + Plan::width + 1 > (size_t) base.max_context)
        throw std::invalid_argument("invalid context");
    Plan p{0, uint32_t(cut), uint32_t(base.max_context), uint32_t(chunk), n, uint32_t(g.n_vocab),
           uint32_t(g.hc_dim() * 4), uint32_t(core::Verifier::handoff_floats(g) * 4), serving || !scenario.empty(),
           serving, options.defer_checks};
    if (layer) {
        if (serving) p.service_cap = uint32_t(std::min(layer->head_cap, layer->tail_cap));
        else p.super = uint32_t(layer->size);
        p.frame = frame;
        (void) hello(p);
    } else require(uint64_t(p.chunk) * p.residual <= p.cap, "chunk exceeds frame cap");
    Result rows(port ? n : 0, chunk, g.hc_dim(), true);
    std::vector<Result> ref;
    if (port && !serving) ref = serial_reference(base, cut, prompt, chunk, &rows, layer);
    // The listener holds no GPU allocations while the peer computes its reference.
    Channel ch(port, p, session);
    LayerCheck ordinary;
    Stage stage;
    stage.measure_prefill = options.measure_prefill;
    stage.layer = !layer && options.measure_prefill ? &ordinary : layer;
    stage.scenario = scenario;
    stage.serving = serving;
    if (!port) {
        stage.snapshot_crc = service::snapshot_crc(options.fast_snapshot_crc);
        stage.reuse_checkpoint = options.reuse_checkpoint;
        stage.snapshot_views = options.snapshot_views;
    }
    p.model = stage.open(base, cut, !port);
    if (gpu_experts) stage.gpu.emplace().open(p, stage.segment, *gpu_experts, stage.err);
    if (serving) serve(stage, p, ch, session, options, !port);
    else if (port) coordinator(stage, p, ch, session, prompt, rows, ref);
    else worker(stage, p, ch);
    if (stage.measure_prefill && stage.gpu && stage.gpu->cache() && stage.initialized) {
        auto& experts = stage.gpu->experts;
        check(stage.window.check_residency(experts.residency, stage.err) && experts.verify(stage.segment, stage.err), stage.err);
    }
}
}  // namespace strata::program::parity
