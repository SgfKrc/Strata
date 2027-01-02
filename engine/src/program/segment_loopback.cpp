// Probe-side loopback cases, fault injection, recovery scenarios and JSON formatting.
// The fault-free service state machine and window execution live in segment_service_exec.
#include "segment_service_exec.hpp"
#include "segment_layer_major.hpp"
#include "segment_tcp.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/program/segment_window.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>

namespace strata::program::parity {
namespace {
using namespace wire;

uint64_t route_digest(std::span<const prefill::LmLayer> trace, int64_t begin, int64_t end, int64_t rows);

void print_timing(const ServiceTiming& timing, bool measure_first_token) {
    std::printf(",\"prefill_ns\":%llu", (unsigned long long) timing.prefill_ns);
    if (!timing.window_ns.empty()) {
        std::printf(",\"service_ns\":%llu,\"close_ns\":%llu,\"window_ns\":[",
                    (unsigned long long) timing.service_ns, (unsigned long long) timing.close_ns);
        for (size_t index = 0; index < timing.window_ns.size(); ++index)
            std::printf("%s%llu", index ? "," : "", (unsigned long long) timing.window_ns[index]);
        std::printf("]");
    }
    if (measure_first_token)
        std::printf(",\"first_prefill_hello_ns\":%llu,\"first_prefill_head_ns\":%llu,"
                    "\"first_prefill_drain_ns\":%llu,\"first_token_ns\":%llu",
                    (unsigned long long) timing.first_prefill_hello_ns,
                    (unsigned long long) timing.first_prefill_head_ns,
                    (unsigned long long) timing.first_prefill_drain_ns,
                    (unsigned long long) timing.first_token_ns);
}

void print_snapshot_read(const SnapshotReadStats& stats) {
    std::printf(",\"snapshot_prep_ns\":%llu,\"snapshot_save_ns\":%llu,\"snapshot_join_ns\":%llu,"
                "\"snapshot_validate_ns\":%llu,\"snapshot_kv_save_ns\":%llu,\"snapshot_live_kv_ns\":%llu,"
                "\"snapshot_pooled_ns\":%llu,\"snapshot_checkpoint_bytes\":%llu,\"snapshot_kv_read_bytes\":%llu,"
                "\"snapshot_kv_live_bytes\":%llu,\"snapshot_pooled_bytes\":%llu",
                (unsigned long long) stats.prep_ns, (unsigned long long) stats.save_ns,
                (unsigned long long) stats.join_ns, (unsigned long long) stats.validate_ns,
                (unsigned long long) stats.kv_save_ns, (unsigned long long) stats.live_kv_ns,
                (unsigned long long) stats.pooled_ns, (unsigned long long) stats.checkpoint_bytes,
                (unsigned long long) stats.kv_read_bytes, (unsigned long long) stats.kv_live_bytes,
                (unsigned long long) stats.pooled_bytes);
}

void print_layer_report(const Stage& stage, const Plan& plan, const Channel& channel) {
    std::printf(",\"super\":%u,\"frame\":%u,\"fit\":%lld,\"uploads\":%lld,\"fragments\":%u,\"payload\":%llu,"
                "\"interrupted_pos\":%llu,\"interrupted_rows\":%llu",
                plan.super, plan.frame, (long long) stage.fit, (long long) stage.uploads, channel.fragments,
                (unsigned long long) channel.payload, (unsigned long long) stage.interrupted_pos,
                (unsigned long long) stage.interrupted_rows);
    if (stage.measure_prefill) {
        std::printf(",\"prefill_bytes\":%llu,\"layer_flow\":[", (unsigned long long) stage.prefill_bytes);
        for (size_t index = 0; index < stage.layer_flow.size(); ++index) {
            const auto [count, digest] = stage.layer_flow[index];
            std::printf("%s[%zu,\"%016llx\"]", index ? "," : "", count, (unsigned long long) digest);
        }
        std::printf("]");
    }
    if (!plan.super && !(stage.measure_prefill && plan.prefill)) return;
    if (plan.service) {
        std::printf(",\"boundary\":%llu", (unsigned long long) stage.boundary);
        if (stage.segment.layer_begin()) std::printf(",\"hlen\":%llu", (unsigned long long) stage.hlen);
    }
    if (!plan.service || !stage.segment.layer_begin())
        std::printf(",\"head_routes\":\"%016llx\"", (unsigned long long) stage.head_routes);
    if (stage.segment.layer_begin())
        std::printf(",\"tail_routes\":\"%016llx\"", (unsigned long long) stage.tail_routes);
}

void print_done(const Stage& stage, const Plan& plan, const Channel& channel, unsigned replays,
                const char* finish = nullptr, size_t cursor = 0, const ServiceTiming* timing = nullptr) {
    if (finish) std::printf("DONE ");
    std::printf("{\"event\":\"service\",\"role\":\"%s\",\"epoch\":%llu,\"cut\":%u,\"n\":%u,\"chunk\":%u,"
                "\"chunks\":%u,\"commits\":%u,\"pos\":%zu,\"replays\":%u,\"reconnects\":%u,\"bytes_tx\":%llu,"
                "\"bytes_rx\":%llu,\"model\":\"%016llx\",\"prefix\":\"%016llx\","
                "\"state_checks\":%llu,\"state_check_ns\":%llu",
                finish ? "tail" : "head", (unsigned long long) channel.epoch, plan.cut, plan.prefill + 1,
                plan.chunk, stage.chunks, stage.commits, stage.history.size(), replays, channel.reconnects,
                (unsigned long long) channel.sent, (unsigned long long) channel.received,
                (unsigned long long) plan.model, (unsigned long long) prefix(stage.history),
                (unsigned long long) stage.state_checks, (unsigned long long) stage.state_check_ns);
    if (plan.service_cap || stage.measure_prefill) print_layer_report(stage, plan, channel);
    if (stage.gpu) stage.gpu->report(plan, stage.segment, channel.epoch == 1);
    if (stage.time_service) {
        std::printf(",\"verify_ns\":%llu,\"commit_ns\":%llu,\"layer_wait_ns\":%llu,\"layer_host_ns\":%llu",
                    (unsigned long long) stage.verify_ns, (unsigned long long) stage.commit_ns,
                    (unsigned long long) ((stage.window.layer_wait_ms() - stage.wait_start_ms) * 1e6),
                    (unsigned long long) ((stage.window.layer_host_ms() - stage.host_start_ms) * 1e6));
    }
    if (stage.measure_first_token)
        std::printf(",\"first_init_prompt_ns\":%llu,\"first_prefill_run_ns\":%llu,"
                    "\"first_begin_windows_ns\":%llu,\"verify_first2_ns\":[%llu,%llu]",
                    (unsigned long long) stage.first_init_prompt_ns,
                    (unsigned long long) stage.first_prefill_run_ns,
                    (unsigned long long) stage.first_begin_windows_ns,
                    (unsigned long long) stage.verify_first2_ns[0],
                    (unsigned long long) stage.verify_first2_ns[1]);
    if (stage.measure_verify_layers) {
        // Per-source-layer request deltas: wait is ms_wait, pool is ms_pool (the host mapping).
        // Arrays are accumulated in double milliseconds, reset at begin_windows, and converted per
        // element to truncated nanoseconds. Each sum differs from the unchanged scalar
        // layer_wait_ns/layer_host_ns by double rounding plus at most n_layers ns of per-element
        // truncation (<=40 ns for 40 layers).
        const auto& waits = stage.window.verify_layer_wait_ms();
        const auto& pools = stage.window.verify_layer_pool_ms();
        std::printf(",\"verify_layer_wait_ns\":[");
        for (size_t index = 0; index < waits.size(); ++index)
            std::printf("%s%llu", index ? "," : "", (unsigned long long) (waits[index] * 1e6));
        std::printf("],\"verify_layer_pool_ns\":[");
        for (size_t index = 0; index < pools.size(); ++index)
            std::printf("%s%llu", index ? "," : "", (unsigned long long) (pools[index] * 1e6));
        std::printf("]");
    }
    if (stage.measure_verify_dma) {
        std::printf(",\"verify_dma\":[");
        bool first = true;
        for (const auto& layer : stage.window.verify_dma_totals()) {
            std::printf("%s{\"active\":%llu,\"copies\":%llu,\"gather_ns\":%llu,\"submit_ns\":%llu,"
                        "\"pending_ns\":%llu,\"active_wait_ns\":%llu,\"exposed_ns\":%llu", first ? "" : ",",
                        (unsigned long long) layer.active, (unsigned long long) layer.copies,
                        (unsigned long long) layer.gather_ns, (unsigned long long) layer.submit_ns,
                        (unsigned long long) layer.pending_ns, (unsigned long long) layer.active_wait_ns,
                        (unsigned long long) layer.exposed_ns);
            if (pipelined(stage.expert_dma))
                std::printf(",\"interleave_ns\":%llu", (unsigned long long) layer.interleave_ns);
            std::printf("}");
            first = false;
        }
        std::printf("]");
    }
    if (timing) print_timing(*timing, finish && stage.measure_first_token);
    if (finish) std::printf(",\"finish\":\"%s\",\"cursor\":%zu,\"client_ack_ns\":%llu",
                            finish, cursor, (unsigned long long) stage.client_ack_ns);
    else std::printf(",\"cancels\":%u,\"snapshots\":%u,\"snapshot_ns\":%llu,\"snapshot_read_ns\":%llu,"
                     "\"snapshot_copy_ns\":%llu,\"snapshot_hash_ns\":%llu,\"snapshot_crc_ns\":%llu,"
                     "\"snapshot_crc_bytes\":%llu,\"snapshot_trace\":\"%016llx\",\"snapshot_crc\":\"%s\","
                     "\"snapshot_reuses\":%u,\"snapshot_copy_bytes\":%llu,\"snapshot_view_bytes\":%llu",
                     stage.cancels, stage.snapshot.count, (unsigned long long) stage.snapshot.total_ns,
                     (unsigned long long) stage.snapshot.read_ns, (unsigned long long) stage.snapshot.copy_ns,
                     (unsigned long long) stage.snapshot.hash_ns, (unsigned long long) stage.snapshot.crc_ns,
                     (unsigned long long) stage.snapshot.crc_bytes, (unsigned long long) stage.snapshot.trace.digest(),
                     stage.snapshot_crc == crc32c ? "scalar" : "sse42", stage.snapshot.reuses,
                     (unsigned long long) stage.snapshot.copy_bytes, (unsigned long long) stage.snapshot.view_bytes);
    if (!finish && stage.overlap_snapshot_check)
        std::printf(",\"snapshot_critical_ns\":%llu,\"snapshot_wait_ns\":%llu",
                    (unsigned long long) stage.snapshot.critical_ns,
                    (unsigned long long) stage.snapshot.wait_ns);
    if (!finish && stage.async_checkpoint_gdn)
        std::printf(",\"snapshot_gdn_read_ns\":%llu", (unsigned long long) stage.snapshot.gdn_read_ns);
    if (!finish && stage.measure_snapshot) print_snapshot_read(stage.snapshot.detail);
    if (!finish && stage.gdn_pin)
        std::printf(",\"snapshot_pinned_bytes\":%llu", (unsigned long long) stage.gdn_pin->bytes());
    std::puts("}");
    require(std::fflush(stdout) == 0, "service output failed");
}

void print_loopback_report(const Stage& stage, const Plan& p, const Channel& ch, unsigned replays,
                           const Tokens& greedy, size_t count, const DecisionLog* log, const std::string& scenario) {
    std::printf("{\"event\":\"loopback\",\"ok\":true,\"role\":\"%s\",\"cut\":%u,\"n\":%u,\"chunk\":%u,\"chunks\":%u,"
                "\"commits\":%u,\"pos\":%zu,\"replays\":%u,\"bytes_tx\":%llu,\"bytes_rx\":%llu,\"model\":\"%016llx\","
                "\"head_state\":\"%016llx\",\"prefix\":\"%016llx\"",
                stage.segment.layer_begin() ? "tail" : "head",
                p.cut, p.prefill + 1, p.chunk, stage.chunks, stage.commits, stage.history.size(), replays,
                (unsigned long long) ch.sent, (unsigned long long) ch.received, (unsigned long long) p.model,
                (unsigned long long) stage.head_state.digest(), (unsigned long long) prefix(stage.history));
    if (p.super) {
        print_layer_report(stage, p, ch);
        if (log) std::printf(",\"hlen\":%llu", (unsigned long long) stage.hlen);
    }
    if (p.recovery) {
        std::printf(",\"scenario\":\"%s\",\"reconnects\":%u,\"cancels\":%u,\"stop_pos\":%zu",
                    scenario.c_str(), ch.reconnects, stage.cancels, stage.stop_pos.value());
        if (log) {
            std::printf(",\"cursor\":%zu,\"timeouts\":%u,\"decisions\":[", log->cursor(), stage.timeouts);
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

void bind_layer_hooks(Stage& stage, LayerCheck* layer) {
    stage.hooks.on_reset = [layer](Stage&) { if (layer) layer->size = 0; };
    stage.hooks.prepare_layer = [layer](Stage& s, const Plan& p, Prefill& prompt, std::string& err) -> bool {
        if (!layer) return fail(err, "missing layer plan");
        if (p.super) {
            if (!p.service && layer->size != p.super) return fail(err, "missing layer plan");
            layer->size = p.super;
            s.fit = prompt.prepare_external_lm(p.prefill, s.segment.layer_begin() ? layer->tail_cap : layer->head_cap, err);
            return (s.fit >= p.super && prompt.agree_external_lm(p.prefill, p.cut, p.chunk, p.super, err)) ||
                   fail(err, err.empty() ? "incompatible layer-major layout" : err);
        }
        // --measure-prefill is observation only: it must not set layer->size or enable validation.
        return true;
    };
    stage.hooks.finish_layer = [layer](Stage& s, const Plan& plan, Result* reference, std::string& err) -> bool {
        if (!layer) return fail(err, "missing layer plan");
        const auto executed = int64_t(s.history.size());
        const auto begin = s.segment.layer_begin(), end = s.segment.layer_end();
        s.uploads = s.prompt->stats().experts_streamed;
        const std::span<const int32_t> residency = s.gpu ? std::span(s.gpu->experts.residency) : std::span<const int32_t>{};
        // Layer-flow verification belongs to --super (or an explicit LayerCheck); measure-only
        // (layer->size == 0, plan.super == 0) still samples the passive observer below.
        const bool verify_layer = plan.super != 0 || layer->size != 0;
        if (verify_layer && !layer->check(s.trace, begin && !plan.service, executed, s.uploads, err, begin, end,
                                          residency, s.prompt->stats().experts_resident)) return false;
        if (plan.super) s.prompt->release_external_lm();
        if (!plan.recovery) return true;
        if (!(executed == plan.prefill && bool(reference) == (begin && !plan.service)))
            return fail(err, "incomplete prompt");
        (begin ? s.tail_routes : s.head_routes) = route_digest(s.trace, begin, end, executed);
        if (s.measure_prefill) {
            for (const auto& record : s.trace) {
                for (const auto& upload : record.uploads) s.prefill_bytes += upload.second;
                s.layer_flow.emplace_back(record.uploads.size(), route_digest({&record, 1}, begin, end, executed));
                if (s.gpu && s.gpu->cache()) {
                    std::bitset<core::kCompiledGeometry.n_expert> used;
                    for (auto expert : record.ids) used.set(expert);
                    s.gpu->view.prompt_masks.push_back(used.to_string());
                }
            }
        }
        s.trace.clear();
        if (plan.service) return true;
        Result local(0, 1, 1, false);
        if (!capture(s.segment, s.history, local, err)) return false;
        if (reference) {
            const auto split = std::find_if(reference->state.begin(), reference->state.end(),
                                            [&](const Tensor& tensor) { return tensor.layer >= begin; });
            for (auto it = reference->state.begin(); it != split; ++it) observe(s.head_state, *it);
            if (!compare_state({split, reference->state.end()}, local.state, err)) return false;
            s.head_routes = route_digest(layer->reference, 0, begin, executed);
        } else {
            for (const auto& tensor : local.state) observe(s.head_state, tensor);
        }
        s.head_state.u64("prompt-routes", s.head_routes);
        return true;
    };
}

HeadHooks service_head_hooks(ServiceFault fault) {
    HeadHooks hooks;
    hooks.drop_state = [fault](unsigned reconnects) -> std::string {
        return fault == ServiceFault::Retry && reconnects == 1 ? "injected STATE loss" : std::string{};
    };
    hooks.drop_reply = [fault](const HeadDropView& view) -> std::string {
        if (fault != ServiceFault::Retry) return {};
        const auto& h = view.frame.label;
        const bool drop = (h.op == Op::Prefill && !h.pos && !view.plan.fragmented()) ||
                          (view.plan.super && h.op == Op::Drain) ||
                          (h.op == Op::Verify && !view.commits) || view.progress.finished;
        return drop ? "injected response loss" : std::string{};
    };
    hooks.interrupt_block = [fault](const Plan& plan, const Frame& frame) -> std::string {
        const bool partial = fault == ServiceFault::Retry && plan.fragmented() && frame.label.op == Op::Prefill &&
                             frame.label.pos == plan.split_position();
        return partial ? "injected partial HIDDEN loss" : std::string{};
    };
    hooks.closed_error = [fault]() -> std::string {
        return fault == ServiceFault::Closed ? "injected CLOSED loss" : std::string{};
    };
    return hooks;
}

bool worker(Stage& a, const Plan& p, Channel& ch, const std::string& scenario) {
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
        if (h.op == Op::Prefill) return a.head_block(p, f, hidden);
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
            if (scenario == "reconnect" && h.op == Op::Verify && h.rows == 3 && !stalled) {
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
                    interrupt_block = scenario == "reconnect" && p.fragmented() && h.op == Op::Prefill &&
                                      h.pos == p.split_position();
                    if (scenario == "reconnect") {
                        drop = (!p.super && h.op == Op::Prefill && !h.pos) || (h.op == Op::Verify && h.rows == 8) ||
                               (p.super && ((h.op == Op::Drain && !progress.finished) || (h.op == Op::Verify && h.rows == 1))) ||
                               progress.finished;
                    } else drop = !p.service && h.op == Op::Cancel;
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
    print_loopback_report(a, p, ch, cache.replays, {}, 0, nullptr, scenario);
    return true;
}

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
                 Result& expected, std::vector<Result>& ref, const std::string& scenario) {
    Peer peer{b, p, ch, session};
    peer.stall = [&](Op op, uint32_t rows) { return scenario == "reconnect" && op == Op::Verify && rows == 3; };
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
    const auto eos = scenario == "eos-first" ? ref.front().greedy : scenario == "eos-window" ? ref.at(3).greedy : -1;
    const size_t limit = scenario == "limit" ? 1 : ref.size();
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
        if (!continuation && (scenario == "cancel-first" || scenario == "bad-checkpoint" ||
                              (scenario == "cancel" && t == 8))) {
            if (scenario == "bad-checkpoint") b.saved.gdn.at(0) ^= 1;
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
    print_loopback_report(b, p, ch, peer.replays, greedy, state_count, &log, scenario);
}

void serve(Stage& stage, Plan& plan, Channel& channel, Session session, const service::Options& options,
           ServiceFault fault, bool head) {
    require(core::Verifier::nan_guard_on(), "service requires the non-finite logits guard");
    if (!head) {
        std::printf("READY %u ack\n", plan.context);
        std::fflush(stdout);
    }
    for (;;) {
        if (head) {
            const HeadHooks hooks = service_head_hooks(fault);
            const auto result = run_head_service(stage, plan, channel, hooks);
            if (result.quit) return;
            print_done(stage, plan, channel, result.replays);
        } else {
            const auto command = service::line(std::cin, 32 + 12 * plan.context);
            if (command == "QUIT") {
                channel.send({{session, channel.epoch, 1, 0, 0, Op::Quit}, {}});
                return;
            }
            const auto request = service::parse(command, plan.context, plan.vocab);
            gap_trace_request(stage, channel.epoch, "tail");
            plan.service_prompt(uint32_t(request.prompt.size() - 1));
            Peer peer{stage, plan, channel, session};
            const Publish delivery = [&](int32_t id, uint64_t epoch, size_t index, bool& stop) {
                std::printf("T %d %llu %zu\n", id, (unsigned long long) epoch, index);
                if (std::fflush(stdout)) return false;
                const auto started = Clock::now();
                if (stage.measure_first_token && stage.first_token_time == Clock::time_point{})
                    stage.first_token_time = started;
                stop = service::stop(service::line(std::cin, 64), epoch, index);
                stage.client_ack_ns += elapsed_ns(started);
                return true;
            };
            RoundResult round;
            generate(peer, request, options, delivery, round);
            print_done(stage, plan, channel, round.replays, round.finish.c_str(), round.cursor,
                       round.timed ? &round.timing : nullptr);
        }
        stage.reset();
        channel.next_epoch();
    }
}

}  // namespace

void GpuExperts::report(const Plan& plan, const LayerSegment& segment, bool first) const {
    (void) plan;
    (void) segment;
    const auto& v = view;
    std::printf(",\"experts\":{\"placement\":\"%016llx\",\"slots\":%lld,\"fills\":%lld,\"fill_bytes\":%llu,\"fill_ns\":%llu,"
                "\"streamed\":%lld,\"resident\":%lld,\"prompt_file_bytes\":%llu,\"pcie_num\":%d,\"gpu\":%lld,\"cpu\":%lld,"
                "\"cache_hits\":%lld,\"bounce_bytes\":%llu,\"gather_ns\":%llu,\"decode_dma_bytes\":%llu,\"decode_file_bytes\":%llu",
                (unsigned long long) v.placement, (long long) v.slots, (long long) v.fills,
                (unsigned long long) v.fill_bytes, (unsigned long long) v.fill_ns,
                (long long) v.streamed, (long long) v.resident, (unsigned long long) v.prompt_file_bytes,
                v.pcie_num, (long long) v.gpu, (long long) v.cpu,
                (long long) v.cache_hits, (unsigned long long) v.bounce_bytes, (unsigned long long) v.gather_ns,
                (unsigned long long) v.decode_dma_bytes, (unsigned long long) v.decode_file_bytes);
    if (first) {
        std::printf(",\"initial_experts\":[");
        for (size_t slot = 0; slot < initial_selected.size(); ++slot) {
            const auto [layer, expert] = initial_selected[slot];
            std::printf("%s[%d,%d]", slot ? "," : "", layer, expert);
        }
        std::printf("]");
    }
    std::printf(",\"decode_uploads\":[");
    for (size_t index = 0; index < v.decode_uploads.size(); ++index)
        std::printf("%s%lld", index ? "," : "", (long long) v.decode_uploads[index]);
    std::printf("]");
    if (!v.prompt_masks.empty()) {
        std::printf(",\"prompt_masks\":[");
        for (size_t index = 0; index < v.prompt_masks.size(); ++index)
            std::printf("%s\"%s\"", index ? "," : "", v.prompt_masks[index].c_str());
        std::printf("]");
    }
    if (swap_limit > 0) {
        std::printf(",\"swap_limit\":%d,\"swap_rounds\":%u,\"swap_fills\":%lld,\"swap_bytes\":%llu,"
                    "\"swap_file_bytes\":%llu,\"swap_issue_ns\":%llu,\"swap_wait_ns\":%llu,"
                    "\"swap_multi\":%s,\"map_bytes\":%llu,\"swap_publish_ns\":%llu",
                    swap_limit, swaps.rounds, (long long) swaps.fills, (unsigned long long) swaps.bytes,
                    (unsigned long long) swaps.file_bytes, (unsigned long long) swaps.issue_ns,
                    (unsigned long long) swaps.wait_ns, swap_multi ? "true" : "false",
                    (unsigned long long) swaps.map_bytes, (unsigned long long) swaps.publish_ns);
    }
    std::printf("}");
}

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
    bind_layer_hooks(stage, &layer);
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
              ServiceFault fault, LayerCheck* layer, uint32_t frame, const Ranking* gpu_experts) {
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
    bind_layer_hooks(stage, !layer && options.measure_prefill ? &ordinary : layer);
    stage.measure_prefill = options.measure_prefill;
    stage.time_service = options.time_service;
    stage.measure_first_token = options.measure_first_token;
    stage.measure_verify_layers = options.measure_verify_layers;
    stage.measure_verify_dma = options.measure_verify_dma;
    stage.expert_dma = options.expert_dma;
    stage.swap_retain_heat = options.swap_retain_heat;
    stage.state_tracking = serving || !scenario.empty();
    stage.capture_checkpoint = !scenario.empty() || (serving && !port);
    if (!port) {
        stage.snapshot_crc = service::snapshot_crc(options.fast_snapshot_crc);
        stage.reuse_checkpoint = options.reuse_checkpoint;
        if (options.pin_checkpoint_gdn) stage.gdn_pin.emplace();
        stage.snapshot_views = options.snapshot_views;
        stage.measure_snapshot = options.measure_snapshot;
        stage.overlap_snapshot_check = options.overlap_snapshot_check;
        stage.async_checkpoint_gdn = options.async_checkpoint_gdn;
    }
    p.model = stage.open(base, cut, !port);
    if (gpu_experts) {
        auto& gpu = stage.gpu.emplace();
        if (!gpu.open(p, stage.segment, *gpu_experts, options, stage.err))
            throw std::runtime_error(stage.err);
    }
    if (serving) serve(stage, p, ch, session, options, fault, !port);
    else if (port) coordinator(stage, p, ch, session, prompt, rows, ref, scenario);
    else worker(stage, p, ch, scenario);
    if (stage.measure_prefill && stage.gpu && stage.gpu->cache() && stage.initialized) {
        auto& experts = stage.gpu->experts;
        check(stage.window.check_residency(experts.residency, stage.err) && experts.verify(stage.segment, stage.err), stage.err);
    }
}
}  // namespace strata::program::parity
