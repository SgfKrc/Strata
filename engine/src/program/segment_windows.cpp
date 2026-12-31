// P1.3: compare a native chain and a copy between independent stages with a
// whole-model T=1 replay. Keep only the reference prefixes on the host.
#include "segment_probe.hpp"
#include "segment_layer_major.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/program/segment_window.hpp"
#include "strata/program/split_ring.hpp"
#include "strata/prefill/prefill.hpp"

#include <cstdio>
#include <optional>
#include <stdexcept>

namespace strata::program::parity {
namespace {
constexpr int width = kernels::kVerifyNarrowT;
constexpr int replay_steps = 32;
using Tokens = std::vector<int32_t>;

struct Stage {
    LayerSegment seg;
    StaticExperts experts;
    int64_t refills = 0;
    SegmentWindow window;
    core::ConversationCheckpoint prefix;

    const core::ExpertCache* cache() const { return experts.cache.valid() ? &experts.cache : nullptr; }

    // All trials append after the same immutable prompt. The checkpoint restores
    // the indexer spare and the recurrent state. Committed prompt K/V stay in place.
    bool reset(std::string& err) {
        if (!core::conversation_checkpoint_restore(prefix, seg.session(), seg.geometry(), err)) return false;
        return window.resume((int64_t) prefix.ids.size(), err);
    }
};

// Reference index 0 is the committed service first window. Index k is the
// state and prediction after k more accepted inputs, including k=width+1.
using Reference = std::vector<Result>;

struct HostReplay {
    const HostPlan& plan;
    LayerCheck routes;
    std::optional<Result> prompt;
};

struct SlotLoan {
    int32_t first = -1;
    uint64_t need = 0, bytes = 0, refill_bytes = 0, refill_ns = 0, file_bytes = 0;
    std::string dirty;
    std::vector<int> uploads;

    bool lend(Stage& stage, int64_t chunk, std::string& err) {
        auto& [cache, residency, selected] = stage.experts;
        const auto& geometry = stage.seg.geometry();
        need = prefill::Prefill::bytes_needed(geometry, stage.seg.session(), chunk);
        if (!need || need > (uint64_t) cache.bytes())
            return fail(err, "loan needs " + std::to_string(need) + " bytes, cache has " + std::to_string(cache.bytes()));
        const auto count = split_lend_slots(cache.slots(), cache.bytes(), cache.slot_offsets(),
                                            kernels::cpu::expert_layout().max_blob, need);
        first = (int32_t) (cache.slots() - count);
        bytes = cache.bytes() - cache.bytes_of(first);
        uploads.resize(count);
        dirty.reserve(count);
        for (auto slot = first; slot < cache.slots(); ++slot) {
            const auto [layer, expert] = selected[slot];
            residency[layer * geometry.n_expert + expert] = core::kNotResident;
        }
        return true;
    }

    bool restore(Stage& stage, prefill::Prefill& path, std::string& err) {
        auto& [cache, residency, selected] = stage.experts;
        const auto before = stage.seg.expert_storage();
        const auto start = Clock::now();
        if (!path.idle(err) || !cache.scrub_loan_boundary(first, err)) return false;
        const auto base = cache.bytes_of(first);
        for (auto slot = first; slot < cache.slots(); ++slot) {
            const bool refill = slot == first || path.borrow_slot_touched(cache.bytes_of(slot) - base,
                                                                         cache.bytes_of(slot + 1) - base);
            dirty.push_back(refill ? '1' : '0');
            if (!refill) continue;
            const auto [layer, expert] = selected[slot];
            const auto size = kernels::cpu::expert_layout().blob_bytes(layer);
            if (!cache.fill_slot_blocking(slot, stage.seg.experts()->blob(layer, expert), err, size)) return false;
            refill_bytes += size;
            ++stage.refills;
        }
        if (!cache.sync_queued(err)) return false;
        for (auto slot = first; slot < cache.slots(); ++slot) {
            const auto [layer, expert] = selected[slot];
            residency[layer * stage.seg.geometry().n_expert + expert] = slot;
        }
        path.reset_borrow_tracking();
        refill_ns = elapsed_ns(start);
        const auto after = stage.seg.expert_storage();
        file_bytes = after.file_bytes - before.file_bytes;
        return after.ram_reads == before.ram_reads || fail(err, "loan overlapped the host complement");
    }
};

struct DecodeSide {
    CacheStats prompt;
    SlotLoan loan;
    int64_t gpu = 0, cpu = 0;
    double pool_ms = 0;
    ExpertStorage before, after_prompt, before_decode, after_decode;
    uint64_t prepare_ns = 0, dma_bytes = 0, verify_ns = 0;
    int64_t dma = 0;

    bool prepare(Stage& stage, const HostPlan& plan, bool pin, bool mapped, std::string& err) {
        auto& seg = stage.seg;
        const auto prior = seg.stats().host_pinned_bytes;
        if (!mapped) {
            const auto start = Clock::now();
            if (!seg.prepare_expert_ram(stage.experts.cache, plan.ranked, plan.budget, pin, err)) return false;
            prepare_ns = elapsed_ns(start);
        }
        before = after_prompt = seg.expert_storage();
        if (before.pinned_bytes + before.locked_bytes > before.resident_bytes ||
            seg.stats().host_pinned_bytes != prior + before.pinned_bytes || (!pin && before.pinned_bytes))
            return fail(err, "unexpected host expert registration");
        const auto outside = seg.layer_begin() ? seg.layer_begin() - 1 : seg.layer_end();
        if (seg.experts()->pinned(outside, 0) || seg.experts()->blob(outside, 0)) return fail(err, "expert outside segment");
        return true;
    }

    bool check_restored(Stage& stage, std::string& err) {
        const auto start = Clock::now();
        if (!stage.experts.verify(stage.seg, err)) return false;
        verify_ns = elapsed_ns(start);
        return true;
    }

    bool finish(Stage& stage, int64_t count, std::string& err) {
        const auto& dispatch = stage.window.dispatch();
        const auto layers = stage.seg.layer_end() - stage.seg.layer_begin();
        gpu = dispatch.cache_hits;
        cpu = dispatch.multi_entries;
        pool_ms = dispatch.ms_run;
        after_decode = stage.seg.expert_storage();
        if (dispatch.experts != count * layers * stage.seg.geometry().n_expert_used || gpu + cpu != dispatch.experts ||
            cpu != dispatch.cache_refused || cpu != dispatch.multi_misses || dispatch.offload_entries ||
            dispatch.pcie_experts || dispatch.tail_skipped || dispatch.fetch_admitted || (!stage.cache() && gpu))
            return fail(err, "inconsistent static window dispatch");
        if (!stage.cache()) return true;
        if (stage.cache()->fills() != prompt.fills + stage.refills) return fail(err, "static slots refilled during replay");
        return stage.experts.verify(stage.seg, err);
    }

    void report(const char* role, bool host) const {
        std::printf(",\"%s\":{\"slots\":%lld,\"fills\":%lld,\"fill_bytes\":%llu,\"fill_ns\":%llu,"
                    "\"resident\":%lld,\"streamed\":%lld,\"gpu\":%lld,\"cpu\":%lld,\"pool_ms\":%.6f",
                    role, (long long) prompt.slots, (long long) prompt.fills, (unsigned long long) prompt.fill_bytes,
                    (unsigned long long) prompt.fill_ns, (long long) prompt.hits, (long long) prompt.misses,
                    (long long) gpu, (long long) cpu, pool_ms);
        if (host) {
            std::printf(",\"ram_bytes\":%llu,\"pinned_bytes\":%llu,\"locked_bytes\":%llu,\"prepare_ns\":%llu,"
                        "\"stream_bytes\":%llu,\"dma\":%lld,\"dma_bytes\":%llu,\"staging_ms\":%.6f,"
                        "\"prompt_ram\":%lld,\"prompt_file_bytes\":%llu,\"decode_ram\":%lld,\"decode_file_bytes\":%llu",
                        (unsigned long long) before.resident_bytes, (unsigned long long) before.pinned_bytes,
                        (unsigned long long) before.locked_bytes, (unsigned long long) prepare_ns,
                        (unsigned long long) prompt.stream_bytes, (long long) dma, (unsigned long long) dma_bytes,
                        prompt.staging_ms, (long long) (after_prompt.ram_reads - before.ram_reads),
                        (unsigned long long) (after_prompt.file_bytes - before.file_bytes),
                        (long long) (after_decode.ram_reads - before_decode.ram_reads),
                        (unsigned long long) (after_decode.file_bytes - before_decode.file_bytes));
            if (verify_ns) {
                std::printf(",\"need_bytes\":%llu,\"lent_bytes\":%llu,\"dirty\":\"%s\",\"refill_bytes\":%llu,"
                            "\"refill_file_bytes\":%llu,\"refill_ns\":%llu,\"verify_ns\":%llu,\"lent_uploads\":[",
                            (unsigned long long) loan.need, (unsigned long long) loan.bytes, loan.dirty.c_str(),
                            (unsigned long long) loan.refill_bytes, (unsigned long long) loan.file_bytes,
                            (unsigned long long) loan.refill_ns, (unsigned long long) verify_ns);
                for (size_t slot = 0; slot < loan.uploads.size(); ++slot)
                    std::printf("%s%d", slot ? "," : "", loan.uploads[slot]);
                std::printf("]");
            }
        }
        std::printf("}");
    }
};

struct DecodeRun {
    const Ranking& ranked;
    int64_t slots;
    const Tokens* replay = nullptr;
    HostReplay* host = nullptr;
    bool pin = false;
    DecodeSide head, tail;
    Tokens greedy;
    uint64_t prefill_ns = 0;
    size_t free_before = 0, free_after = 0;
    std::vector<uint64_t> window_ns;
    int first_state = -1, first_logits = -1;
    std::string difference;
    double max_abs = 0;

    bool observe(Path path, Reference& ref, Result&& got, int index, std::string& err) {
        greedy.push_back((int32_t) got.greedy);
        if (!replay) {
            ref.push_back(std::move(got));
            return true;
        }
        auto& expected = ref.at(index);
        if (path != Path::Whole) return compare_prediction(expected, got, err);
        if (first_state < 0 && !compare_state(expected.state, got.state, difference)) first_state = index;
        if (first_logits < 0 && std::memcmp(expected.logits.data(), got.logits.data(), got.logits.size() * sizeof(float)))
            first_logits = index;
        for (size_t id = 0; id < got.logits.size(); ++id)
            max_abs = std::max(max_abs, std::abs(double(got.logits[id]) - expected.logits[id]));
        expected = std::move(got);
        return true;
    }

    void report(const char* name, bool split = true) const {
        std::printf(",\"%s\":{\"prefill_ns\":%llu,\"window_ns\":[", name, (unsigned long long) prefill_ns);
        for (size_t index = 0; index < window_ns.size(); ++index)
            std::printf("%s%llu", index ? "," : "", (unsigned long long) window_ns[index]);
        std::printf("]");
        if (host && host->plan.loan)
            std::printf(",\"free_before\":%llu,\"free_after\":%llu", (unsigned long long) free_before, (unsigned long long) free_after);
        head.report(split ? "head" : "model", host != nullptr);
        if (split) tail.report("tail", host != nullptr);
        std::printf("}");
    }

    bool check_prompt(Stage& front, Stage& back, LayerCheck::Trace& trace, Result&& got,
                      const std::vector<int64_t>& ids, std::string& err) {
        const auto cut = front.seg.layer_end();
        const auto& geometry = front.seg.geometry();
        auto map = front.experts.residency;
        const auto& last = back.experts.residency;
        const auto start = cut * geometry.n_expert;
        std::copy(last.begin() + start, last.end(), map.begin() + start);
        for (const auto& record : trace) {
            auto& stage = record.layer < cut ? front : back;
            auto& side = record.layer < cut ? head : tail;
            for (const auto& [expert, bytes] : record.uploads) {
                side.prompt.stream_bytes += bytes;
                if (side.loan.first >= 0) {
                    const auto slot = stage.cache()->slot_of(record.layer, expert);
                    if (slot >= side.loan.first) ++side.loan.uploads.at(slot - side.loan.first);
                }
                if (stage.seg.experts()->pinned(record.layer, expert)) {
                    ++side.dma;
                    side.dma_bytes += bytes;
                }
            }
        }
        auto& routes = host->routes;
        routes.size = got.output.chunk;
        if (!routes.check(trace, replay != nullptr, got.output.n, head.prompt.misses + tail.prompt.misses,
                          err, 0, geometry.n_layers, map, head.prompt.hits + tail.prompt.hits)) return false;
        const std::vector<int64_t> prefix(ids.begin(), ids.end() - 1);
        if (!got.complete(err) || !capture(front.seg, prefix, got, err) || !capture(back.seg, prefix, got, err) ||
            !project(back.seg, got, err)) return false;
        if (replay) return compare(*host->prompt, got, err);
        host->prompt.emplace(std::move(got));
        return true;
    }
};

bool run(const SegmentOptions& base, int64_t cut, const std::vector<int64_t>& prompt,
         Path path, Reference& ref, int& trials, std::string& err, int64_t chunk = 512, Result* rows = nullptr,
         LayerCheck* layer = nullptr, DecodeRun* decode = nullptr) {
    const bool split = path != Path::Whole, external = path == Path::External;
    const auto n = (int64_t) prompt.size();
    kernels::cpu::ExpertPool pool(4, false);
    Stage tail, head;  // Destroy the native chain's caller first.
    auto open = [&](Stage& stage, int64_t lo, int64_t hi) {
        auto opts = base;
        opts.layer_begin = lo;
        opts.layer_end = hi;
        return stage.seg.open(opts, err) && stage.seg.open_experts(err);
    };
    if (!open(head, 0, split ? cut : -1) || (split && !open(tail, cut, -1))) return false;
    const auto& g = head.seg.geometry();
    if (decode && decode->slots &&
        (!head.experts.fill(head.seg, decode->ranked, decode->slots, decode->head.prompt, err) ||
         (split && !tail.experts.fill(tail.seg, decode->ranked, decode->slots, decode->tail.prompt, err)))) return false;
    auto* host = decode ? decode->host : nullptr;
    const bool loan_trial = host && host->plan.loan;
    const bool borrow = loan_trial && decode->replay;
    if (host) {
        const bool mapped = loan_trial ? !host->plan.budget : !decode->replay;
        if (!decode->head.prepare(head, host->plan, decode->pin, mapped, err) ||
            !decode->tail.prepare(tail, host->plan, decode->pin, mapped, err)) return false;
    }
    if (n > 1) {
        LayerCheck::Trace trace, tail_trace;
        std::optional<Result> measured;
        prefill::Prefill first, second;
        first.set_stage(0, head.seg.layer_end(), split ? &second : nullptr);
        if (split) second.set_stage(cut, -1, nullptr);
        auto init = [&](prefill::Prefill& prefill, Stage& stage, SlotLoan* loan) {
            auto& seg = stage.seg;
            if (loan && !loan->lend(stage, chunk, err)) return false;
            return prefill.init(seg.weights(), seg.geometry(), seg.session(), seg.experts(), stage.cache(),
                                stage.cache() ? stage.experts.residency.data() : nullptr, chunk, seg.stream(), err,
                                loan ? stage.experts.cache.device_slot(loan->first) : nullptr, loan ? loan->bytes : 0);
        };
        if (rows) {
            first.observe_before_layer = cut;
            first.on_layer_rows = record(rows->boundary);
            first.on_chunk = record(rows->output);
            if (layer) first.on_lm_layer = [&](auto&& record) { trace.push_back(std::move(record)); };
            else first.force_chunk(chunk, n - 1 <= chunk, false);
        }
        size_t total = 0;
        if (loan_trial && cudaMemGetInfo(&decode->free_before, &total) != cudaSuccess) return fail(err, "no device memory sample");
        if (!init(first, head, borrow ? &decode->head.loan : nullptr) ||
            (split && !init(second, tail, borrow ? &decode->tail.loan : nullptr))) return false;
        if (loan_trial && cudaMemGetInfo(&decode->free_after, &total) != cudaSuccess) return fail(err, "no device memory sample");
        if (host) {
            auto& result = measured.emplace(n - 1, chunk, g.hc_dim(), true);
            second.observe_before_layer = cut;
            second.on_layer_rows = record(result.boundary);
            second.on_chunk = record(result.output);
            first.set_staged_observer([&](auto&& item) { trace.push_back(std::move(item)); });
            second.set_staged_observer([&](auto&& item) { tail_trace.push_back(std::move(item)); });
        }
        const auto start = decode ? Clock::now() : Clock::time_point{};
        if (!first.run(prompt.data(), n - 1, 0, err)) return false;
        if (decode) {
            if (cudaDeviceSynchronize() != cudaSuccess) return fail(err, "window prefill sync failed");
            decode->prefill_ns = elapsed_ns(start);
            auto collect = [&](const prefill::PrefillStats& stats, CacheStats& dest) {
                dest.hits = stats.experts_resident;
                dest.misses = stats.experts_streamed;
                dest.staging_ms = stats.ms_experts_host;
                return stats.tokens == n - 1 && stats.chunk_major_rows == n - 1 && !stats.experts_cpu &&
                       stats.chunks == (n - 2) / chunk + 1 && (decode->slots || !dest.hits);
            };
            if (!collect(first.stats(), decode->head.prompt) || (split && !collect(second.stats(), decode->tail.prompt)))
                return fail(err, "unexpected window prefill placement");
            if (host) {
                decode->head.after_prompt = head.seg.expert_storage();
                decode->tail.after_prompt = tail.seg.expert_storage();
                trace.insert(trace.end(), std::make_move_iterator(tail_trace.begin()), std::make_move_iterator(tail_trace.end()));
                if (!decode->check_prompt(head, tail, trace, std::move(*measured), prompt, err)) return false;
                if (decode->head.dma != first.stats().experts_dma || decode->tail.dma != second.stats().experts_dma)
                    return fail(err, "direct upload count disagrees with registered blobs");
                if (borrow && (!decode->head.loan.restore(head, first, err) ||
                               !decode->tail.loan.restore(tail, second, err))) return false;
            }
        }
        if (layer) {
            const auto& stats = first.stats();
            if (stats.tokens != n - 1 || stats.chunk_major_rows || stats.experts_cpu || stats.experts_resident || stats.experts_dma)
                return fail(err, "unexpected reference prefill path");
            if (!layer->check(trace, false, n - 1, stats.experts_streamed, err) ||
                !capture(head.seg, {prompt.begin(), prompt.end() - 1}, *rows, err)) return false;
        }
    }
    if (loan_trial && (!decode->head.check_restored(head, err) || !decode->tail.check_restored(tail, err))) return false;
    if (host) {
        decode->head.before_decode = head.seg.expert_storage();
        decode->tail.before_decode = tail.seg.expert_storage();
    }
    if (!head.window.init(head.seg, pool, n - 1, err, nullptr, head.cache(), head.refills)) return false;
    if (split && !tail.window.init(tail.seg, pool, n - 1, err, external ? nullptr : &head.seg.handoff(),
                                   tail.cache(), tail.refills)) return false;
    if (path == Path::Native && !head.window.chain(tail.window, err)) return false;
    auto& projection = external ? tail.window : head.window;
    std::vector<int64_t> history(prompt.begin(), prompt.end() - 1);
    auto step = [&](const Tokens& tokens, int keep, int index) {
        const int64_t pos = (int64_t) history.size();
        Tokens pred(tokens.size(), -1);
        std::string rejected;
        const auto start = decode ? Clock::now() : Clock::time_point{};
        if (!head.window.verify(pos, tokens, {}, pred, err)) return false;
        if (!decode && head.window.verify(pos, tokens, {}, pred, rejected)) return fail(err, "overwrote pending window");
        if (external) {
            const auto hand = head.window.output();
            if (hand.empty() || (!decode && tail.window.verify(pos, tokens, hand.subspan(1), pred, rejected)))
                return fail(err, "missing output or accepted truncated handoff");
            if (!tail.window.verify(pos, tokens, hand, pred, err)) return false;
        }
        const auto verify_ns = decode ? elapsed_ns(start) : 0;
        if (greedy_keep(tokens, pred) != keep) return fail(err, "unexpected acceptance length");
        Result got(0, 1, 1, false);
        got.logits.resize(g.n_vocab);
        if (!projection.copy_logits(keep - 1, got.logits) || !got.predict(err) || got.greedy != pred[keep - 1])
            return fail(err, "invalid greedy projection");
        if (!decode && head.window.commit(pos, 0, rejected)) return fail(err, "zero-row commit accepted");
        const auto commit = decode ? Clock::now() : Clock::time_point{};
        if (external && !tail.window.commit(pos, keep, err)) return false;
        if (!head.window.commit(pos, keep, err)) return false;
        if (decode) decode->window_ns.push_back(verify_ns + elapsed_ns(commit));
        if (!head.window.output().empty() || head.window.commit(pos, keep, rejected))
            return fail(err, "stale output or decision");
        history.insert(history.end(), tokens.begin(), tokens.begin() + keep);
        if (head.window.position() != (int64_t) history.size() || (external && tail.window.position() != head.window.position()))
            return fail(err, "wrong committed position");
        if (!capture(head.seg, history, got, err) || (split && !capture(tail.seg, history, got, err))) return false;
        if (decode) return decode->observe(path, ref, std::move(got), index, err);
        if (split) return compare_prediction(ref.at(index), got, err);
        ref.push_back(std::move(got));
        return true;
    };
    if (!step({(int32_t) prompt.back()}, 1, 0)) return false;
    if (decode) {
        const auto& inputs = decode->replay ? *decode->replay : decode->greedy;
        for (int index = 1; index < replay_steps; ++index) {
            if (!step({inputs.at(index - 1)}, 1, index)) {
                err = "window " + std::to_string(index) + ": " + err;
                return false;
            }
        }
        return decode->head.finish(head, replay_steps, err) && (!split || decode->tail.finish(tail, replay_steps, err));
    }
    if (!split) {
        for (int k = 1; k <= width + 1; ++k)
            if (!step({(int32_t) ref.back().greedy}, 1, k)) return false;
        return true;
    }
    for (auto* s : {&head, &tail}) {
        s->prefix.ids.assign(prompt.begin(), prompt.end());
        if (!core::conversation_checkpoint_save(s->prefix, s->seg.session(), g, err)) return false;
        core::conversation_checkpoint_join(s->prefix.gdn.data());
    }
    for (int t = 1; t <= width; ++t) for (int k = 1; k <= t; ++k) {
        history.resize(n);
        Tokens drafts;
        for (int i = 0; i < t; ++i) drafts.push_back((int32_t) ref[i].greedy);
        if (k < t) drafts[k] = (drafts[k] + 1) % g.n_vocab;
        const bool accepted = head.reset(err) && tail.reset(err) && step(drafts, k, k);
        if (!accepted || !step({(int32_t) ref[k].greedy}, 1, k + 1)) {
            err = "T=" + std::to_string(t) + " keep=" + std::to_string(k) + (accepted ? " next: " : " commit: ") + err;
            return false;
        }
        ++trials;
    }
    return true;
}
}  // namespace

Reference serial_reference(const SegmentOptions& base, int64_t cut, const std::vector<int64_t>& prompt,
                           int64_t chunk, Result* prefill, LayerCheck* layer) {
    if (prompt.size() + width + 1 > (size_t) base.max_context) throw std::invalid_argument("window exceeds context");
    for (auto id : prompt) if (id < 0 || id >= core::kCompiledGeometry.n_vocab) throw std::invalid_argument("bad token");
    Reference ref;
    int trials = 0;
    std::string err;
    if (layer && !prefill) throw std::invalid_argument("layer-major reference requires prefill rows");
    if (!run(base, cut, prompt, Path::Whole, ref, trials, err, chunk, prefill, layer)) throw std::runtime_error("serial: " + err);
    return ref;
}

void check_windows(const SegmentOptions& base, int64_t cut, const std::vector<int64_t>& prompt,
                   const Ranking& ranked, int64_t slots, const HostPlan& host) {
    if (slots) {
        if (prompt.size() + replay_steps - 1 > (size_t) base.max_context) throw std::invalid_argument("static replay exceeds context");
        Reference ref;
        auto execute = [&](Path path, DecodeRun& sample, const char* name) {
            int trials = 0;
            std::string err;
            if (!run(base, cut, prompt, path, ref, trials, err, 512, nullptr, nullptr, &sample))
                throw std::runtime_error(std::string(name) + ": " + err);
        };
        auto predictions = [](const char* name, const Tokens& ids) {
            std::printf(",\"%s\":[", name);
            for (size_t index = 0; index < ids.size(); ++index) std::printf("%s%d", index ? "," : "", ids[index]);
            std::printf("]");
        };
        if (host.budget || host.loan) {
            HostReplay trial{host};
            const bool pin = host.loan && host.budget;
            DecodeRun baseline{ranked, slots, nullptr, &trial, pin};
            DecodeRun replay{ranked, slots, &baseline.greedy, &trial, pin};
            DecodeRun pinned{ranked, slots, &baseline.greedy, &trial, true};
            const auto* control = host.loan ? "control" : "mapped";
            const auto* variant = host.loan ? "loan" : "pageable";
            execute(Path::External, baseline, control);
            execute(Path::External, replay, variant);
            if (!host.loan) execute(Path::External, pinned, "pinned");
            std::printf("{\"event\":\"%s\",\"ok\":true,\"cut\":%lld,\"n\":%zu,\"chunk\":512,\"width\":1,\"state_tensors\":%zu,"
                        "\"vocab\":%zu,\"budget\":%llu", host.loan ? "expert_loan" : "expert_ram",
                        (long long) cut, prompt.size(), ref.front().state.size(),
                        ref.front().logits.size(), (unsigned long long) host.budget);
            predictions("greedy", baseline.greedy);
            baseline.report(control);
            replay.report(variant);
            if (!host.loan) pinned.report("pinned");
            std::puts("}");
            return;
        }
        DecodeRun control{ranked, 0}, whole{ranked, slots * 2, &control.greedy};
        DecodeRun native{ranked, slots, &control.greedy}, cached{ranked, slots, &control.greedy};
        execute(Path::External, control, "uncached");
        execute(Path::Whole, whole, "cached whole");
        execute(Path::Native, native, "cached native");
        execute(Path::External, cached, "cached external");
        std::printf("{\"event\":\"cache_windows\",\"ok\":true,\"cut\":%lld,\"n\":%zu,\"chunk\":512,\"width\":1,\"state_tensors\":%zu,"
                    "\"vocab\":%zu,\"first_state\":%d,\"difference\":\"%s\",\"first_logits\":%d,\"max_abs\":%.17g,"
                    "\"greedy_match\":%s",
                    (long long) cut, prompt.size(), ref.front().state.size(), ref.front().logits.size(),
                    whole.first_state, whole.difference.c_str(), whole.first_logits, whole.max_abs,
                    control.greedy == cached.greedy ? "true" : "false");
        predictions("greedy", control.greedy);
        predictions("cached_greedy", cached.greedy);
        control.report("control");
        whole.report("whole", false);
        native.report("native");
        cached.report("cached");
        std::puts("}");
        return;
    }
    auto ref = serial_reference(base, cut, prompt, 512);
    auto execute = [&](Path path, const char* name) {
        int trials = 0;
        std::string err;
        if (!run(base, cut, prompt, path, ref, trials, err)) throw std::runtime_error(std::string(name) + ": " + err);
        return trials;
    };
    const int native = execute(Path::Native, "native");
    const int external = execute(Path::External, "external");
    std::printf("{\"event\":\"windows\",\"ok\":true,\"cut\":%lld,\"n\":%zu,\"native\":%d,\"external\":%d,\"width\":%d,"
                "\"state_tensors\":%zu,\"vocab\":%zu,\"greedy\":[", (long long) cut, prompt.size(), native, external, width,
                ref.front().state.size(), ref.front().logits.size());
    for (size_t i = 0; i < ref.size(); ++i) std::printf("%s%lld", i ? "," : "", (long long) ref[i].greedy);
    std::puts("]}");
}
}  // namespace strata::program::parity
