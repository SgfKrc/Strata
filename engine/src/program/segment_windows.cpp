// P1.3: compare a native chain and a copy between independent stages with a
// whole-model T=1 replay. Keep only the reference prefixes on the host.
#include "segment_probe.hpp"
#include "segment_expert_parity.hpp"
#include "segment_layer_major.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/program/segment_window.hpp"
#include "strata/program/runtime_config.hpp"
#include "strata/program/split_ring.hpp"
#include "strata/prefill/prefill_diag.hpp"
#include "strata/prefill/prefill.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>

namespace strata::program::parity {
namespace {
constexpr int width = kernels::kVerifyNarrowT;
constexpr int replay_steps = 32;
using Tokens = std::vector<int32_t>;
using Subset = ExpertParity::Subset;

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
    std::vector<uint8_t> prompt_ids;

    void trace_stage(prefill::Prefill& prefill, const LayerSegment& seg, int64_t rows, int64_t chunk, int64_t& pos) {
        const auto& geometry = seg.geometry();
        const auto begin = seg.layer_begin(), end = seg.layer_end();
        prefill.on_routes = [&, begin, end, rows, chunk, next = begin](int64_t source, const int32_t* ids, int64_t count) mutable {
            const auto width = std::min(chunk, rows - pos) * geometry.n_expert_used;
            if (width <= 0 || count != width || source != next)
                throw std::runtime_error("unexpected prompt route block or layer");
            auto* dest = prompt_ids.data() + pos * geometry.n_layers * geometry.n_expert_used + source * width;
            for (int64_t index = 0; index < count; ++index) {
                if (ids[index] < 0 || ids[index] > UINT8_MAX) throw std::runtime_error("invalid routed expert");
                dest[index] = (uint8_t) ids[index];
            }
            if (++next == end) {
                next = begin;
                pos += width / geometry.n_expert_used;
            }
        };
    }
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

struct SwapTrial {
    static constexpr int interval = kSwapInterval;
    using Batch = std::vector<std::array<int32_t, 4>>;
    std::vector<Batch> rounds;
    int64_t fills = 0;
    uint64_t bytes = 0, map_bytes = 0, file_bytes = 0;
    uint64_t issue_ns = 0, publish_ns = 0, wait_ns = 0, cancel_bytes = 0, cancel_ns = 0;
    int cancelled = -1;

    static Batch plan(const SegmentWindow& window) {
        Batch batch;
        for (const auto& swap : window.queued()) batch.push_back({swap.layer, swap.out_e, swap.in_e, swap.slot});
        return batch;
    }

    bool update(Stage& stage, int limit, const SwapTrial* reference, bool timed, std::string& err) {
        const auto before = stage.seg.expert_storage().file_bytes;
        auto& window = stage.window;
        auto& [cache, residency, selected] = stage.experts;
        const auto pos = window.position();
        const auto count = stage.seg.geometry().n_expert;
        auto start = Clock::now();
        if (!window.queue_swaps(limit, err)) return false;
        auto issue = elapsed_ns(start);
        auto batch = plan(window);
        uint64_t payload = 0;
        for (const auto& [layer, old_id, new_id, slot] : batch) {
            if (selected.at(slot) != std::make_pair(layer, old_id) || residency.at(layer * count + new_id) != core::kNotResident)
                return fail(err, "wrong replacement owner");
            payload += kernels::cpu::expert_layout().blob_bytes(layer);
        }
        if (reference && batch != reference->rounds.at(rounds.size())) return fail(err, "retry plan differs");
        if (reference && cancelled < 0 && !batch.empty()) {
            std::string rejected;
            Tokens token{0}, pred{-1};
            std::span<const float> input;
            if (stage.seg.layer_begin()) input = {stage.seg.handoff().host(), (size_t) stage.seg.handoff().floats_per_row()};
            if (window.queue_swaps(limit, rejected) || window.verify(pos, token, input, pred, rejected) ||
                window.commit(pos, 1, rejected)) return fail(err, "window accepted work during swap");
            const auto heat = window.dispatch().usage;
            start = Clock::now();
            if (!window.resolve_swaps(false, err)) return false;
            cancel_ns = issue + elapsed_ns(start);
            cancelled = (int) rounds.size();
            cancel_bytes = payload * 2;
            fills += 2 * batch.size();
            if (window.position() != pos || window.dispatch().usage != heat) return fail(err, "cancel changed cursor or heat");
            if (!window.check_residency(residency, err) || !stage.experts.verify(stage.seg, err)) return false;
            start = Clock::now();
            if (!window.queue_swaps(limit, err)) return false;
            issue = elapsed_ns(start);
            if (plan(window) != batch) return fail(err, "cancel changed swap plan");
        }
        issue_ns += issue;
        start = Clock::now();
        if (!window.resolve_swaps(true, err, window.expert_dma() ? &wait_ns : nullptr)) return false;
        publish_ns += elapsed_ns(start);
        if (window.position() != pos) return fail(err, "swap advanced cursor");
        for (const auto& [layer, old_id, new_id, slot] : batch) {
            selected[slot] = {layer, new_id};
            residency[layer * count + old_id] = core::kNotResident;
            residency[layer * count + new_id] = slot;
            if (timed) continue;
            const auto* blob = stage.seg.experts()->blob(layer, new_id);
            if (!blob || cache.slot_of(layer, old_id) != core::kNotResident || cache.slot_of(layer, new_id) != slot)
                return fail(err, "unpublished replacement");
            if (!cache.verify_slot(slot, blob, err, kernels::cpu::expert_layout().blob_bytes(layer))) return false;
        }
        bytes += payload;
        fills += batch.size();
        if (!batch.empty()) map_bytes += (stage.seg.layer_end() - stage.seg.layer_begin()) * count * sizeof(int32_t);
        rounds.push_back(std::move(batch));
        file_bytes += stage.seg.expert_storage().file_bytes - before;
        return timed || window.check_residency(residency, err);
    }

    void report() const {
        std::printf(",\"swap_bytes\":%llu,\"map_bytes\":%llu,\"issue_ns\":%llu,\"publish_ns\":%llu,"
                    "\"cancel_round\":%d,\"cancel_bytes\":%llu,\"cancel_ns\":%llu,\"extra_fills\":%lld",
                    (unsigned long long) bytes, (unsigned long long) map_bytes, (unsigned long long) issue_ns,
                    (unsigned long long) publish_ns, cancelled, (unsigned long long) cancel_bytes,
                    (unsigned long long) cancel_ns, (long long) fills);
        if (cancelled >= 0) return;
        std::printf(",\"rounds\":[");
        for (size_t round = 0; round < rounds.size(); ++round) {
            std::printf("%s[", round ? "," : "");
            for (size_t index = 0; index < rounds[round].size(); ++index) {
                const auto& [layer, old_id, new_id, slot] = rounds[round][index];
                std::printf("%s[%d,%d,%d,%d]", index ? "," : "", layer, old_id, new_id, slot);
            }
            std::printf("]");
        }
        std::printf("]");
    }
};

struct DecodeSide {
    CacheStats prompt;
    SlotLoan loan;
    SwapTrial swaps;
    SegmentWindow::DmaStats transfers;
    int fetch_admit = 0, pcie_num = 0;
    int64_t fetch_admitted = 0;
    int64_t gpu = 0, cpu = 0, cache_hits = 0;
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
        if (plan.pcie && !plan.single_path()) prompt.uploads.resize(seg.layer_end() - seg.layer_begin());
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
        if (!stage.window.check_dispatch(count, err)) return false;
        const auto& dispatch = stage.window.dispatch();
        const auto* measured = stage.window.expert_dma();
        cache_hits = dispatch.cache_hits;
        gpu = cache_hits + dispatch.pcie_experts;
        cpu = dispatch.multi_entries;
        pool_ms = dispatch.ms_run;
        fetch_admit = dispatch.fetch_admit;
        fetch_admitted = dispatch.fetch_admitted;
        pcie_num = dispatch.pcie_num;
        after_decode = stage.seg.expert_storage();
        if (measured) {
            transfers = *measured;
            const auto file_bytes = after_decode.file_bytes - before_decode.file_bytes;
            if (after_decode.file_bytes < before_decode.file_bytes ||
                (before_decode.resident_bytes ? (swaps.file_bytes || file_bytes > transfers.bytes)
                                              : file_bytes != transfers.bytes + swaps.file_bytes))
                return fail(err, "expert DMA and source bytes disagree");
        }
        if (!stage.cache()) return true;
        if (stage.cache()->fills() != prompt.fills + stage.refills + swaps.fills) return fail(err, "unexpected cache fills");
        return stage.experts.verify(stage.seg, err);
    }

    void report(const char* role, const HostReplay* host) const {
        std::printf(",\"%s\":{\"slots\":%lld,\"fills\":%lld,\"fill_bytes\":%llu,\"fill_ns\":%llu,"
                    "\"resident\":%lld,\"streamed\":%lld,\"gpu\":%lld,\"cpu\":%lld,\"pool_ms\":%.6f",
                    role, (long long) prompt.slots, (long long) prompt.fills, (unsigned long long) prompt.fill_bytes,
                    (unsigned long long) prompt.fill_ns, (long long) prompt.hits, (long long) prompt.misses,
                    (long long) gpu, (long long) cpu, pool_ms);
        if (host) {
            if (!host->plan.single_path()) std::printf(",\"stream_bytes\":%llu", (unsigned long long) prompt.stream_bytes);
            if (host->plan.swaps || host->plan.pcie) std::printf(",\"pcie_num\":%d", pcie_num);
            if (host->plan.swaps || host->plan.single_path()) {
                std::printf(",\"fetch_admit\":%d,\"fetch_admitted\":%lld", fetch_admit, (long long) fetch_admitted);
                if (!swaps.rounds.empty()) swaps.report();
                if (host->plan.pcie)
                    std::printf(",\"swap_file_bytes\":%llu,\"swap_wait_ns\":%llu",
                                (unsigned long long) swaps.file_bytes, (unsigned long long) swaps.wait_ns);
            }
        }
        if (host && (!host->plan.swaps || host->plan.pcie)) {
            if (host->plan.pcie) {
                std::printf(",\"bounce_bytes\":%llu,\"gather_ns\":%llu,\"decode_dma_bytes\":%llu,\"cache_hits\":%lld",
                            (unsigned long long) transfers.pinned, (unsigned long long) transfers.gather_ns,
                            (unsigned long long) transfers.bytes, (long long) cache_hits);
                auto counts = [](const char* name, const auto& values) {
                    std::printf(",\"%s\":[", name);
                    for (size_t index = 0; index < values.size(); ++index)
                        std::printf("%s%lld", index ? "," : "", (long long) values[index]);
                    std::printf("]");
                };
                if (!host->plan.single_path()) counts("uploads", prompt.uploads);
                counts("decode_uploads", transfers.uploads);
            }
            if (!host->plan.single_path() || !host->plan.budget)
                std::printf(",\"dma_bytes\":%llu", (unsigned long long) dma_bytes);
            std::printf(",\"ram_bytes\":%llu,\"pinned_bytes\":%llu,\"locked_bytes\":%llu,\"prepare_ns\":%llu,"
                        "\"dma\":%lld,\"staging_ms\":%.6f,"
                        "\"prompt_ram\":%lld,\"prompt_file_bytes\":%llu,\"decode_ram\":%lld,\"decode_file_bytes\":%llu",
                        (unsigned long long) before.resident_bytes, (unsigned long long) before.pinned_bytes,
                        (unsigned long long) before.locked_bytes, (unsigned long long) prepare_ns,
                        (long long) dma, prompt.staging_ms, (long long) (after_prompt.ram_reads - before.ram_reads),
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
    const DecodeRun* retry_of = nullptr;
    int swap_limit = 0;
    ExpertParity* probe = nullptr;
    Subset subset = Subset::None;
    DecodeSide head, tail;
    Tokens greedy;
    uint64_t startup_ns = 0, prefill_ns = 0, setup_ns = 0, total_ns = 0;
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
        if (subset == Subset::None && path != Path::Whole &&
            (!host || !host->plan.swaps || host->plan.pcie || retry_of || (!head.swaps.fills && !tail.swaps.fills)))
            return compare_prediction(expected, got, err);
        if (first_state < 0 && !compare_state(expected.state, got.state, difference)) first_state = index;
        if (first_logits < 0 && std::memcmp(expected.logits.data(), got.logits.data(), got.logits.size() * sizeof(float)))
            first_logits = index;
        for (size_t id = 0; id < got.logits.size(); ++id)
            max_abs = std::max(max_abs, std::abs(double(got.logits[id]) - expected.logits[id]));
        if (subset == Subset::None) expected = std::move(got);
        return true;
    }

    void report(const char* name, bool split = true) const {
        std::printf(",\"%s\":{\"prefill_ns\":%llu,\"window_ns\":[", name, (unsigned long long) prefill_ns);
        for (size_t index = 0; index < window_ns.size(); ++index)
            std::printf("%s%llu", index ? "," : "", (unsigned long long) window_ns[index]);
        std::printf("]");
        if (host && host->plan.single_path())
            std::printf(",\"startup_ns\":%llu,\"setup_ns\":%llu,\"total_ns\":%llu", (unsigned long long) startup_ns,
                        (unsigned long long) setup_ns, (unsigned long long) total_ns);
        if (host && host->plan.loan)
            std::printf(",\"free_before\":%llu,\"free_after\":%llu", (unsigned long long) free_before, (unsigned long long) free_after);
        head.report(split ? "head" : "model", host);
        if (split) tail.report("tail", host);
        std::printf("}");
    }

    bool check_prompt(Stage& front, Stage& back, LayerCheck::Trace& trace, Result&& got,
                      const std::vector<int64_t>& ids, std::string& err) {
        const auto cut = front.seg.layer_end();
        const auto& geometry = front.seg.geometry();
        auto map = front.experts.residency;
        const auto& last = back.experts.residency;
        const auto start = cut * geometry.n_expert;
        if (!last.empty()) std::copy(last.begin() + start, last.end(), map.begin() + start);
        for (const auto& record : trace) {
            auto& stage = record.layer < cut ? front : back;
            auto& side = record.layer < cut ? head : tail;
            if (host->plan.pcie) side.prompt.uploads.at(record.layer - stage.seg.layer_begin()) += record.uploads.size();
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
    auto* host = decode ? decode->host : nullptr;
    const bool single = host && host->plan.single_path();
    const auto started = single ? Clock::now() : Clock::time_point{};
    auto mark = [&] {
        const auto previous = decode->total_ns;
        decode->total_ns = elapsed_ns(started);
        return decode->total_ns - previous;
    };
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
    if (decode && decode->slots) {
        const auto front = decode->slots - (decode->subset == Subset::Without);
        const auto back = split && decode->subset != Subset::Only ? decode->slots : 0;
        if (front && !head.experts.fill(head.seg, decode->ranked, front, decode->head.prompt, err)) return false;
        if (back && !tail.experts.fill(tail.seg, decode->ranked, back, decode->tail.prompt, err)) return false;
    }
    const bool loan_trial = host && host->plan.loan;
    const bool borrow = loan_trial && decode->replay;
    const int swaps = decode ? decode->swap_limit : 0;
    if (host) {
        const bool mapped = !host->plan.budget || (!single && !loan_trial && !decode->replay);
        if (!decode->head.prepare(head, host->plan, decode->pin, mapped, err) ||
            !decode->tail.prepare(tail, host->plan, decode->pin, mapped, err)) return false;
    }
    if (single) decode->startup_ns = mark();
    if (n > 1) {
        LayerCheck::Trace trace, tail_trace;
        std::optional<Result> measured;
        int64_t front_pos = 0, back_pos = 0;
        prefill::PrefillDiag diag_first, diag_second;
        prefill::Prefill first, second;
        first.set_diag(&diag_first);
        second.set_diag(&diag_second);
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
            diag_first.observe_before_layer = cut;
            diag_first.on_layer_rows = record(rows->boundary);
            first.on_chunk = record(rows->output);
            if (layer) {
                diag_first.on_layer = [&](auto&& record) { trace.push_back(std::move(record)); };
                diag_first.observe |= prefill::PrefillDiag::ObserveLayerMajor;
            } else first.force_chunk(chunk, n - 1 <= chunk, false);
        }
        if (host && !host->plan.trace_experts && !single) {
            auto& result = measured.emplace(n - 1, chunk, g.hc_dim(), true);
            diag_second.observe_before_layer = cut;
            diag_second.on_layer_rows = record(result.boundary);
            second.on_chunk = record(result.output);
            diag_first.on_layer = [&](auto&& item) { trace.push_back(std::move(item)); };
            diag_second.on_layer = [&](auto&& item) { tail_trace.push_back(std::move(item)); };
            diag_first.observe |= prefill::PrefillDiag::ObserveStaged;
            diag_second.observe |= prefill::PrefillDiag::ObserveStaged;
        }
        size_t total = 0;
        if (loan_trial && cudaMemGetInfo(&decode->free_before, &total) != cudaSuccess) return fail(err, "no device memory sample");
        if (!init(first, head, borrow ? &decode->head.loan : nullptr) ||
            (split && !init(second, tail, borrow ? &decode->tail.loan : nullptr))) return false;
        if (loan_trial && cudaMemGetInfo(&decode->free_after, &total) != cudaSuccess) return fail(err, "no device memory sample");
        if (host && host->plan.trace_experts) {
            host->prompt_ids.resize((n - 1) * g.n_layers * g.n_expert_used);
            host->trace_stage(first, head.seg, n - 1, chunk, front_pos);
            host->trace_stage(second, tail.seg, n - 1, chunk, back_pos);
        }
        const auto start = decode ? Clock::now() : Clock::time_point{};
        if (!first.run(prompt.data(), n - 1, 0, err)) return false;
        if (host && host->plan.trace_experts && (front_pos != n - 1 || back_pos != n - 1))
            return fail(err, "incomplete prompt route trace");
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
                if (measured) {
                    trace.insert(trace.end(), std::make_move_iterator(tail_trace.begin()), std::make_move_iterator(tail_trace.end()));
                    if (!decode->check_prompt(head, tail, trace, std::move(*measured), prompt, err)) return false;
                    if (decode->head.dma != first.stats().experts_dma || decode->tail.dma != second.stats().experts_dma)
                        return fail(err, "direct upload count disagrees with registered blobs");
                } else {
                    decode->head.dma = first.stats().experts_dma;
                    decode->tail.dma = second.stats().experts_dma;
                    if (!decode->pin && (decode->head.dma || decode->tail.dma)) return fail(err, "unexpected direct upload");
                }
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
    if (single && n > 1) decode->prefill_ns = mark();
    if (loan_trial && (!decode->head.check_restored(head, err) || !decode->tail.check_restored(tail, err))) return false;
    if (host) {
        decode->head.before_decode = head.seg.expert_storage();
        decode->tail.before_decode = tail.seg.expert_storage();
    }
    if (!head.window.init(head.seg, pool, n - 1, err, nullptr, head.cache(), head.refills)) return false;
    if (decode && decode->probe && !decode->probe->attach(head.window, err)) return false;
    if (split && !tail.window.init(tail.seg, pool, n - 1, err, external ? nullptr : &head.seg.handoff(),
                                   tail.cache(), tail.refills)) return false;
    if (path == Path::Native && !head.window.chain(tail.window, err)) return false;
    if (host && host->plan.pcie && (!head.window.enable_expert_dma(err) || !tail.window.enable_expert_dma(err)))
        return false;
    if (swaps && (!head.window.enable_swaps(head.experts.cache, err) || !tail.window.enable_swaps(tail.experts.cache, err)))
        return false;
    auto& projection = external ? tail.window : head.window;
    std::vector<int64_t> history(prompt.begin(), prompt.end() - 1);
    if (single) {
        decode->greedy.reserve(replay_steps);
        decode->window_ns.reserve(replay_steps);
        decode->setup_ns = mark();
    }
    auto step = [&](const Tokens& tokens, int keep, int index) {
        const int64_t pos = (int64_t) history.size();
        Tokens pred(tokens.size(), -1);
        std::string rejected;
        const auto start = decode && !single ? Clock::now() : Clock::time_point{};
        if (!head.window.verify(pos, tokens, {}, pred, err)) return false;
        if (!decode && head.window.verify(pos, tokens, {}, pred, rejected)) return fail(err, "overwrote pending window");
        if (external) {
            const auto hand = head.window.output();
            if (hand.empty() || (!decode && tail.window.verify(pos, tokens, hand.subspan(1), pred, rejected)))
                return fail(err, "missing output or accepted truncated handoff");
            if (!tail.window.verify(pos, tokens, hand, pred, err)) return false;
        }
        const auto verify_ns = decode && !single ? elapsed_ns(start) : 0;
        if (!single && swaps && !index && (head.window.queue_swaps(swaps, rejected) || tail.window.queue_swaps(swaps, rejected)))
            return fail(err, "overwrote pending window with swap");
        if (greedy_keep(tokens, pred) != keep) return fail(err, "unexpected acceptance length");
        Result got(0, 1, 1, false);
        if (!single) {
            got.logits.resize(g.n_vocab);
            if (!projection.copy_logits(keep - 1, got.logits) || !got.predict(err) || got.greedy != pred[keep - 1])
                return fail(err, "invalid greedy projection");
        }
        if (!decode && head.window.commit(pos, 0, rejected)) return fail(err, "zero-row commit accepted");
        const auto commit = decode && !single ? Clock::now() : Clock::time_point{};
        if (external && !tail.window.commit(pos, keep, err)) return false;
        if (!head.window.commit(pos, keep, err)) return false;
        if (decode) decode->window_ns.push_back(single ? mark() : verify_ns + elapsed_ns(commit));
        if (!head.window.output().empty() || (!single && head.window.commit(pos, keep, rejected)))
            return fail(err, "stale output or decision");
        history.insert(history.end(), tokens.begin(), tokens.begin() + keep);
        if (head.window.position() != (int64_t) history.size() || (external && tail.window.position() != head.window.position()))
            return fail(err, "wrong committed position");
        if (single) {
            decode->greedy.push_back(pred[keep - 1]);
            return true;
        }
        if (!capture(head.seg, history, got, err) || (split && !capture(tail.seg, history, got, err))) return false;
        if (decode && decode->probe && !decode->probe->observe(index, head.seg, head.experts.cache, got,
                decode->replay ? &ref.at(index) : nullptr, decode->subset, err)) return false;
        if (decode) return decode->observe(path, ref, std::move(got), index, err);
        if (split) return compare_prediction(ref.at(index), got, err);
        ref.push_back(std::move(got));
        return true;
    };
    if (!step({(int32_t) prompt.back()}, 1, 0)) return false;
    if (decode) {
        const auto& inputs = decode->replay ? *decode->replay : decode->greedy;
        const auto* prior = decode->retry_of;
        for (int index = 1; index < replay_steps; ++index) {
            if (swaps && index % SwapTrial::interval == 0 &&
                (!decode->head.swaps.update(head, swaps, prior ? &prior->head.swaps : nullptr, single, err) ||
                 !decode->tail.swaps.update(tail, swaps, prior ? &prior->tail.swaps : nullptr, single, err))) return false;
            if (!step({inputs.at(index - 1)}, 1, index)) {
                err = "window " + std::to_string(index) + ": " + err;
                return false;
            }
        }
        if (prior && (decode->head.swaps.cancelled < 0 || decode->tail.swaps.cancelled < 0))
            return fail(err, "retry did not cancel a nonempty batch on both sides");
        if (single && (!head.window.check_residency(head.experts.residency, err) ||
                       !tail.window.check_residency(tail.experts.residency, err))) return false;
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
        auto comparison = [&](const DecodeRun& control, const DecodeRun& changed) {
            std::printf(",\"first_state\":%d,\"difference\":\"%s\",\"first_logits\":%d,\"max_abs\":%.17g,\"greedy_match\":%s",
                        changed.first_state, changed.difference.c_str(), changed.first_logits, changed.max_abs,
                        control.greedy == changed.greedy ? "true" : "false");
            predictions("cached_greedy", changed.greedy);
        };
        auto differences = [&](const char* event, const DecodeRun& control, const DecodeRun& changed) {
            std::printf("{\"event\":\"%s\",\"ok\":true,\"cut\":%lld,\"n\":%zu,\"chunk\":512,\"width\":1,\"state_tensors\":%zu,\"vocab\":%zu",
                        event, (long long) cut, prompt.size(), ref.front().state.size(), ref.front().logits.size());
            comparison(control, changed);
            predictions("greedy", control.greedy);
            control.report("control");
        };
        if (host.single_path()) {
            HostReplay trial{host};
            DecodeRun sample{ranked, slots, nullptr, &trial, host.pin_experts};
            sample.swap_limit = host.swaps;
            const auto* event = host.trace_experts ? "expert_pcie_routes" : "expert_pcie_timing";
            execute(Path::External, sample, event);
            if (host.trace_experts) {
                const auto& ids = trial.prompt_ids;
                const auto path = std::string(std::getenv("STRATA_ROUTE_DUMP")) + ".prompt";
                auto* file = std::fopen(path.c_str(), "wbx");
                if (!file) throw std::runtime_error("cannot create " + path);
                const auto written = std::fwrite(ids.data(), 1, ids.size(), file);
                if (std::fclose(file) || written != ids.size()) throw std::runtime_error("cannot write " + path);
            }
            const auto* fetch = RuntimeConfig::value("STRATA_ADAPT_FETCH");
            std::printf("{\"event\":\"%s\",\"ok\":true,\"cut\":%lld,\"n\":%zu,\"chunk\":512,\"width\":1,"
                        "\"swap_limit\":%d,\"interval\":%d,\"fetch_requested\":%d", event, (long long) cut, prompt.size(),
                        host.swaps, host.swaps ? SwapTrial::interval : 0, fetch ? std::atoi(fetch) : 0);
            if (host.budget) std::printf(",\"budget\":%llu", (unsigned long long) host.budget);
            predictions("greedy", sample.greedy);
            sample.report(host.swaps ? "adaptive" : "control");
            std::puts("}");
            return;
        }
        if (host.swaps) {
            HostReplay trial{host};
            const bool compare_profile = !host.calibrated.empty();
            const auto& candidate = compare_profile ? host.calibrated : ranked;
            DecodeRun control{ranked, slots, nullptr, &trial};
            DecodeRun adaptive{candidate, slots, &control.greedy, &trial};
            DecodeRun extra{candidate, slots, &control.greedy, &trial};
            adaptive.swap_limit = host.swaps;
            execute(Path::External, control, "static");
            if (compare_profile) execute(Path::External, extra, "calibrated");
            execute(Path::External, adaptive, "adaptive");
            if (!compare_profile) {
                extra.retry_of = &adaptive;
                extra.swap_limit = host.swaps;
                execute(Path::External, extra, "retry");
            }
            differences(compare_profile ? "expert_pcie_profile" : host.pcie ? "expert_pcie_swaps" : "expert_swaps", control, adaptive);
            const auto* fetch = RuntimeConfig::value("STRATA_ADAPT_FETCH");
            std::printf(",\"swap_limit\":%d,\"interval\":%d,\"fetch_requested\":%d", host.swaps, SwapTrial::interval,
                        fetch ? std::atoi(fetch) : 0);
            if (compare_profile) {
                Tokens selected;
                for (const auto& pair : candidate) selected.push_back(pair.second);
                predictions("initial_experts", selected);
                extra.report("calibrated");
            }
            adaptive.report("adaptive");
            if (!compare_profile) extra.report("retry");
            std::puts("}");
            return;
        }
        if (host.budget || host.loan || host.pcie) {
            HostReplay trial{host};
            const bool pin = host.loan && host.budget;
            const bool demand = host.pcie && !host.budget && !host.repeat_experts;
            DecodeRun baseline{ranked, demand ? 0 : slots, nullptr, &trial, pin};
            DecodeRun replay{ranked, slots, &baseline.greedy, &trial, pin};
            DecodeRun pinned{ranked, slots, &baseline.greedy, &trial, true};
            const auto* control = demand ? "demand" : host.loan ? "control" : "mapped";
            const auto* variant = demand ? "cached" : host.loan ? "loan" : host.repeat_experts ? "repeat" : "pageable";
            const auto* event = demand ? "expert_pcie" : host.loan ? "expert_loan" : host.repeat_experts ? "expert_pcie_repeat" :
                                host.pcie ? "expert_pcie_ram" : "expert_ram";
            const bool compare_pin = host.budget && !host.loan;
            execute(Path::External, baseline, control);
            execute(Path::External, replay, variant);
            if (compare_pin) execute(Path::External, pinned, "pinned");
            std::printf("{\"event\":\"%s\",\"ok\":true,\"cut\":%lld,\"n\":%zu,\"chunk\":512,\"width\":1,\"state_tensors\":%zu,"
                        "\"vocab\":%zu,\"budget\":%llu", event,
                        (long long) cut, prompt.size(), ref.front().state.size(),
                        ref.front().logits.size(), (unsigned long long) host.budget);
            predictions("greedy", baseline.greedy);
            baseline.report(control);
            replay.report(variant);
            if (compare_pin) pinned.report("pinned");
            std::puts("}");
            return;
        }
        DecodeRun control{ranked, 0}, whole{ranked, slots * 2, &control.greedy};
        DecodeRun native{ranked, slots, &control.greedy}, cached{ranked, slots, &control.greedy};
        auto probe = host.parity ? std::make_unique<ExpertParity>() : nullptr;
        std::optional<DecodeRun> isolated, without;
        control.probe = whole.probe = probe.get();
        execute(Path::External, control, "uncached");
        if (probe) {
            std::string err;
            if (!probe->select(ranked, err)) throw std::runtime_error(err);
            auto& single = isolated.emplace(DecodeRun{probe->selected, 1, &control.greedy});
            single.probe = probe.get();
            single.subset = Subset::Only;
            execute(Path::External, single, "isolated");
            if (single.head.gpu != (int64_t) probe->hits.size() || single.tail.gpu)
                throw std::runtime_error("isolated dispatch differs from observed hits");
            auto& rest = without.emplace(DecodeRun{probe->remaining, slots, &control.greedy});
            rest.probe = probe.get();
            rest.subset = Subset::Without;
            execute(Path::External, rest, "without selected expert");
        }
        execute(Path::Whole, whole, "cached whole");
        execute(Path::Native, native, "cached native");
        execute(Path::External, cached, "cached external");
        differences(probe ? "expert_parity" : "cache_windows", control, whole);
        if (probe) {
            std::printf(",\"isolated\":{\"layer\":0");
            comparison(control, *isolated);
            isolated->report("dispatch");
            probe->report();
            std::printf("},\"without\":{\"layer\":0");
            comparison(control, *without);
            without->report("dispatch");
            std::printf("}");
        }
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
