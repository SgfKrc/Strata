#pragma once

#include "segment_probe.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/prefill/lm_walk_rule.hpp"
#include "strata/prefill/prefill_diag.hpp"
#include "strata/prefill/prefill.hpp"

#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <set>
#include <tuple>

namespace strata::program::parity {

struct PrefetchSide {
    uint64_t run_ns = 0, early_wait_ns = 0, demand_wait_ns = 0, drain_ns = 0;
    uint64_t file_bytes = 0, upload_bytes = 0, unused_bytes = 0;
    std::vector<std::array<size_t, 4>> counts;

    void report(const char* role) const {
        std::printf(",\"%s\":{\"run_ns\":%llu,\"early_wait_ns\":%llu,\"demand_wait_ns\":%llu,\"drain_ns\":%llu,"
                    "\"file_bytes\":%llu,\"upload_bytes\":%llu,\"unused_bytes\":%llu,\"counts\":[", role,
                    (unsigned long long) run_ns, (unsigned long long) early_wait_ns, (unsigned long long) demand_wait_ns,
                    (unsigned long long) drain_ns, (unsigned long long) file_bytes, (unsigned long long) upload_bytes,
                    (unsigned long long) unused_bytes);
        for (const auto& item : counts) {
            std::printf("%s[%zu,%zu,%zu,%zu]", &item == &counts.front() ? "" : ",", item[0], item[1], item[2], item[3]);
        }
        std::printf("]}");
    }
};

struct PrefetchRun {
    using Mode = prefill::LmPrefetch;
    Mode mode;
    uint64_t walk_ns = 0;
    PrefetchSide head, tail;

    const char* name() const {
        return mode == Mode::Demand ? "demand" : mode == Mode::All ? "all" : "previous";
    }

    bool account(const std::vector<prefill::LmLayer>& trace, int64_t cut, std::string& err) {
        const auto& geometry = core::kCompiledGeometry;
        for (size_t index = 0; index < trace.size(); ++index) {
            const auto& record = trace[index];
            if (record.device_rows != (record.layer < cut)) return fail(err, "prefetch changed residual placement");
            auto& side = record.layer < cut ? head : tail;
            std::set<int32_t> expected;
            if (mode == Mode::All) {
                for (int32_t expert = 0; expert < geometry.n_expert; ++expert) expected.insert(expert);
            } else if (mode == Mode::Previous && record.pos) {
                const auto& prior = trace[index - geometry.n_layers];
                expected.insert(prior.ids.begin(), prior.ids.end());
            }
            const auto bytes = record.uploads.front().second;
            std::set<int32_t> routed;
            for (const auto& upload : record.uploads) {
                routed.insert(upload.first);
                side.upload_bytes += upload.second;
            }
            size_t reads = 0, used = 0;
            for (auto [expert, copied] : record.early_reads) {
                if (!expected.erase(expert)) return fail(err, "unexpected prefetch candidate");
                const bool consumed = routed.contains(expert);
                if (consumed && !copied) return fail(err, "consumed a skipped prefetch");
                reads += copied;
                used += consumed;
            }
            if (!expected.empty()) return fail(err, "missing prefetch candidate");
            side.unused_bytes += (reads - used) * bytes;
            side.counts.push_back({record.early_reads.size(), reads, used, record.uploads.size()});
            side.early_wait_ns += record.early_wait_ns;
            side.demand_wait_ns += record.demand_wait_ns;
            side.drain_ns += record.drain_ns;
        }
        for (const auto* side : {&head, &tail}) {
            if (side->file_bytes != side->upload_bytes + side->unused_bytes)
                return fail(err, "file source and completed staging bytes disagree");
        }
        return true;
    }
};

struct LayerCheck {
    using Prefill = prefill::Prefill;
    using Trace = std::vector<prefill::LmLayer>;
    int64_t head_cap = 0, tail_cap = 0;
    prefill::PinFault fault = prefill::PinFault::None;
    bool fallback = false;
    int64_t head_fit = 0, tail_fit = 0, size = 0;
    int64_t confirmed = 0, rejected = 0, restored = 0;
    std::string decline;
    Trace reference;
    std::vector<std::vector<int32_t>> chunk_routes;
    std::vector<PrefetchRun> prefetch;

    bool prepare(Prefill& first, Prefill& second, int64_t rows, int64_t cut, int64_t chunk, std::string& err) {
        confirmed = rejected = restored = 0;
        const auto previous_size = size;
        head_fit = first.prepare_external_lm(rows, head_cap, decline);
        if (head_fit) tail_fit = second.prepare_external_lm(rows, tail_cap, decline);
        size = prefill::lm_even_size(rows, chunk, std::min(head_fit, tail_fit));
        if (!reference.empty() && previous_size != size) return fail(err, "changed super-chunk layout");
        if (!size) {
            first.release_external_lm();
            second.release_external_lm();
            return fallback || fail(err, "layer-major required: " + decline);
        }
        std::string ignored;
        if (first.agree_external_lm(rows, cut, chunk, head_fit + chunk, ignored) ||
            first.agree_external_lm(rows + 1, cut, chunk, size, ignored) ||
            second.agree_external_lm(rows, cut + 1, chunk, size, ignored) ||
            second.agree_external_lm(rows, cut, chunk + 1, size, ignored)) return fail(err, "accepted incompatible layout");
        return first.agree_external_lm(rows, cut, chunk, size, err) && second.agree_external_lm(rows, cut, chunk, size, err);
    }

    static bool round_trip(LayerSegment& seg, std::span<const int64_t> prefix, std::string& err) {
        core::ConversationCheckpoint checkpoint;
        checkpoint.ids.assign(prefix.begin(), prefix.end());
        auto& session = seg.session();
        if (seg.layer_begin() == 0 && (session.ple_prev[0] != (prefix.size() < 2 ? -1 : prefix[prefix.size() - 2]) ||
                                       session.ple_prev[1] != prefix.back())) return fail(err, "uncommitted PLE IDs");
        if (!core::conversation_checkpoint_save(checkpoint, session, seg.geometry(), err)) return false;
        if (!core::conversation_checkpoint_join(checkpoint.gdn.data()) || checkpoint.gdn.empty() ||
            cudaMemset(session.gdn_state, 0, checkpoint.gdn.size()) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) return fail(err, "failed to clear recurrent state");
        return core::conversation_checkpoint_restore(checkpoint, session, seg.geometry(), err);
    }

    bool walk(Prefill& first, Prefill& second, LayerSegment& head, LayerSegment& tail,
              std::span<const int64_t> ids, Result& out, std::string& err) {
        const auto rows = (int64_t) ids.size();
        auto* sample = prefetch.empty() ? nullptr : &prefetch.back();
        while (confirmed < rows) {
            const auto tokens = ids.subspan(confirmed, std::min(size, rows - confirmed));
            std::span<const float> block, unused;
            auto start = sample ? Clock::now() : Clock::time_point{};
            if (!first.run_external_lm(tokens, confirmed, {}, block, err)) return false;
            if (sample) sample->head.run_ns += elapsed_ns(start);
            if (block.size() != tokens.size() * head.geometry().hc_dim() || first.layer_major_mid())
                return fail(err, "incomplete head block");
            std::string ignored;
            if (second.run_external_lm(tokens, confirmed, block.subspan(1), unused, ignored) ||
                second.run_external_lm(tokens.first(tokens.size() - 1), confirmed, block, unused, ignored) ||
                second.run_external_lm(tokens, confirmed + 1, block, unused, ignored) ||
                second.stats().tokens != confirmed) return fail(err, "tail consumed a partial or displaced block");
            ++rejected;
            if (sample) start = Clock::now();
            if (!second.run_external_lm(tokens, confirmed, block, unused, err)) return false;
            if (sample) sample->tail.run_ns += elapsed_ns(start);
            if (second.run_external_lm(tokens, confirmed, block, unused, ignored)) return fail(err, "replayed committed block");
            const auto end = confirmed + (int64_t) tokens.size();
            if (!unused.empty() || second.layer_major_mid() || out.output.next != end || out.boundary.next != end ||
                first.stats().tokens != end || second.stats().tokens != end) return fail(err, "incomplete tail block");
            confirmed = end;
            if (confirmed < rows) {
                if (!round_trip(head, ids.first(confirmed), err) || !round_trip(tail, ids.first(confirmed), err)) return false;
                ++restored;
            }
        }
        first.release_external_lm();
        second.release_external_lm();
        return true;
    }

    bool check(Trace& trace, bool compare_reference, int64_t rows, int64_t streamed, std::string& err,
               int64_t begin = 0, int64_t end = core::kCompiledGeometry.n_layers,
               std::span<const int32_t> residency = {}, int64_t resident = 0) {
        const auto& geometry = core::kCompiledGeometry;
        const auto& layout = kernels::cpu::expert_layout();
        const auto layers = end - begin;
        const auto slots = geometry.n_expert_used;
        if (!residency.empty() && residency.size() != (size_t) (geometry.n_layers * geometry.n_expert))
            return fail(err, "incomplete residency table");
        std::sort(trace.begin(), trace.end(), [](const auto& left, const auto& right) {
            return std::tie(left.pos, left.layer) < std::tie(right.pos, right.layer);
        });
        if ((int64_t) trace.size() != (1 + (rows - 1) / size) * layers) return fail(err, "missing layer records");
        for (size_t index = 0; index < trace.size(); ++index) {
            const auto& record = trace[index];
            const auto pos = (int64_t) index / layers * size;
            const auto layer = begin + (int64_t) index % layers;
            const auto count = std::min(size, rows - pos) * slots;
            const auto label = "layer " + std::to_string(layer) + " block at " + std::to_string(pos);
            if (record.layer != layer || record.pos != pos || record.capacity != size ||
                (int64_t) record.ids.size() != count || record.weights.size() != record.ids.size() ||
                !std::all_of(record.weights.begin(), record.weights.end(), [](float value) { return std::isfinite(value); }))
                return fail(err, label + ": invalid routing");
            std::set<int32_t> missing(record.ids.begin(), record.ids.end());
            if (!residency.empty()) {
                if (*missing.begin() < 0 || *missing.rbegin() >= geometry.n_expert)
                    return fail(err, label + ": invalid expert ID");
                resident -= (int64_t) std::erase_if(missing, [&](int32_t expert) {
                    return residency[layer * geometry.n_expert + expert] >= 0;
                });
            }
            for (auto [expert, bytes] : record.uploads) {
                if (expert < 0 || expert >= geometry.n_expert || !missing.erase(expert) || !bytes ||
                    bytes != layout.blob_bytes(layer)) return fail(err, label + ": unexpected expert upload");
                --streamed;
            }
            if (!missing.empty()) return fail(err, label + ": missing expert upload");
            if (compare_reference) {
                const auto& ref = reference.at(pos / size * geometry.n_layers + layer);
                if (!same(ref.ids, record.ids, label + " expert IDs", err, slots) ||
                    !same(ref.weights, record.weights, label + " route weights", err, slots)) return false;
            }
        }
        if (streamed) return fail(err, "expert stream count mismatch");
        if (resident) return fail(err, "resident expert count mismatch");
        if (!compare_reference && layers == geometry.n_layers) reference = std::move(trace);
        return true;
    }

    void report() const {
        std::printf(",\"head_cap\":%lld,\"tail_cap\":%lld,\"head_fit\":%lld,\"tail_fit\":%lld,\"super\":%lld,"
                    "\"confirmed\":%lld,\"rejected_blocks\":%lld,\"restored\":%lld,\"decline\":\"%s\"",
                    (long long) head_cap, (long long) tail_cap, (long long) head_fit, (long long) tail_fit,
                    (long long) size, (long long) confirmed, (long long) rejected, (long long) restored, decline.c_str());
        if (!prefetch.empty()) {
            for (const auto& sample : prefetch) {
                std::printf(",\"%s\":{\"walk_ns\":%llu", sample.name(), (unsigned long long) sample.walk_ns);
                sample.head.report("head");
                sample.tail.report("tail");
                std::printf("}");
            }
            return;
        }
        std::printf(",\"flow\":[");
        for (const auto& record : reference) {
            std::printf("%s{\"pos\":%lld,\"layer\":%lld,\"device\":%s,\"ids\":[", &record == &reference.front() ? "" : ",",
                        (long long) record.pos, (long long) record.layer, record.device_rows ? "true" : "false");
            for (size_t index = 0; index < record.ids.size(); ++index) std::printf("%s%d", index ? "," : "", record.ids[index]);
            std::printf("],\"blob\":%zu,\"uploads\":[", record.uploads.front().second);
            for (size_t index = 0; index < record.uploads.size(); ++index) {
                std::printf("%s%d", index ? "," : "", record.uploads[index].first);
            }
            std::printf("]}");
        }
        std::printf("]");
    }
};
}  // namespace strata::program::parity
