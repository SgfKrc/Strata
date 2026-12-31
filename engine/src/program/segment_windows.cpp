// P1.3: compare a native chain and a copy between independent stages with a
// whole-model T=1 replay. Keep only the reference prefixes on the host.
#include "segment_probe.hpp"
#include "segment_layer_major.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/program/segment_window.hpp"
#include "strata/prefill/prefill.hpp"

#include <cstdio>
#include <stdexcept>

namespace strata::program::parity {
namespace {
constexpr int width = kernels::kVerifyNarrowT;
constexpr int replay_steps = 32;
using Tokens = std::vector<int32_t>;

struct Stage {
    LayerSegment seg;
    StaticExperts experts;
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

struct DecodeSide {
    CacheStats prompt;
    int64_t gpu = 0, cpu = 0;
    double pool_ms = 0;

    bool finish(Stage& stage, int64_t count, std::string& err) {
        const auto& dispatch = stage.window.dispatch();
        const auto layers = stage.seg.layer_end() - stage.seg.layer_begin();
        gpu = dispatch.cache_hits;
        cpu = dispatch.multi_entries;
        pool_ms = dispatch.ms_run;
        if (dispatch.experts != count * layers * stage.seg.geometry().n_expert_used || gpu + cpu != dispatch.experts ||
            cpu != dispatch.cache_refused || cpu != dispatch.multi_misses || dispatch.offload_entries ||
            dispatch.pcie_experts || dispatch.tail_skipped || dispatch.fetch_admitted || (!stage.cache() && gpu))
            return fail(err, "inconsistent static window dispatch");
        if (!stage.cache()) return true;
        if (stage.cache()->fills() != prompt.fills) return fail(err, "static slots refilled during replay");
        return stage.experts.verify(stage.seg, err);
    }

    void report(const char* role) const {
        std::printf(",\"%s\":{\"slots\":%lld,\"fills\":%lld,\"fill_bytes\":%llu,\"fill_ns\":%llu,"
                    "\"resident\":%lld,\"streamed\":%lld,\"gpu\":%lld,\"cpu\":%lld,\"pool_ms\":%.6f}",
                    role, (long long) prompt.slots, (long long) prompt.fills, (unsigned long long) prompt.fill_bytes,
                    (unsigned long long) prompt.fill_ns, (long long) prompt.hits, (long long) prompt.misses,
                    (long long) gpu, (long long) cpu, pool_ms);
    }
};

struct DecodeRun {
    const Ranking& ranked;
    int64_t slots;
    const Tokens* replay = nullptr;
    DecodeSide head, tail;
    Tokens greedy;
    uint64_t prefill_ns = 0;
    std::vector<uint64_t> window_ns;
    int first_state = -1, first_logits = -1;
    std::string difference;
    double max_abs = 0;

    bool observe(Path path, Reference& ref, Result&& got, int index, std::string& err) {
        greedy.push_back((int32_t) got.greedy);
        if (!slots) {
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
        head.report(split ? "head" : "model");
        if (split) tail.report("tail");
        std::printf("}");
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
    if (n > 1) {
        LayerCheck::Trace trace;
        prefill::Prefill first, second;
        first.set_stage(0, head.seg.layer_end(), split ? &second : nullptr);
        if (split) second.set_stage(cut, -1, nullptr);
        auto init = [&](prefill::Prefill& prefill, Stage& stage) {
            auto& seg = stage.seg;
            return prefill.init(seg.weights(), seg.geometry(), seg.session(), seg.experts(), stage.cache(),
                                stage.cache() ? stage.experts.residency.data() : nullptr, chunk, seg.stream(), err);
        };
        if (rows) {
            first.observe_before_layer = cut;
            first.on_layer_rows = record(rows->boundary);
            first.on_chunk = record(rows->output);
            if (layer) first.on_lm_layer = [&](auto&& record) { trace.push_back(std::move(record)); };
            else first.force_chunk(chunk, n - 1 <= chunk, false);
        }
        if (!init(first, head) || (split && !init(second, tail))) return false;
        const auto start = decode ? Clock::now() : Clock::time_point{};
        if (!first.run(prompt.data(), n - 1, 0, err)) return false;
        if (decode) {
            if (cudaDeviceSynchronize() != cudaSuccess) return fail(err, "window prefill sync failed");
            decode->prefill_ns = elapsed_ns(start);
            auto collect = [&](const prefill::PrefillStats& stats, CacheStats& dest) {
                dest.hits = stats.experts_resident;
                dest.misses = stats.experts_streamed;
                return stats.tokens == n - 1 && stats.chunk_major_rows == n - 1 && !stats.experts_cpu &&
                       stats.chunks == (n - 2) / chunk + 1 && (decode->slots || !dest.hits);
            };
            if (!collect(first.stats(), decode->head.prompt) || (split && !collect(second.stats(), decode->tail.prompt)))
                return fail(err, "unexpected window prefill placement");
        }
        if (layer) {
            const auto& stats = first.stats();
            if (stats.tokens != n - 1 || stats.chunk_major_rows || stats.experts_cpu || stats.experts_resident || stats.experts_dma)
                return fail(err, "unexpected reference prefill path");
            if (!layer->check(trace, false, n - 1, stats.experts_streamed, err) ||
                !capture(head.seg, {prompt.begin(), prompt.end() - 1}, *rows, err)) return false;
        }
    }
    if (!head.window.init(head.seg, pool, n - 1, err, nullptr, head.cache())) return false;
    if (split && !tail.window.init(tail.seg, pool, n - 1, err, external ? nullptr : &head.seg.handoff(), tail.cache())) return false;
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
                   const Ranking& ranked, int64_t slots) {
    if (slots) {
        if (prompt.size() + replay_steps - 1 > (size_t) base.max_context) throw std::invalid_argument("static replay exceeds context");
        Reference ref;
        DecodeRun control{ranked, 0}, whole{ranked, slots * 2, &control.greedy};
        DecodeRun native{ranked, slots, &control.greedy}, cached{ranked, slots, &control.greedy};
        auto execute = [&](Path path, DecodeRun& sample, const char* name) {
            int trials = 0;
            std::string err;
            if (!run(base, cut, prompt, path, ref, trials, err, 512, nullptr, nullptr, &sample))
                throw std::runtime_error(std::string(name) + ": " + err);
        };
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
        auto predictions = [](const char* name, const Tokens& ids) {
            std::printf(",\"%s\":[", name);
            for (size_t index = 0; index < ids.size(); ++index) std::printf("%s%d", index ? "," : "", ids[index]);
            std::printf("]");
        };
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
