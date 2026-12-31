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
using Tokens = std::vector<int32_t>;

struct Stage {
    LayerSegment seg;
    SegmentWindow window;
    core::ConversationCheckpoint prefix;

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

bool run(const SegmentOptions& base, int64_t cut, const std::vector<int64_t>& prompt,
         Path path, Reference& ref, int& trials, std::string& err, int64_t chunk = 512, Result* rows = nullptr,
         LayerCheck* layer = nullptr) {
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
    if (n > 1) {
        LayerCheck::Trace trace;
        prefill::Prefill first, second;
        first.set_stage(0, head.seg.layer_end(), split ? &second : nullptr);
        if (split) second.set_stage(cut, -1, nullptr);
        auto init = [&](prefill::Prefill& p, LayerSegment& s) {
            return p.init(s.weights(), s.geometry(), s.session(), s.experts(), nullptr, nullptr, chunk, s.stream(), err);
        };
        if (rows) {
            first.observe_before_layer = cut;
            first.on_layer_rows = record(rows->boundary);
            first.on_chunk = record(rows->output);
            if (layer) first.on_lm_layer = [&](auto&& record) { trace.push_back(std::move(record)); };
            else first.force_chunk(chunk, n - 1 <= chunk, false);
        }
        if (!init(first, head.seg) || (split && !init(second, tail.seg)) ||
            !first.run(prompt.data(), n - 1, 0, err)) return false;
        if (layer) {
            const auto& stats = first.stats();
            if (stats.tokens != n - 1 || stats.chunk_major_rows || stats.experts_cpu || stats.experts_resident || stats.experts_dma)
                return fail(err, "unexpected reference prefill path");
            if (!layer->check(trace, Path::External, n - 1, stats.experts_streamed, err) ||
                !capture(head.seg, {prompt.begin(), prompt.end() - 1}, *rows, err)) return false;
        }
    }
    if (!head.window.init(head.seg, pool, n - 1, err)) return false;
    if (split && !tail.window.init(tail.seg, pool, n - 1, err, external ? nullptr : &head.seg.handoff())) return false;
    if (path == Path::Native && !head.window.chain(tail.window, err)) return false;
    auto& projection = external ? tail.window : head.window;
    std::vector<int64_t> history(prompt.begin(), prompt.end() - 1);
    auto step = [&](const Tokens& tokens, int keep, int index) {
        const int64_t pos = (int64_t) history.size();
        Tokens pred(tokens.size(), -1);
        std::string rejected;
        if (!head.window.verify(pos, tokens, {}, pred, err)) return false;
        if (head.window.verify(pos, tokens, {}, pred, rejected)) return fail(err, "overwrote pending window");
        if (external) {
            const auto hand = head.window.output();
            if (hand.empty() || tail.window.verify(pos, tokens, hand.subspan(1), pred, rejected))
                return fail(err, "missing output or accepted truncated handoff");
            if (!tail.window.verify(pos, tokens, hand, pred, err)) return false;
        }
        if (greedy_keep(tokens, pred) != keep) return fail(err, "unexpected acceptance length");
        Result got(0, 1, 1, false);
        got.logits.resize(g.n_vocab);
        if (!projection.copy_logits(keep - 1, got.logits) || !got.predict(err) || got.greedy != pred[keep - 1])
            return fail(err, "invalid greedy projection");
        if (head.window.commit(pos, 0, rejected)) return fail(err, "zero-row commit accepted");
        if (external && !tail.window.commit(pos, keep, err)) return false;
        if (!head.window.commit(pos, keep, err)) return false;
        if (!head.window.output().empty() || head.window.commit(pos, keep, rejected))
            return fail(err, "stale output or decision");
        history.insert(history.end(), tokens.begin(), tokens.begin() + keep);
        if (head.window.position() != (int64_t) history.size() || (external && tail.window.position() != head.window.position()))
            return fail(err, "wrong committed position");
        if (!capture(head.seg, history, got, err) || (split && !capture(tail.seg, history, got, err))) return false;
        if (split) return compare_prediction(ref.at(index), got, err);
        ref.push_back(std::move(got));
        return true;
    };
    if (!step({(int32_t) prompt.back()}, 1, 0)) return false;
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

void check_windows(const SegmentOptions& base, int64_t cut, const std::vector<int64_t>& prompt) {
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
