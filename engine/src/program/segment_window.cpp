// CPU misses use the serving pool's window-invariant native arithmetic.
#include "strata/program/segment_window.hpp"
#include "model_startup.hpp"
#include "strata/program/adapt_decay.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace strata::program {
namespace {
void serve(void* user, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t layer) {
    auto& d = *static_cast<core::ExpertDispatch*>(user);
    d.layers = layer;
    core::expert_pool_dispatch_multi(d, x, ids, n, k, out, kernels::cpu::NativeArithmetic::WindowInvariant);
}
}  // namespace

struct SegmentWindow::DmaSource final : core::ExpertSource {
    static constexpr auto width = core::kCompiledGeometry.n_expert_used;
    LayerSegment& seg;
    core::ExpertDispatch& dispatch;
    core::Verifier& verifier;
    const core::GpuPlanSink sink;
    HandoffBuffer staging;
    DmaStats stats;
    const ExpertDma mode;
    std::vector<core::VerifyDmaTotals> timing;
    std::array<int32_t, width> experts;
    std::array<uint8_t*, width> blobs;
    int64_t current = -1;
    int count = 0;

    DmaSource(LayerSegment& segment, core::ExpertDispatch& owner, core::Verifier& engine, ExpertDma policy)
        : seg(segment), dispatch(owner), verifier(engine), sink(*owner.plan), mode(policy) {}

    void reject() {
        dispatch.failed = true;
        dispatch.fail = "window: incomplete expert DMA or invalid T=1 placement";
        dispatch.fail_layer = dispatch.layers;
    }

    bool gather(int64_t layer, int first, int groups) {
        std::array<int32_t, width> layers;
        std::fill_n(layers.begin(), groups, (int32_t) layer);
        const auto start = std::chrono::steady_clock::now();
        if (!seg.experts()->copy_blobs(layers.data(), experts.data() + first, blobs.data() + first, groups)) return false;
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start);
        stats.gather_ns += elapsed.count();
        if (!timing.empty()) timing[layer - seg.layer_begin()].gather_ns += elapsed.count();
        return true;
    }

    void begin_layer(int64_t layer, const int32_t* ids, int64_t entries) override {
        current = -1;
        count = 0;
        if (entries != width || layer < seg.layer_begin() || layer >= seg.layer_end() ||
            dispatch.plan->staging_cap < width) return reject();
        const auto bytes = kernels::cpu::expert_layout().blob_bytes(layer);
        for (int index = 0; index < width; ++index) {
            const auto expert = ids[index];
            if (expert < 0 || expert >= dispatch.n_expert) return reject();
            if (dispatch.host_res[layer * dispatch.n_expert + expert] >= 0) continue;
            experts[count] = expert;
            blobs[count] = reinterpret_cast<uint8_t*>(staging.host()) + count * bytes;
            ++count;
        }
        if (count && !pipelined(mode) && !gather(layer, 0, count)) return reject();
        current = layer;
    }

    bool pcie_layer(int64_t layer) const override { return layer == current && current >= 0; }
    bool pcie_pinned(int64_t layer, int64_t expert) const override {
        return pcie_layer(layer) && std::find(experts.begin(), experts.begin() + count, expert) != experts.begin() + count;
    }
    const uint8_t* blob(int64_t layer, int64_t expert) override {
        if (!pcie_layer(layer)) return nullptr;
        for (int index = 0; index < count; ++index) if (experts[index] == expert) return blobs[index];
        return nullptr;
    }

    static void publish(void* context) {
        auto& source = *static_cast<DmaSource*>(context);
        source.sink.publish(source.sink.ctx);
    }
    /// The DMA fetch contract written by the verifier plan: the PCIe group count is counts[2], every routed
    /// expert of the layer is either a VRAM group (counts[0]) or one of these PCIe groups at the full share,
    /// dst2 is staging (0) and ptr2[q] is staging + q * blob bytes.  validate_fetch checks one fetch against
    /// that contract and the host blobs staged by begin_layer; any difference still fails the dispatch.
    bool validate_fetch(const uint8_t* const* src, int groups, size_t bytes) const {
        const auto& plan = *dispatch.plan;
        if (current < 0 || groups != count || plan.counts[2] != groups ||
            plan.counts[0] + groups != width || plan.counts[1] != width ||
            bytes != kernels::cpu::expert_layout().blob_bytes(current)) return false;
        for (int index = 0; index < groups; ++index)
            if (src[index] != blobs[index] || plan.dst2[index] || plan.ptr2[index] != plan.staging + index * bytes)
                return false;
        return true;
    }
    static void fetch(void* context, const uint8_t* const* src, int groups, size_t bytes) {
        auto& source = *static_cast<DmaSource*>(context);
        const bool valid = source.validate_fetch(src, groups, bytes);
        if (pipelined(source.mode)) {
            if (!valid) return source.reject();
            const bool query = source.mode == ExpertDma::PipelinedQuery;
            for (int slot = 0; slot < groups; ++slot) {
                if (!source.gather(source.current, slot, 1) ||
                    !source.verifier.stage_segment_expert(slot, src[slot], bytes, query))
                    return source.reject();
            }
            source.sink.publish(source.sink.ctx);
            source.sink.fetch(source.sink.ctx, src, 0, bytes);
        } else if (valid && source.mode == ExpertDma::Coalesced && groups > 1)
            source.sink.fetch(source.sink.ctx, src, 1, groups * bytes);
        else
            source.sink.fetch(source.sink.ctx, src, groups, bytes);
        if (!valid) return source.reject();
        source.stats.uploads[source.current - source.seg.layer_begin()] += groups;
        source.stats.bytes += groups * bytes;
    }
};

SegmentWindow::SegmentWindow() = default;
SegmentWindow::~SegmentWindow() {
    if (adaptive_ && cursor_.updating()) {
        std::string ignored;
        resolve_swaps(false, ignored);
    }
}

bool SegmentWindow::init(LayerSegment& seg, kernels::cpu::ExpertPool& pool, int64_t pos, std::string& err,
                         const HandoffBuffer* native_input, const core::ExpertCache* cache, int64_t refills) {
    if (table_ || !seg.is_open() || !seg.experts() || pos < 0 || pos >= seg.session().max_cells || (!cache && refills) ||
        (native_input && (!seg.layer_begin() || !native_input->valid() || native_input->rows() < seg.handoff().rows() ||
                          native_input->floats_per_row() != seg.handoff().floats_per_row()))) {
        err = "window: invalid segment, starting position or native handoff";
        return false;
    }
    const auto& g = seg.geometry();
    int device;
    if (cudaGetDevice(&device) != cudaSuccess) { err = "window: no current device"; return false; }
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
    // Standalone probes have no generate.cpp startup owner. The shared model startup
    // initializes the provider with the same policy/defaults as generate.cpp, keeps the
    // provider alive through graph destruction and never changes process-wide defaults.
    providers_ = std::make_unique<cuda_provider::DeviceProviders>();
    if (!startup::initialize_standalone_providers(*providers_, device, err)) {
        err = "window: " + err;
        return false;
    }
    ver_.bind_providers(*providers_);
#endif
    core::VerifyHits hits;
    residency_.assign(g.n_layers * g.n_expert, core::kNotResident);
    if (cache) {
        int64_t mapped = 0;
        for (auto layer = seg.layer_begin(); layer < seg.layer_end(); ++layer) {
            for (int64_t expert = 0; expert < g.n_expert; ++expert) {
                const auto slot = cache->slot_of(layer, expert);
                if (slot < 0) continue;
                residency_[layer * g.n_expert + expert] = slot;
                ++mapped;
            }
        }
        if (!cache->valid() || !mapped || mapped != cache->slots() || refills < 0 || refills > mapped ||
            mapped + refills != cache->fills()) {
            err = "window: expected a fully populated static cache for this segment";
            return false;
        }
        hits.cache_base = cache->device_slot(0);
        hits.slot_off = cache->slot_offsets();
        hits.n_slots = cache->slots();
    }
    const auto bytes = residency_.size() * sizeof(int32_t);
    table_ = std::make_unique<core::DeviceArena>(bytes, device);
    if ((cache ? cudaMemcpy(table_->base(), residency_.data(), bytes, cudaMemcpyHostToDevice)
               : cudaMemset(table_->base(), 0xff, bytes)) != cudaSuccess) {
        err = "window: cannot initialize expert map";
        return false;
    }
    hits.d_res = static_cast<const int32_t*>(table_->base());
    hits.h_res = residency_.data();
    hits.blob = kernels::cpu::expert_layout().max_blob;
    const auto& input = native_input ? *native_input : seg.handoff();
    ver_.set_stage(seg.layer_begin(), seg.layer_end(), seg.layer_begin() ? input.device() : nullptr,
                   seg.output_head() ? nullptr : seg.handoff().device());
    ver_.set_no_pcie_share(true);
    ver_.set_segment_commit();
    dispatch_.pool = &pool;
    dispatch_.src = seg.experts();
    dispatch_.n_expert = g.n_expert;
    dispatch_.host_res = hits.h_res;
    dispatch_.cache_base = hits.cache_base;
    dispatch_.cache_slot_off = hits.slot_off;
    dispatch_.cache_blob = hits.blob;
    dispatch_.plan = ver_.plan_sink();
    const int capacity = std::max(2, (int) seg.handoff().rows());  // init requires at least two scratch rows
    if (!ver_.init(seg.weights(), g, seg.session(), hits, seg.output_head(), capacity, err)) return false;
    seg_ = &seg;
    native_input_ = native_input;
    cursor_ = WindowCursor(pos);
    return true;
}

bool SegmentWindow::enable_expert_dma(std::string& err, ExpertDma mode, bool measure) {
    const auto& layout = kernels::cpu::expert_layout();
    auto* plan = dispatch_.plan;
    if (!seg_ || !cursor_.idle() || adaptive_ || next_ || native_input_ || dma_ || dispatch_.experts ||
        dispatch_.fetch_admit || (seg_->expert_storage().resident_bytes && !dispatch_.cache_base) ||
        !plan || !plan->publish || !plan->fetch ||
        plan->staging_cap < DmaSource::width || seg_->geometry().n_expert_used != DmaSource::width ||
        !layout.native || layout.max_blob % sizeof(float)) {
        err = "window: expert DMA needs a fresh standalone native segment and static slots for a RAM complement";
        return false;
    }
#if defined(STRATA_HAVE_Q4S)
    if (layout.sk) { err = "window: DMA requires layer-sized experts"; return false; }
#endif
    auto source = std::make_unique<DmaSource>(*seg_, dispatch_, ver_, mode);
    if (!source->staging.allocate(layout.max_blob / sizeof(float), DmaSource::width, err)) return false;
    source->stats.pinned = source->staging.bytes();
    source->stats.uploads.resize(seg_->layer_end() - seg_->layer_begin());
    if (measure) {
        if (!ver_.enable_segment_dma_timing(err)) return false;
        source->timing.resize(source->stats.uploads.size());
    }
    ver_.set_always_publish(true);
    ver_.set_no_pcie_share(false);
    ver_.set_pcie_mode(0);
    dispatch_.pcie_num = core::kPcieShareFull;
    dispatch_.src = source.get();
    plan->ctx = source.get();
    plan->publish = pipelined(mode) ? nullptr : DmaSource::publish;
    plan->fetch = DmaSource::fetch;
    dma_ = std::move(source);
    return true;
}

const SegmentWindow::DmaStats* SegmentWindow::expert_dma() const { return dma_ ? &dma_->stats : nullptr; }

void SegmentWindow::reset_verify_layer_timers() {
    ver_.reset_verify_layer_timers();
    if (dma_) std::fill(dma_->timing.begin(), dma_->timing.end(), core::VerifyDmaTotals{});
}

std::span<const core::VerifyDmaTotals> SegmentWindow::verify_dma_totals() const {
    if (!dma_) return {};
    return dma_->timing;
}

bool SegmentWindow::check_dispatch(int64_t windows, std::string& err) const {
    // Probe assertion over a completed run, not a production invariant: the production window only detects
    // dispatch_.failed in verify().  The checks below pin the counts, no tail skip/refusal, DMA uploads and the
    // full PCIe share.
    if (!seg_ || !idle() || windows < 0) {
        err = "window: dispatch check requires a completed run";
        return false;
    }
    const auto& counts = dispatch_;
    const auto layers = seg_->layer_end() - seg_->layer_begin();
    if (counts.experts != windows * layers * seg_->geometry().n_expert_used ||
        counts.cache_hits + counts.pcie_experts + counts.multi_entries != counts.experts ||
        counts.multi_entries != counts.cache_refused || counts.multi_entries != counts.multi_misses ||
        counts.offload_entries != counts.pcie_experts || counts.tail_skipped || counts.fetch_admit || counts.fetch_admitted ||
        (!counts.cache_base && counts.cache_hits) || (dma_ ? (counts.pcie_num != core::kPcieShareFull || counts.multi_entries) :
        (counts.pcie_num || counts.pcie_experts))) {
        err = "inconsistent window dispatch";
        return false;
    }
    if (dma_ && std::accumulate(dma_->stats.uploads.begin(), dma_->stats.uploads.end(), int64_t{0}) != counts.pcie_experts) {
        err = "window: DMA groups disagree with dispatch";
        return false;
    }
    return true;
}

bool SegmentWindow::enable_swaps(core::ExpertCache& cache, std::string& err) {
#if defined(STRATA_HAVE_Q4S)
    if (kernels::cpu::expert_layout().sk) { err = "window: swaps require layer-sized experts"; return false; }
#endif
    if (!seg_ || !cursor_.idle() || adaptive_ || next_ || native_input_ || !cache.valid() || cache.sealed() ||
        cache.device_slot(0) != dispatch_.cache_base || seg_->expert_storage().resident_bytes ||
        !dispatch_.plan || dispatch_.pcie_num != (dma_ ? core::kPcieShareFull : 0) || dispatch_.fetch_admit || dispatch_.experts) {
        err = "window: swaps need a fresh standalone cache with file-backed misses";
        return false;
    }
    adaptive_ = &cache;
    // Only the heat table is window/service request state. The cache slots belong to the caller
    // and keep their contents (and replacements) across requests; clear_heat() never refills them.
    dispatch_.usage.assign(residency_.size(), 0.0f);
    pending_.reserve(seg_->layer_end() - seg_->layer_begin());
    return true;
}

void SegmentWindow::clear_heat() {
    if (!cursor_.idle() || !prewindow_usage_.empty())
        throw std::logic_error("window: clear_heat requires an idle window with no pending verify");
    if (!dispatch_.usage.empty()) std::fill(dispatch_.usage.begin(), dispatch_.usage.end(), 0.0f);
}

bool SegmentWindow::plan_swaps(std::span<const float> usage, std::span<const int32_t> residency, SegmentRange range,
                               int64_t experts, int limit, bool multi, std::vector<Swap>& batch) {
    batch.clear();
    if (experts <= 0 || experts > core::kCompiledGeometry.n_expert || limit <= 0 ||
        range.begin < 0 || range.end <= range.begin || range.end > core::kCompiledGeometry.n_layers ||
        usage.size() != residency.size() || usage.size() < size_t(range.end * experts)) return false;
    std::array<int32_t, core::kCompiledGeometry.n_expert> hot, cold;
    for (int32_t layer = int32_t(range.begin); layer < range.end; ++layer) {
        const auto* heat = usage.data() + layer * experts;
        const auto* slots = residency.data() + layer * experts;
        int candidates = 0, victims = 0;
        for (int32_t expert = 0; expert < experts; ++expert) {
            if (slots[expert] >= 0) cold[victims++] = expert;
            else if (heat[expert] >= 2.0f) hot[candidates++] = expert;
        }
        const auto pairs = std::min({candidates, victims, multi ? limit : 1});
        if (!pairs) continue;
        std::partial_sort(hot.begin(), hot.begin() + pairs, hot.begin() + candidates, [heat](int left, int right) {
            return heat[left] != heat[right] ? heat[left] > heat[right] : left < right;
        });
        std::partial_sort(cold.begin(), cold.begin() + pairs, cold.begin() + victims, [heat](int left, int right) {
            return heat[left] != heat[right] ? heat[left] < heat[right] : left < right;
        });
        for (int rank = 0; rank < pairs; ++rank) {
            const auto incoming = hot[rank], outgoing = cold[rank];
            if (!core::async_promo::beats_victim(heat[incoming], 1, heat[outgoing], 1, 1.5f, 1.0f)) break;
            batch.push_back({heat[incoming] - heat[outgoing], layer, incoming, layer, outgoing, slots[outgoing]});
        }
    }
    const auto take = std::min(batch.size(), size_t(limit));
    std::partial_sort(batch.begin(), batch.begin() + take, batch.end(), [](const Swap& left, const Swap& right) {
        if (left.gain != right.gain) return left.gain > right.gain;
        if (left.layer != right.layer) return left.layer < right.layer;
        return left.in_e < right.in_e;
    });
    batch.resize(take);
    return true;
}

size_t SegmentWindow::swap_map_bytes() const {
    return pending_.empty() ? 0 : (seg_->layer_end() - seg_->layer_begin()) * dispatch_.n_expert * sizeof(int32_t);
}

bool SegmentWindow::queue_swaps(int limit, std::string& err, bool multi) {
    if (!adaptive_ || limit <= 0 || limit > adaptive_->slots()) {
        err = "window: invalid swap budget or cache";
        return false;
    }
    return cursor_.begin_update([&] {
        if (!plan_swaps(dispatch_.usage, residency_, {seg_->layer_begin(), seg_->layer_end()},
                        dispatch_.n_expert, limit, multi, pending_)) {
            err = "window: incompatible swap plan geometry";
            return false;
        }
        for (const auto& swap : pending_) {
            const auto bytes = kernels::cpu::expert_layout().blob_bytes(swap.layer);
            if (bytes > adaptive_->slot_capacity(swap.slot) || adaptive_->slot_of(swap.layer, swap.out_e) != swap.slot ||
                adaptive_->slot_of(swap.layer, swap.in_e) != core::kNotResident) {
                err = "window: incompatible replacement slot";
                adaptive_->sync_queued(err);
                return false;
            }
            const auto* blob = seg_->experts()->blob_stable(swap.layer, swap.in_e);
            if (!adaptive_->fill_slot_queued(swap.slot, blob, err, bytes)) {
                adaptive_->sync_queued(err);
                return false;
            }
            seg_->experts()->note_async_read(blob, nullptr);
        }
        return true;
    }, err);
}

bool SegmentWindow::resolve_swaps(bool publish, std::string& err, uint64_t* wait_ns) {
    return cursor_.finish_update([&] {
        if (!pending_.empty()) {
            using Clock = std::chrono::steady_clock;
            const auto start = wait_ns ? Clock::now() : Clock::time_point{};
            if (!adaptive_->sync_queued(err)) return false;
            if (wait_ns) *wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        }
        for (const auto& swap : pending_) {
            if (!publish) {
                const auto bytes = kernels::cpu::expert_layout().blob_bytes(swap.layer);
                const auto* blob = seg_->experts()->blob(swap.layer, swap.out_e);
                if (!adaptive_->fill_slot_blocking(swap.slot, blob, err, bytes)) return false;
                continue;
            }
            adaptive_->replace(swap.layer, swap.out_e, swap.in_e);
            auto* slots = residency_.data() + swap.layer * dispatch_.n_expert;
            slots[swap.out_e] = core::kNotResident;
            slots[swap.in_e] = swap.slot;
        }
        if (publish) {
            const auto begin = seg_->layer_begin() * dispatch_.n_expert;
            const auto end = seg_->layer_end() * dispatch_.n_expert;
            if (!pending_.empty() && cudaMemcpy(static_cast<int32_t*>(table_->base()) + begin, residency_.data() + begin,
                                                swap_map_bytes(), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "window: cannot publish expert replacements";
                return false;
            }
            for (auto index = begin; index < end; ++index) dispatch_.usage[index] *= kAdaptDecayDefault;
        }
        if (!pending_.empty() && !adaptive_->sync_queued(err)) return false;
        pending_.clear();
        return true;
    }, err);
}

bool SegmentWindow::check_residency(std::span<const int32_t> expected, std::string& err) const {
    if (!table_ || !idle() || !std::equal(expected.begin(), expected.end(), residency_.begin(), residency_.end())) {
        err = "window: unexpected host residency";
        return false;
    }
    std::vector<int32_t> actual(residency_.size());
    if (cudaMemcpy(actual.data(), table_->base(), expected.size_bytes(), cudaMemcpyDeviceToHost) != cudaSuccess ||
        actual != residency_) {
        err = "window: unexpected device residency";
        return false;
    }
    return true;
}

bool SegmentWindow::chain(SegmentWindow& tail, std::string& err) {
    if (!seg_ || !tail.seg_ || adaptive_ || tail.adaptive_ || dma_ || tail.dma_ || next_ || seg_->layer_begin() || !tail.seg_->output_head() ||
        seg_->layer_end() != tail.seg_->layer_begin() || tail.native_input_ != &seg_->handoff() ||
        seg_->handoff().rows() != tail.seg_->handoff().rows() || seg_->session().max_cells != tail.seg_->session().max_cells ||
        position() != tail.position() || !cursor_.idle()) {
        err = "window: incompatible native chain";
        return false;
    }
    next_ = &tail;
    ver_.set_next(&tail.ver_, &tail.dispatch_);
    return true;
}

bool SegmentWindow::resume(int64_t pos, std::string& err) {
    if (!seg_ || adaptive_ || !cursor_.idle() || pos < 0 || pos >= seg_->session().max_cells) {
        err = "window: cannot resume at this position";
        return false;
    }
    cursor_ = WindowCursor(pos);
    return true;
}

bool SegmentWindow::restart(int64_t pos, std::string& err) {
    if (!seg_ || !cursor_.idle() || !pending_.empty() || !prewindow_usage_.empty() || pos < 0 ||
        pos >= seg_->session().max_cells) {
        err = "window: cannot restart at this position";
        return false;
    }
    cursor_ = WindowCursor(pos);
    return true;
}

bool SegmentWindow::cancel(const core::ConversationCheckpoint& prefix, std::string& err) {
    if (!seg_ || next_ || native_input_ || !cursor_.pending() || !pending_.empty() ||
        (adaptive_ && prewindow_usage_.size() != dispatch_.usage.size()) ||
        position() != (int64_t) prefix.ids.size()) {
        err = "window: cancellation needs a pending standalone window and its base checkpoint";
        return false;
    }
    if (!cursor_.cancel([&] {
        return core::conversation_checkpoint_restore(prefix, seg_->session(), seg_->geometry(), err);
    }, err)) return false;
    if (adaptive_) {
        // A cancelled verify window did not commit its routes: leave the heat table exactly as
        // the committed prefix left it, so both peers plan the next swap round from the same heat.
        dispatch_.usage = std::move(prewindow_usage_);
        prewindow_usage_.clear();
    }
    return true;
}

bool SegmentWindow::verify(int64_t pos, std::span<const int32_t> tokens, std::span<const float> input,
                           std::span<int32_t> predictions, std::string& err) {
    if (!seg_ || native_input_ || !seg_->is_open() || ((adaptive_ || dma_) && tokens.size() != 1) ||
        tokens.size() > (size_t) seg_->handoff().rows() ||
        input.size() != (seg_->layer_begin() ? tokens.size() * seg_->handoff().floats_per_row() : 0) ||
        ((next_ || seg_->output_head()) && predictions.size() != tokens.size()) ||
        std::any_of(tokens.begin(), tokens.end(), [&](int32_t id) { return id < 0 || id >= seg_->geometry().n_vocab; })) {
        err = "window: invalid input, prediction buffer or stage";
        return false;
    }
    return cursor_.verify(pos, tokens.size(), seg_->handoff().rows(), seg_->session().max_cells, [&] {
        if (adaptive_) prewindow_usage_ = dispatch_.usage;
        if (!input.empty()) std::memmove(seg_->handoff().host(), input.data(), input.size_bytes());
        if (!ver_.run((int) tokens.size(), tokens.data(), pos, serve, &dispatch_, predictions.data(), err)) return false;
        const auto& steps = ver_.segment_dma_steps();
        for (size_t index = 0; index < steps.size(); ++index) {
            const auto* successor = index + 1 < steps.size() ? &steps[index + 1] : nullptr;
            if (!dma_->timing[index].add(steps[index], successor)) {
                err = "window: inconsistent expert DMA timestamps";
                return false;
            }
        }
        if (ver_.nonfinite_row() >= 0) { err = "window: non-finite logits"; return false; }
        if (!ver_.commit_deferred()) { err = "window: unexpected self-commit"; return false; }
        if (dispatch_.failed || (next_ && next_->dispatch_.failed)) {
            const auto& d = dispatch_.failed ? dispatch_ : next_->dispatch_;
            err = d.fail ? d.fail : "window: CPU expert failed";
            return false;
        }
        return true;
    }, err);
}

std::span<const float> SegmentWindow::output() const {
    if (!cursor_.pending() || next_ || seg_->output_head()) return {};
    const auto& hand = seg_->handoff();
    return {hand.host(), (size_t) cursor_.rows() * hand.floats_per_row()};
}

bool SegmentWindow::copy_logits(int row, std::span<float> dst) const {
    return row >= 0 && row < cursor_.rows() && (next_ || seg_->output_head()) &&
           dst.size() == (size_t) ver_.vocab() && ver_.copy_logits(row, dst.data());
}

bool SegmentWindow::commit(int64_t pos, int keep, std::string& err) {
    const bool ok = cursor_.commit(pos, keep, [&] { return ver_.commit(keep, err) && ver_.wait_commit(err); }, err);
    if (ok && adaptive_) prewindow_usage_.clear();
    return ok;
}
}  // namespace strata::program
