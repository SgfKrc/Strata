// CPU misses use the serving pool's window-invariant native arithmetic.
#include "strata/program/segment_window.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
#include "../backends/cuda/runtime.hpp"
#include "strata/core/nv_defaults.hpp"
#endif

#include <algorithm>
#include <cstring>

namespace strata::program {
namespace {
void serve(void* user, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t layer) {
    auto& d = *static_cast<core::ExpertDispatch*>(user);
    d.layers = layer;
    core::expert_pool_dispatch_multi(d, x, ids, n, k, out, kernels::cpu::NativeArithmetic::WindowInvariant);
}
}  // namespace

SegmentWindow::SegmentWindow() = default;
SegmentWindow::~SegmentWindow() = default;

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
    // Standalone probes have no generate.cpp startup owner. Keep the provider
    // alive through graph destruction and never change process-wide defaults.
    int count = 0;
    cudaDeviceProp card{};
    if (cudaGetDeviceCount(&count) != cudaSuccess || cudaGetDeviceProperties(&card, device) != cudaSuccess) {
        err = "window: cannot query CUDA devices";
        return false;
    }
    const auto start = cuda_provider::read_startup();
    const auto defaults = count == 1 ? core::nv_default_env(card.major, card.minor, qwen_defaults_026(),
        card.totalGlobalMem, CUDART_VERSION, core::sm75_tensor_core_card(card.name), card.multiProcessorCount)
        : cuda_provider::DefaultsTable{};
    providers_ = std::make_unique<cuda_provider::DeviceProviders>();
    if (!providers_->initialize(count, count == 1, start, cuda_provider::read_expert_defaults(start, defaults), CUDART_VERSION)) {
        err = "window: CUDA provider initialization failed";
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

bool SegmentWindow::chain(SegmentWindow& tail, std::string& err) {
    if (!seg_ || !tail.seg_ || next_ || seg_->layer_begin() || !tail.seg_->output_head() ||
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
    if (!seg_ || !cursor_.idle() || pos < 0 || pos >= seg_->session().max_cells) {
        err = "window: cannot resume at this position";
        return false;
    }
    cursor_ = WindowCursor(pos);
    return true;
}

bool SegmentWindow::cancel(const core::ConversationCheckpoint& prefix, std::string& err) {
    if (!seg_ || next_ || native_input_ || !cursor_.pending() || position() != (int64_t) prefix.ids.size()) {
        err = "window: cancellation needs a pending standalone window and its base checkpoint";
        return false;
    }
    return cursor_.cancel([&] {
        return core::conversation_checkpoint_restore(prefix, seg_->session(), seg_->geometry(), err);
    }, err);
}

bool SegmentWindow::verify(int64_t pos, std::span<const int32_t> tokens, std::span<const float> input,
                           std::span<int32_t> predictions, std::string& err) {
    if (!seg_ || native_input_ || !seg_->is_open() || tokens.size() > (size_t) seg_->handoff().rows() ||
        input.size() != (seg_->layer_begin() ? tokens.size() * seg_->handoff().floats_per_row() : 0) ||
        ((next_ || seg_->output_head()) && predictions.size() != tokens.size()) ||
        std::any_of(tokens.begin(), tokens.end(), [&](int32_t id) { return id < 0 || id >= seg_->geometry().n_vocab; })) {
        err = "window: invalid input, prediction buffer or stage";
        return false;
    }
    return cursor_.verify(pos, tokens.size(), seg_->handoff().rows(), seg_->session().max_cells, [&] {
        if (!input.empty()) std::memmove(seg_->handoff().host(), input.data(), input.size_bytes());
        if (!ver_.run((int) tokens.size(), tokens.data(), pos, serve, &dispatch_, predictions.data(), err)) return false;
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
    return cursor_.commit(pos, keep, [&] { return ver_.commit(keep, err) && ver_.wait_commit(err); }, err);
}
}  // namespace strata::program
