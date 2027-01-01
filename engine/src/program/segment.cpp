// src/program/segment.cpp - K-Strata P1.1: one layer range as its own object.
//
// The pieces are the ones generate.cpp's layer split uses (trimmed WeightTable, NativeDense, NativeHead, the
// range-carved SessionState), called for exactly one range: no other stage object exists in this process and
// no next_ pointer is taken.  open()/close() balance every allocation, including the raw arena and the
// SessionState's QSA array that the serving path leaves to process exit.
#include "strata/program/segment.hpp"
#include "model_startup.hpp"

#include "strata/artifact/gguf_split.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/session.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/weights.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_family.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <utility>

namespace strata::program {
namespace core = strata::core;

HandoffBuffer::~HandoffBuffer() { close(); }

bool HandoffBuffer::allocate(int64_t floats_per_row, int64_t rows, std::string& err) {
    if (host_ != nullptr) {
        err = "handoff: already allocated";
        return false;
    }
    if (floats_per_row <= 0 || rows <= 0) {
        err = "handoff: the buffer size must be positive";
        return false;
    }
    if ((uint64_t) rows > UINT64_MAX / (uint64_t) floats_per_row) {
        err = "handoff: the buffer size overflows";
        return false;
    }
    const uint64_t n = (uint64_t) rows * (uint64_t) floats_per_row;
    if (n > UINT64_MAX / sizeof(float)) {
        err = "handoff: the buffer size overflows";
        return false;
    }
    float* h = nullptr;
    if (core::host_alloc_guarded((void**) &h, (size_t) (n * sizeof(float)),
                                 cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        err = "handoff: cudaHostAlloc failed for " + std::to_string((unsigned long long) (n * sizeof(float))) + " bytes";
        return false;
    }
    float* d = nullptr;
    if (cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess) {
        cudaGetLastError();
        core::host_free_guarded(h);
        err = "handoff: cudaHostGetDevicePointer failed";
        return false;
    }
    std::memset(h, 0, (size_t) (n * sizeof(float)));
    host_ = h;
    device_ = d;
    rows_ = rows;
    floats_per_row_ = floats_per_row;
    return true;
}

void HandoffBuffer::close() {
    if (host_ != nullptr) {
        core::host_free_guarded(host_);
        host_ = nullptr;
    }
    device_ = nullptr;
    rows_ = 0;
    floats_per_row_ = 0;
}

// FileExpertSource needs the model-wide index to resolve shard offsets. Restrict both
// reads and the optional host complement to this segment's original layer range.
// The forwarders below intentionally cover only what the segment paths use (pinned/blob/
// blob_stable/transient/copy_blob/copy_blobs/warm/reads/cached_share); this wrapper is not a
// general ExpertSource for Q4S, PCIe, prefetch or cold-read paths. Extend the forwarders before
// routing those paths through a segment.
class SegmentExperts final : public core::ExpertSource {
public:
    explicit SegmentExperts(SegmentRange range) : range_(range) {}

    bool open(const SegmentOptions& opts, const core::ModelGeometry& g, std::string& err) {
        files_.set_gguf(opts.native_dense_gguf);
        if (!files_.open(opts.pack, g.n_layers, g.n_expert, err)) return false;
        inputs_ = files_.model_inputs();
        return true;
    }
    bool prepare_ram(const core::ExpertCache& cache, std::span<const std::pair<int32_t, int32_t>> ranked,
                     uint64_t budget, bool pin, std::string& err) {
        if (!budget || budget == core::FileExpertSource::kResidentWhatFits || !cache.valid()) {
            err = "segment: expected a bounded expert budget and a static cache";
            return false;
        }
        std::vector<std::pair<int32_t, int32_t>> local;
        for (const auto& pair : ranked) if (range_.contains(pair.first)) local.push_back(pair);
        if (!files_.pin_cache_complement(cache, err, pin, {}, -1, 8ull << 30, budget, &local)) return false;
        if (!files_.resident_bytes() || files_.resident_bytes() > budget) {
            err = "segment: no usable expert complement within budget";
            return false;
        }
        return true;
    }
    ExpertStorage storage() const {
        return {files_.resident_bytes(), files_.pinned_bytes(), files_.locked_bytes(), files_.file_read_bytes(), files_.ram_reads()};
    }
    bool pinned(int64_t l, int64_t e) const override {
        return range_.contains(l) && files_.pinned(l, e);
    }
    const uint8_t* blob(int64_t l, int64_t e) override {
        return range_.contains(l) ? files_.blob(l, e) : nullptr;
    }
    const uint8_t* blob_stable(int64_t l, int64_t e) override {
        return range_.contains(l) ? files_.blob_stable(l, e) : nullptr;
    }
    void note_async_read(const uint8_t* blob, void* stream) override {
        files_.note_async_read(blob, stream);
    }
    bool transient(int64_t l, int64_t e) const override {
        return range_.contains(l) && files_.transient(l, e);
    }
    bool copy_blob(int64_t l, int64_t e, uint8_t* dst) override {
        return range_.contains(l) && files_.copy_blob(l, e, dst);
    }
    bool copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) override {
        for (size_t i = 0; i < n; ++i) if (!range_.contains(layers[i])) return false;
        return files_.copy_blobs(layers, experts, dst, n);
    }
    bool warms() const override { return files_.warms(); }
    void warm(int64_t l, const int64_t* experts, int64_t n) override {
        if (range_.contains(l)) files_.warm(l, experts, n);
    }
    double cached_share(int64_t n) const override { return files_.cached_share(n); }
    int64_t reads() const override { return files_.reads(); }

private:
    SegmentRange range_;
    core::FileExpertSource files_;
};

struct LayerSegment::Impl {
    SegmentOptions opts;
    int device = -1;
    int64_t lb = 0, le = 0;
    bool open = false;
    void* weight_arena = nullptr;
    uint64_t weight_arena_bytes = 0;
    core::WeightTable wt;
    core::NativeDense dense;
    core::NativeHead head;
    core::SessionState ss;
    void* session_buf = nullptr;
    uint64_t session_len = 0;
    cudaStream_t stream = nullptr;
    HandoffBuffer handoff;
    kernels::PleTable ple_table;   // head ranges only: the PLE table, kept open until close()
    std::unique_ptr<core::NativeEmbed> native_embed;   // head ranges only: embedding rows, read from the GGUF
    std::vector<float> ple_emb_host;
    float* ple_emb_dev = nullptr;
    float* ple_scratch = nullptr;
    uint64_t ple_table_bytes = 0;
    core::ModelGeometry geom;   // the model file's geometry (open)
    std::unique_ptr<SegmentExperts> experts;
    SegmentStats stats;
    startup::ModelState model_state;
    bool model_acquired = false;
    bool model_expected = false;
    uint64_t expert_pinned_bytes = 0;

    bool zero(std::string& err) {
        core::session_zero(ss, geom, nullptr, (void*) stream);
        for (int64_t index = 0; index < ss.qsa_alloc; ++index) {
            auto& state = ss.qsa_states[ss.qsa_ord0 + index];
            if (cudaMemsetAsync(state.idx_block_pos, 0, sizeof(*state.idx_block_pos), stream) != cudaSuccess) {
                err = "segment: initializing the indexer position failed";
                return false;
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            cudaGetLastError();
            err = "segment: zeroing the session failed";
            return false;
        }
        return true;
    }
};

LayerSegment::LayerSegment() : impl_(std::make_unique<Impl>()) {}
LayerSegment::~LayerSegment() { close(); }

bool LayerSegment::is_open() const { return impl_ && impl_->open; }
const SegmentStats& LayerSegment::stats() const { return impl_->stats; }
int64_t LayerSegment::layer_begin() const { return impl_->lb; }
int64_t LayerSegment::layer_end() const { return impl_->le; }
const HandoffBuffer& LayerSegment::handoff() const { return impl_->handoff; }
const core::ModelGeometry& LayerSegment::geometry() const { return impl_->geom; }
const core::WeightTable& LayerSegment::weights() const { return impl_->wt; }
core::SessionState& LayerSegment::session() { return impl_->ss; }
void* LayerSegment::stream() const { return (void*) impl_->stream; }
core::ExpertSource* LayerSegment::experts() const { return impl_->experts.get(); }
ExpertStorage LayerSegment::expert_storage() const {
    return impl_->experts ? impl_->experts->storage() : ExpertStorage{};
}
bool LayerSegment::prepare_expert_ram(const core::ExpertCache& cache, std::span<const std::pair<int32_t, int32_t>> ranked,
                                      uint64_t budget, bool pin, std::string& err) {
    if (!is_open() || !impl_->experts) {
        err = "segment: open the expert source before preparing RAM";
        return false;
    }
    const core::OnDevice on_device(impl_->device);
    if (!impl_->experts->prepare_ram(cache, ranked, budget, pin, err)) return false;
    // The source reports cumulative resident/locked bytes; count only the increase since the previous call.
    const uint64_t pinned = expert_storage().pinned_bytes;
    if (pinned > impl_->expert_pinned_bytes) {
        impl_->stats.host_pinned_bytes += pinned - impl_->expert_pinned_bytes;
        impl_->expert_pinned_bytes = pinned;
    }
    return true;
}
const core::NativeHead* LayerSegment::output_head() const {
    return is_open() && impl_->head.loaded() ? &impl_->head : nullptr;
}
bool LayerSegment::check_process_startup(std::string& err) const {
    if (!impl_ || !impl_->model_expected) {
        err = "segment: no process startup state has been installed";
        return false;
    }
    return startup::model_state_matches(impl_->model_state, err);
}

bool LayerSegment::reset_session(std::string& err) {
    if (!is_open()) {
        err = "segment: reset on a closed segment";
        return false;
    }
    const core::OnDevice on_device(impl_->device);
    return impl_->zero(err);
}

bool LayerSegment::open_experts(std::string& err) {
    Impl& s = *impl_;
    if (!s.open) {
        err = "segment: open_experts on a segment that is not open";
        return false;
    }
    if (s.experts) return true;
    auto source = std::make_unique<SegmentExperts>(SegmentRange{s.lb, s.le});
    if (!source->open(s.opts, s.geom, err)) {
        err = "segment: expert source: " + err;
        return false;
    }
    s.experts = std::move(source);
    return true;
}

bool LayerSegment::open(const SegmentOptions& o, std::string& err) {
    Impl& s = *impl_;
    if (s.open) {
        err = "segment: already open";
        return false;
    }
    if (o.pack.empty() || o.native_dense_gguf.empty()) {
        err = "segment: --pack and --native-dense-gguf are required";
        return false;
    }
    core::ModelGeometry g = core::kCompiledGeometry;
    const int64_t lb = o.layer_begin;
    const int64_t le = o.layer_end == -1 ? g.n_layers : o.layer_end;   // -1 is the only sentinel; any other negative fails
    if (!validate_range(g.n_layers, lb, le, err)) return false;
    const bool head = lb == 0;   // the range that owns layer 0 also owns the embedding and the PLE (layer 1)
    if (head && o.ple_gguf.empty()) {
        err = "segment: a head range [0,k) needs --ple-gguf (the PLE table)";
        return false;
    }
    if (head && core::native_embed() != nullptr) {
        err = "segment: another head owns the process-wide embedding";
        return false;
    }
    if (o.max_context <= 0 || o.max_context > 2147483647LL - 8) {
        err = "segment: --context must be positive and below 2^31";
        return false;
    }
    if (o.handoff_rows < 1 || o.handoff_rows > kernels::kVerifyNarrowT) {
        err = "segment: --handoff-rows must be in 1.." + std::to_string(kernels::kVerifyNarrowT) + " (the first version's T limit)";
        return false;
    }
    {
        kernels::PleIoOptions probe;
        if (!startup::ple_io_mode(o.ple_io, probe, err)) { err = "segment: " + err; return false; }
        if (o.ple_inflight < 1 || o.ple_inflight > 1024 || o.ple_row_cache < 0 ||
            !std::isfinite(o.ple_keepalive_ms) || o.ple_keepalive_ms < 0 ||
            !std::isfinite(o.ple_keepalive_window_s) || o.ple_keepalive_window_s <= 0) {
            err = "segment: invalid PLE I/O limits (inflight 1..1024, row cache >= 0, keep-alive >= 0 and a positive window)";
            return false;
        }
    }
    s.opts = o;
    s.lb = lb;
    s.le = le;
    s.stats = SegmentStats{};
    if (cudaSetDevice(o.device) != cudaSuccess) {
        cudaGetLastError();
        err = "segment: cudaSetDevice(" + std::to_string(o.device) + ") failed";
        return false;
    }
    s.device = o.device;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) s.stats.device_free_before = free_b;
    auto fail = [&]() -> bool {
        close();
        return false;
    };

    const std::vector<std::string> dense_shards = strata::gguf_split_paths(o.native_dense_gguf);
    // The model file's geometry/rope/PLE constants and the process-wide native switches use the same startup
    // implementation as generate.cpp, before any session state is sized.
    startup::ModelStartupFile model;
    try {
        if (!startup::read_model_startup(dense_shards, model, err)) { err = "segment: " + err; return fail(); }
    } catch (const std::exception& e) {
        err = std::string("segment: reading the model geometry: ") + e.what();
        return fail();
    }
    g = model.geometry;
    kernels::RopeScaling rc;
    {
        const auto resolved = startup::resolve_rope_scaling(model.rope, startup::RopeCli{}, rc, err);
        if (resolved != startup::RopeResolve::Ok) { err = "segment: rope scaling: " + err; return fail(); }
    }
    const std::string model_key = startup::model_identity_key(o.pack, dense_shards, g);
    bool first_model = false;
    if (!startup::acquire_model(model_key, o.pack, first_model, err)) { err = "segment: " + err; return fail(); }
    s.model_acquired = true;
    if (first_model) {
        if (!kernels::cpu::expert_layout_load(o.pack, g.n_layers, g.n_expert, err)) return fail();
        s.geom = g;
        kernels::rope_scaling_set(rc);
        core::NativeDense::apply_hc_q8_default(dense_shards);
        startup::NativeSwitchOptions sw;
        sw.rope = sw.qsa_indexer = sw.qsa = sw.router = sw.gdn = sw.moe_combine = sw.gr_native_mmvf =
            sw.ple_native_bf16 = sw.ple_native_postops = sw.shared_expert_native_bf16 = sw.layer_fused_gr =
                sw.layer_native_bf16 = true;
        startup::apply_native_switches(sw);
        s.model_state = startup::capture_model_state();
        s.model_expected = true;
    } else {
        startup::ModelState expected;
        if (!startup::installed_model_state(expected, err) || !startup::model_state_matches(expected, err)) {
            err = "segment: process startup state: " + err;
            return fail();
        }
        s.geom = g;
        s.model_state = expected;
        s.model_expected = true;
    }
    std::set<std::string> skip;
    if (!core::NativeDense::served_names(dense_shards, /*include_ple_key*/ false, skip, err)) return fail();
    skip.insert("output.weight");       // the native head reads the GGUF's output row itself
    skip.insert("token_embd.weight");   // the embedding is read from the GGUF by NativeEmbed (a head range loads it)
    {
        std::ifstream idx(o.pack + "/index.txt");
        if (!idx) {
            err = "segment: cannot read " + o.pack + "/index.txt";
            return fail();
        }
        std::string line;
        while (std::getline(idx, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ls(line);
            std::string name;
            ls >> name;
            if (name.rfind("blk.", 0) != 0 || name.find("ple") != std::string::npos) continue;
            const char* p = name.c_str() + 4;
            char* endp = nullptr;
            const long layer = std::strtol(p, &endp, 10);
            if (endp == p) continue;
            if (layer < lb || layer >= le) skip.insert(name);
        }
    }

    uint64_t wb = 0;
    if (!core::WeightTable::pool_bytes(o.pack, wb, err, &skip)) return fail();
    if (cudaMalloc(&s.weight_arena, (size_t) wb) != cudaSuccess) {
        cudaGetLastError();
        err = "segment: the trimmed weight arena (" + std::to_string((unsigned long long) wb) + " bytes) does not fit";
        return fail();
    }
    s.weight_arena_bytes = wb;
    if (!s.wt.load(o.pack, s.weight_arena, wb, err, &skip)) return fail();

    if (!s.dense.load(dense_shards, s.wt, err, /*include_ple_key*/ false, lb, le)) return fail();

    if (le == g.n_layers) {
        const core::WeightRef* wo = s.wt.find("output.weight");
        if (wo == nullptr) {
            err = "segment: the weight table has no output.weight";
            return fail();
        }
        const std::string hg = o.native_head_gguf.empty() ? o.native_dense_gguf : o.native_head_gguf;
        const std::vector<std::string> head_shards = strata::gguf_split_paths(hg);
        if (!s.head.load(head_shards, g.n_embd, wo->ne1, err)) return fail();
    }

    if (head) {
        s.native_embed = std::make_unique<core::NativeEmbed>();
        if (!startup::load_native_embed(dense_shards, g, *s.native_embed, err)) {
            err = "segment: " + err;
            return fail();
        }
        kernels::PleIoOptions pio;
        if (!startup::ple_io_mode(o.ple_io, pio, err)) { err = "segment: " + err; return fail(); }
        pio.max_inflight = (uint32_t) o.ple_inflight;
        pio.cache_rows = (uint64_t) o.ple_row_cache;
        pio.io_thread = !o.ple_sync_submit;
        pio.keepalive_ms = o.ple_keepalive_ms;
        pio.keepalive_window_s = o.ple_keepalive_window_s;
        if (!startup::open_ple_table(s.ple_table, o.ple_gguf, pio, err)) {
            err = "segment: " + err;
            return fail();
        }
        s.ple_table_bytes = s.ple_table.table_bytes();
        // The six blk.1.ple_* tensors, PLE hash constants, table-row checks and device buffers use the same
        // wiring generate.cpp calls; the PLE I/O options above are the segment's explicit choice.
        if (!startup::wire_ple_session(s.wt, s.ss, s.ple_table, model.ple_consts, startup::PleSessionOptions{},
                                       s.ple_emb_host, s.ple_emb_dev, s.ple_scratch, err)) {
            err = "segment: " + err;
            return fail();
        }
    }
    if (cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        err = "segment: the stream failed";
        return fail();
    }
    const int64_t K = g.n_expert_used;
    s.session_len = core::session_bytes(g, o.max_context, K, lb, le, nullptr);
    const bool over_budget = s.session_len > o.session_budget_bytes;
    if (over_budget || cudaMalloc(&s.session_buf, (size_t) s.session_len) != cudaSuccess) {
        if (!over_budget) cudaGetLastError();
        err = "segment: the session state (" + std::to_string(s.session_len) + " bytes) does not fit";
        if (over_budget) err += " the session budget";
        return fail();
    }
    if (core::session_init(g, o.max_context, K, s.session_buf, s.ss, lb, le, nullptr) == 0) {
        err = "segment: session_init failed";
        return fail();
    }
    s.ss.ple.hist = s.ss.ple_hist;
    if (!s.zero(err)) return fail();

    if (!s.handoff.allocate(core::Verifier::handoff_floats(g), o.handoff_rows, err)) return fail();

    s.stats.weights_bytes = wb;
    s.stats.dense_bytes = s.dense.allocated_bytes();
    s.stats.head_bytes = s.head.weight_bytes();
    s.stats.session_bytes = s.session_len;
    s.stats.handoff_bytes = s.handoff.bytes();
    s.stats.ple_table_bytes = s.ple_table_bytes;
    if (s.native_embed) {
        s.stats.embed_bytes = s.native_embed->bytes();
        s.stats.embed_in_vram = s.native_embed->in_vram();
    }
    if (head) s.stats.ple_workspace_bytes = (uint64_t) kernels::NG_N_EMBD * sizeof(float) + core::ple_run_scratch_bytes();
    s.stats.host_pinned_bytes = s.handoff.bytes() + (s.native_embed && !s.native_embed->in_vram() ? s.native_embed->bytes() : 0);
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) s.stats.device_free_after_open = free_b;
    if (first_model) startup::commit_model_state(s.model_state);
    s.open = true;
    return true;
}

void LayerSegment::close() {
    if (!impl_) return;
    Impl& s = *impl_;
    if (s.model_acquired) {
        startup::release_model();
        s.model_acquired = false;
    }
    s.model_expected = false;
    if (s.device < 0) return;
    const core::OnDevice on_device(s.device);
    if (s.stream != nullptr) {
        cudaStreamSynchronize(s.stream);
        cudaStreamDestroy(s.stream);
        s.stream = nullptr;
    }
    s.handoff.close();
    if (s.session_buf != nullptr) {
        core::session_release(s.ss);
        delete[] s.ss.qsa_states;
        cudaFree(s.session_buf);
        s.session_buf = nullptr;
    }
    s.session_len = 0;
    s.ss = core::SessionState{};   // also drops a PLE wiring left by an open that failed before session_init
    if (s.ple_table.is_open()) s.ple_table.close();
    if (s.ple_emb_dev != nullptr) { cudaFree(s.ple_emb_dev); s.ple_emb_dev = nullptr; }
    if (s.ple_scratch != nullptr) { cudaFree(s.ple_scratch); s.ple_scratch = nullptr; }
    s.ple_emb_host.clear();
    if (s.native_embed && core::native_embed() == s.native_embed.get()) core::set_native_embed(nullptr);
    s.native_embed.reset();   // NativeEmbed owns its host / VRAM allocation: destroy it, do not reuse it
    s.experts.reset();
    s.head.unload();
    s.dense.release();
    s.wt = core::WeightTable{};
    if (s.weight_arena != nullptr) {
        cudaFree(s.weight_arena);
        s.weight_arena = nullptr;
    }
    s.device = -1;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) s.stats.device_free_after_close = free_b;
    s.stats.weights_bytes = 0;
    s.stats.dense_bytes = 0;
    s.stats.head_bytes = 0;
    s.stats.session_bytes = 0;
    s.stats.handoff_bytes = 0;
    s.stats.ple_table_bytes = 0;
    s.stats.embed_bytes = 0;
    s.stats.embed_in_vram = false;
    s.stats.ple_workspace_bytes = 0;
    s.stats.host_pinned_bytes = 0;
    s.expert_pinned_bytes = 0;
    s.open = false;
}

}  // namespace strata::program
