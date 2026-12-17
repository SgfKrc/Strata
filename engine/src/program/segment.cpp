// src/program/segment.cpp - K-Strata P1.1: one layer range as its own object.
//
// The pieces are the ones generate.cpp's layer split uses (trimmed WeightTable, NativeDense, NativeHead, the
// range-carved SessionState), called for exactly one range: no other stage object exists in this process and
// no next_ pointer is taken.  open()/close() balance every allocation, including the raw arena and the
// SessionState's QSA array that the serving path leaves to process exit.
#include "strata/program/segment.hpp"

#include "strata/artifact/gguf_split.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/session.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/weights.hpp"

#include <cuda_runtime.h>

#include <cstdio>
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
    const uint64_t n = (uint64_t) rows * (uint64_t) floats_per_row;
    if (n > UINT64_MAX / sizeof(float)) {
        err = "handoff: the buffer size overflows";
        return false;
    }
    float* h = nullptr;
    if (cudaHostAlloc((void**) &h, n * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        err = "handoff: cudaHostAlloc failed for " + std::to_string((unsigned long long) (n * sizeof(float))) + " bytes";
        return false;
    }
    float* d = nullptr;
    if (cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess) {
        cudaGetLastError();
        cudaFreeHost(h);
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
        cudaFreeHost(host_);
        host_ = nullptr;
    }
    device_ = nullptr;
    rows_ = 0;
    floats_per_row_ = 0;
}

struct LayerSegment::Impl {
    SegmentOptions opts;
    int device = 0;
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
    SegmentStats stats;
};

LayerSegment::LayerSegment() : impl_(std::make_unique<Impl>()) {}
LayerSegment::~LayerSegment() { close(); }

bool LayerSegment::is_open() const { return impl_ && impl_->open; }
const SegmentStats& LayerSegment::stats() const { return impl_->stats; }
int64_t LayerSegment::layer_begin() const { return impl_->lb; }
int64_t LayerSegment::layer_end() const { return impl_->le; }
const HandoffBuffer& LayerSegment::handoff() const { return impl_->handoff; }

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
    const core::ModelGeometry& g = core::kCompiledGeometry;
    const int64_t lb = o.layer_begin;
    const int64_t le = o.layer_end < 0 ? g.n_layers : o.layer_end;
    if (!validate_range(g.n_layers, lb, le, err)) return false;
    if (lb < 2) {
        err = "segment: a range starting below layer 2 owns layers 0..1 (embedding and the PLE). The PLE table "
              "wiring is not part of P1.1 yet: open a tail range [k, n_layers), k >= 2";
        return false;
    }
    s.opts = o;
    s.device = o.device;
    s.lb = lb;
    s.le = le;
    s.stats = SegmentStats{};
    if (cudaSetDevice(o.device) != cudaSuccess) {
        cudaGetLastError();
        err = "segment: cudaSetDevice(" + std::to_string(o.device) + ") failed";
        return false;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) s.stats.device_free_before = free_b;
    auto fail = [&]() -> bool {
        close();
        return false;
    };

    const std::vector<std::string> dense_shards = strata::gguf_split_paths(o.native_dense_gguf);
    std::set<std::string> skip;
    if (!core::NativeDense::served_names(dense_shards, /*include_ple_key*/ false, skip, err)) return fail();
    skip.insert("output.weight");       // the native head reads the GGUF's output row itself
    skip.insert("token_embd.weight");    // the embedding belongs to the range that owns layer 0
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

    core::NativeDense::set_layer_range((int) lb, (int) le);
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

    if (cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        err = "segment: the stream failed";
        return fail();
    }
    const int64_t K = g.n_expert_used;
    s.session_len = core::session_bytes(g, o.max_context, K, lb, le, nullptr);
    if (cudaMalloc(&s.session_buf, (size_t) s.session_len) != cudaSuccess) {
        cudaGetLastError();
        err = "segment: the session state (" + std::to_string((unsigned long long) s.session_len) + " bytes) does not fit";
        return fail();
    }
    if (core::session_init(g, o.max_context, K, s.session_buf, s.ss, lb, le, nullptr) == 0) {
        err = "segment: session_init failed";
        return fail();
    }
    s.ss.ple.hist = s.ss.ple_hist;
    core::session_zero(s.ss, g, nullptr, (void*) s.stream);
    if (cudaStreamSynchronize(s.stream) != cudaSuccess) {
        cudaGetLastError();
        err = "segment: zeroing the session failed";
        return fail();
    }

    if (!s.handoff.allocate(core::Verifier::handoff_floats(g), o.handoff_rows, err)) return fail();

    s.stats.weights_bytes = wb;
    s.stats.dense_bytes = s.dense.allocated_bytes();
    s.stats.head_bytes = s.head.weight_bytes();
    s.stats.session_bytes = s.session_len;
    s.stats.handoff_bytes = s.handoff.bytes();
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) s.stats.device_free_after_open = free_b;
    s.open = true;
    return true;
}

void LayerSegment::close() {
    if (!impl_) return;
    Impl& s = *impl_;
    if (s.stream != nullptr) {
        cudaStreamSynchronize(s.stream);
        cudaStreamDestroy(s.stream);
        s.stream = nullptr;
    }
    s.handoff.close();
    if (s.session_buf != nullptr) {
        core::session_release(s.ss);
        delete[] s.ss.qsa_states;
        s.ss.qsa_states = nullptr;
        s.ss = core::SessionState{};
        cudaFree(s.session_buf);
        s.session_buf = nullptr;
    }
    s.head.unload();
    s.dense.release();
    s.wt = core::WeightTable{};
    if (s.weight_arena != nullptr) {
        cudaFree(s.weight_arena);
        s.weight_arena = nullptr;
    }
    core::NativeDense::set_layer_range(-1, -1);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) s.stats.device_free_after_close = free_b;
    s.open = false;
}

}  // namespace strata::program
