// P1: a persistent ConversationKv reused across window extents saves exactly what a fresh local
// image saves (conversation_kv_save writes every part, so a grown/shrunk buffer leaves no stale bytes).
// Uses host K/V pools and the CUDA runtime copy path conversation_kv_save takes.
#include "strata/core/conversation_snapshot.hpp"
#include "../../src/core/conversation_copy.hpp"
#include "../../src/program/segment_checkpoint_pin.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace strata::core;

static int failures = 0;
static void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

static bool same_image(const ConversationKv& a, const ConversationKv& b) {
    return a.format == b.format && a.cells == b.cells && a.heads == b.heads && a.head_dim == b.head_dim &&
           a.page_size == b.page_size && a.pooled_rows == b.pooled_rows && a.idx_dim == b.idx_dim &&
           a.k == b.k && a.v == b.v && a.k_scale == b.k_scale && a.v_scale == b.v_scale && a.pooled == b.pooled;
}


static void set_pin_budget(uint64_t value) {
    auto& budget = pin_detail::st();
    std::lock_guard<std::mutex> lock(budget.mu);
    budget.sim_budget = value;
}

// Runs before the CUDA-device check: empty and over-budget registrations fail before any
// CUDA call, so the rejection state machine is covered by CPU-only builds as well.
static void check_checkpoint_pin_rejections() {
    constexpr size_t bytes = 1u << 20;
    auto& budget = pin_detail::st();
    const auto original = budget.sim_budget;
    set_pin_budget(bytes);
    std::vector<uint8_t> storage;
    std::string err;
    {
        strata::program::parity::CheckpointGdnPin pin;
        expect(!pin.prepare(storage, 0, err), "reject empty GDN");
        expect(!pin.prepare(storage, 2 * bytes, err) && !pin.bytes() && storage.empty(),
               "failed registration leaves no pinned storage");
    }
    set_pin_budget(original);
}

static void check_checkpoint_pin() {
    constexpr size_t bytes = 1u << 20;
    auto& budget = pin_detail::st();
    const auto original = budget.sim_budget;
    set_pin_budget(bytes);
    std::vector<uint8_t> storage, other;
    std::string err;
    {
        strata::program::parity::CheckpointGdnPin pin;
        expect(!pin.prepare(storage, 0, err), "reject empty GDN");
        expect(!pin.prepare(storage, 2 * bytes, err) && !pin.bytes() && storage.empty(),
               "registration failure stays unpinned");
        expect(pin.prepare(storage, bytes, err) && pin.bytes() == bytes, "register one checkpoint");
        const auto* address = storage.data();
        expect(pin.prepare(storage, bytes, err) && budget.sim_used == bytes, "reuse without re-registering");
        expect(!pin.prepare(storage, 3 * bytes, err) && storage.data() == address && storage.size() == bytes,
               "reject a resize before touching pinned storage");
        expect(!pin.prepare(other, bytes, err) && other.empty(), "reject changed checkpoint storage");
        expect(pin.release(err) && !pin.bytes() && !budget.sim_used, "release before request reset");
        expect(pin.prepare(storage, bytes, err), "re-register next epoch");
    }
    expect(!budget.sim_used, "release on scope exit without reset");
    set_pin_budget(original);
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
static void check_gdn_read() {
    ModelGeometry geometry;
    SessionState session;
    session.gdn_alloc = 1;
    ConversationStateSizes sizes;
    ConversationCheckpoint saved, reference;
    strata::program::parity::CheckpointGdnPin pin;
    conversation_detail::CheckpointGdnRead read;
    std::string error;
    expect(!read.read(error), "read without a prepared snapshot fails");
    if (!conversation_session_sizes(geometry, session, sizes, error) ||
        !pin.prepare(saved.gdn, sizes.gdn, error) || cudaMalloc(&session.gdn_state, sizes.gdn) != cudaSuccess) {
        expect(false, "GDN test allocation");
        return;
    }
    expect(!read.save_remaining(reference, session, geometry, error), "reject missing fixed GDN storage");
    for (int pattern : {37, 91}) {
        expect(cudaMemset(session.gdn_state, pattern, sizes.gdn) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess,
               "fill GDN on the producing device");
        expect(conversation_checkpoint_save(reference, session, geometry, error) && conversation_checkpoint_join(),
               "save synchronous GDN reference");
        expect(read.save_remaining(saved, session, geometry, error) && saved.gdn != reference.gdn,
               "separate capture leaves the previous host image untouched");
        bool copied = false;
        std::thread worker([&] { copied = read.read(error); });
        worker.join();
        expect(copied && saved.gdn == reference.gdn, "worker fills the entire pinned GDN image");
    }
    session.gdn_defer = session.gdn_state;
    expect(!read.save_remaining(saved, session, geometry, error) && !read.read(error),
           "reject deferred writers and invalidate the previous read");
    session.gdn_defer = nullptr;
    cudaFree(session.gdn_state);
}
#endif

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        check_checkpoint_pin_rejections();
        if (failures) return 1;
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    check_checkpoint_pin();
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
    check_gdn_read();
#endif
    ModelGeometry g;
    QsaState st;
    st.kv_mode = 0;
    st.n_pages = 520; st.n_slots = st.n_pages; st.max_cells = st.n_pages * 4;
    st.idx_pooled_rows = st.max_cells / 4 + 2;
    const size_t kv_bytes = (size_t) st.max_cells * (size_t) g.n_head_kv * (size_t) g.head_dim * sizeof(uint16_t);
    const size_t pooled_bytes = (size_t) st.idx_pooled_rows * (size_t) g.idx_key_dim * sizeof(float);
    std::vector<uint16_t> k(kv_bytes / sizeof(uint16_t)), v(kv_bytes / sizeof(uint16_t));
    std::vector<float> pooled(pooled_bytes / sizeof(float));
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = (uint16_t) (i * 13 + i / 251);
        v[i] = (uint16_t) (0x8000u + i * 7 + i / 251);
    }
    for (size_t i = 0; i < pooled.size(); ++i) pooled[i] = (float) ((i % 97) - 48) * 0.25f;
    st.k_pool = k.data(); st.v_pool = v.data();
    st.idx_pooled = pooled.data();
    st.idx_pooled_allocation = st.idx_pooled; st.idx_pooled_allocation_bytes = pooled_bytes;
    ConversationKv reused;
    std::string err;
    // Window extents grow across pages, repeat, and shrink; the persistent buffer follows each one.
    for (int n : {1, 3, 4, 5, 7, 8, 127, 128, 129, 511, 512, 513, 2047, 2048, 2049, 8, 3, 2049}) {
        ConversationKv fresh;
        if (!conversation_kv_save(fresh, st, g, n, true, err) ||
            !conversation_kv_save(reused, st, g, n, true, err)) {
            expect(false, "conversation_kv_save succeeds for fresh and reused buffers");
            continue;
        }
        expect(same_image(reused, fresh), "reused KV save equals a fresh local save");
        expect(conversation_kv_validate(reused, st, g, n, true, err) &&
               conversation_kv_validate(fresh, st, g, n, true, err),
               "reused KV passes the layout/size validation");
    }
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("snapshot_kv_reuse_test: all checks passed\n");
    return 0;
}
