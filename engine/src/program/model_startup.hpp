// src/program/model_startup.hpp - process-wide model startup shared by generate.cpp and LayerSegment.
//
// The rules for reading a model file (geometry, RoPE defaults, PLE hash constants), publishing the native
// arithmetic switches before any session state is sized, loading the native embedding, wiring the PLE and
// initializing the CUDA providers used to live in generate.cpp only; LayerSegment repeated a subset of them.
// Both now call the functions here, with the caller's explicit options (generate keeps its CLI, diagnostics
// and PLE residency policy; a segment passes its own defaults).
//
// Process-wide contract for LayerSegment: one model per process. The first live segment installs the RoPE
// configuration, the twelve native switches and the expert layout; every later segment in the process must
// name the same model (same pack, dense shards and geometry) and shares that installed state. A different
// model is refused instead of silently inheriting another model's switches. The installed state is sticky
// for the process lifetime (NativeDense caches some defaults at first read), and opening the same model
// again after the last segment closed reinstalls it. SegmentWindow never changes it.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/shared_expert.hpp"

#include <cstdint>
#include <string>
#include <vector>

#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
#include "../backends/cuda/runtime.hpp"
#endif

namespace strata::program::startup {

// ---- model file metadata ----

/// The RoPE keys a model file carries (llama.cpp's names under the family prefix). Zero/empty = absent.
struct RopeFileDefaults {
    double freq_base = 0;
    std::string scaling_type;
    double factor = 0;
    double orig_ctx = 0;
    double ctx_train = 0;
};

/// The CLI knobs generate.cpp resolves against the file; a segment passes the defaults (no flags).
struct RopeCli {
    std::string scaling;
    double scale = 0;
    double freq_base = 0;
    double freq_scale = 0;
    double yarn_orig_ctx = 0;
    double yarn_ext_factor = -1.0;
    double yarn_attn_factor = 1.0;
    double yarn_beta_fast = 32.0;
    double yarn_beta_slow = 1.0;
};

enum class RopeResolve {
    Ok,
    UnknownFileType,  // file's rope.scaling.type is not none/linear/yarn; `err` is that spelling
    InvalidConfig,    // rope_scaling_invalid's reason in `err`; `out` holds the resolved candidate
};

struct ModelStartupFile {
    core::ModelGeometry geometry;
    RopeFileDefaults rope;
    kernels::PleConsts ple_consts;
};

/// Reads the metadata shard once: geometry + compiled-shape check, the file's RoPE keys and the PLE hash
/// constants (artifact defaults overridden by the file's three arrays when present).  May throw from the GGUF
/// reader; callers keep their own catch/message.  False with err on a refused geometry or unusable PLE arrays.
bool read_model_startup(const std::vector<std::string>& shards, ModelStartupFile& out, std::string& err);

/// Parses "none"/"linear"/"yarn"; false leaves out untouched.
bool parse_rope_scaling_type(const std::string& name, kernels::RopeScalingType& out);

/// Resolves the model file's RoPE keys and generate's CLI overrides with the one precedence rule
/// (an explicit flag over the file over the struct defaults; an explicit `none` and `1` count as flags).
RopeResolve resolve_rope_scaling(const RopeFileDefaults& file, const RopeCli& cli, kernels::RopeScaling& out,
                                 std::string& err, double* trained_ctx = nullptr);

// ---- native arithmetic switches ----

/// Explicit values for the twelve process-level native switches.  generate.cpp fills them from its options;
/// LayerSegment installs all true (the startup its P1.1 path fixed, matching the native generate profile).
struct NativeSwitchOptions {
    bool rope = false;                    // native_rope_set_enabled
    bool qsa_indexer = false;             // native_qsa_indexer_set_enabled
    bool qsa = false;                     // native_qsa_set_enabled
    bool router = false;                  // native_router_set_enabled
    bool gdn = false;                     // native_gdn_set_enabled
    bool moe_combine = false;             // native_moe_combine_set_enabled
    bool gr_native_mmvf = false;          // gr_set_native_mmvf
    bool ple_native_bf16 = false;         // ple_set_native_bf16
    bool ple_native_postops = false;      // ple_set_native_postops
    bool shared_expert_native_bf16 = false;  // shared_expert_set_native_bf16
    bool layer_fused_gr = false;          // layer_set_fused_gr
    bool layer_native_bf16 = false;       // layer_set_native_bf16
};

/// The two switches session_bytes() already reads on the prefill planning path.  generate publishes these
/// before split_walk's early session size; the rest are published after the split search.
void publish_shape_switches(const NativeSwitchOptions& o);
/// The other ten.  Kept separate from the shape pair to preserve generate's publication order.
void publish_arithmetic_switches(const NativeSwitchOptions& o);
/// Both groups, in the shape-then-arithmetic order.
void apply_native_switches(const NativeSwitchOptions& o);

/// The process-wide state these switches install: the rope configuration and the twelve getters.
struct NativeSwitchSnapshot {
    kernels::RopeScaling rope;
    bool rope_enabled = false, qsa_indexer_enabled = false, qsa_enabled = false, router_enabled = false,
         gdn_enabled = false, moe_combine_enabled = false, gr_native_mmvf_enabled = false,
         ple_native_bf16_enabled = false, ple_native_postops_enabled = false,
         shared_expert_native_bf16_enabled = false, layer_fused_gr_enabled = false,
         layer_native_bf16_enabled = false;
};

NativeSwitchSnapshot snapshot_native_switches();
/// False with the first differing field in diff.
bool native_switches_match(const NativeSwitchSnapshot& expected, std::string& diff);
/// False with the first differing field in diff.
bool expert_layout_match(const kernels::cpu::ExpertLayout& expected, std::string& diff);

// ---- embedding and PLE wiring ----

/// Maps the explicit PLE I/O spelling (direct/mmap/ram/anon, the same names as --ple-io) to PleIoOptions'
/// mode and lock; the other fields are the caller's limits.
bool ple_io_mode(const std::string& name, kernels::PleIoOptions& io, std::string& err);
bool open_ple_table(kernels::PleTable& table, const std::string& gguf_path, const kernels::PleIoOptions& io,
                    std::string& err);

/// Loads the GGUF-form token embedding and installs it as the process-wide native embedding.
bool load_native_embed(const std::vector<std::string>& shards, const core::ModelGeometry& g,
                       core::NativeEmbed& embed, std::string& err);

struct PleSessionOptions {
    bool native_ple_key = false;      // generate's --native-ple-key
    double injected_delay_us = 0;     // generate's --ple-delay-us
};

/// Wires only the six blk.1.ple_* tensors into ss.ple.w (the trimmed-split reload calls this again on a
/// reloaded WeightTable before the session start).
bool wire_ple_weights(const core::WeightTable& weights, core::SessionState& ss, const PleSessionOptions& opts,
                      std::string& err);

/// Wires the six blk.1.ple_* tensors from `weights` into `ss.ple`, assigns the hash constants, checks every
/// head against the table's rows, applies the optional delay, points at the table/token/history and allocates
/// the embedding row and run scratch.  The caller assigns ss.ple.hist after session_init.
bool wire_ple_session(core::WeightTable& weights, core::SessionState& ss, kernels::PleTable& table,
                      const kernels::PleConsts& consts, const PleSessionOptions& opts,
                      std::vector<float>& emb_host, float*& emb_dev, float*& scratch, std::string& err);

// ---- process-wide model ownership and installed state ----

struct ModelState {
    NativeSwitchSnapshot switches;
    kernels::cpu::ExpertLayout layout;
};

/// A stable key for the model a segment attaches to: pack, dense shards and geometry.  The expert layout is
/// part of the pack, so it is compared through ModelState rather than parsed into the key.
std::string model_identity_key(const std::string& pack, const std::vector<std::string>& dense_shards,
                               const core::ModelGeometry& g);

/// Registers one live segment.  `first` is true when this process has no committed model yet, or no segment
/// is live and the same model is opened again: the caller must then install the process state and commit it.
/// When `first` is false the installed state belongs to this model; the caller must verify it matches.
bool acquire_model(const std::string& key, const std::string& label, bool& first, std::string& err);
void commit_model_state(const ModelState& state);
void release_model();
/// True when the process has a committed model; copies its installed state.
bool installed_model_state(ModelState& out, std::string& err);

/// Captures the current process-wide switches, rope configuration and expert layout.
ModelState capture_model_state();
/// True when every switch/rope/layout field still equals the installed snapshot.
bool model_state_matches(const ModelState& expected, std::string& err);

// ---- CUDA provider startup ----

#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
/// Reads the frozen startup policy and refuses a malformed STRATA_EXP_MODE with the same wording both
/// callers report.
bool read_provider_startup(cuda_provider::StartupPolicy& start, std::string& err);
/// The per-card defaults table read_expert_defaults freezes (the one-card rule generate.cpp uses).
cuda_provider::DefaultsTable provider_defaults(int major, int minor, uint64_t vram, bool sm75_tensor_core,
                                               int sms);
/// Initializes an application-owned DeviceProviders for `count` cards with explicit homogeneity/defaults.
bool initialize_device_providers(cuda_provider::DeviceProviders& providers, int count, bool homogeneous,
                                 const cuda_provider::StartupPolicy& start,
                                 const cuda_provider::ExpertDefaults& experts, std::string& err);
/// Standalone probe startup: the same pieces as generate.cpp, with per-card defaults only when the process
/// sees one card (anything else keeps the explicit/default table untouched, as SegmentWindow did).
bool initialize_standalone_providers(cuda_provider::DeviceProviders& providers, int device, std::string& err);
#endif

}  // namespace strata::program::startup
