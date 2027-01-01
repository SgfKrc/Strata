// src/program/model_startup.cpp - the shared model startup described in model_startup.hpp.
#include "model_startup.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_family.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/nv_defaults.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>

namespace strata::program::startup {
namespace {

struct Registration {
    bool has_model = false;
    bool committed = false;
    int refs = 0;
    std::string key;
    std::string label;
    ModelState state;
};

Registration& registration() {
    static Registration r;
    return r;
}
std::mutex& registration_mutex() {
    static std::mutex m;
    return m;
}

bool native_fmt_equal(const kernels::cpu::NativeFmt& a, const kernels::cpu::NativeFmt& b) {
    return a.gu_type == b.gu_type && a.d_type == b.d_type && a.gu_act == b.gu_act && a.d_act == b.d_act &&
           a.n_embd == b.n_embd && a.n_ff == b.n_ff && a.gu_row == b.gu_row && a.d_row == b.d_row &&
           a.up_off == b.up_off && a.down_off == b.down_off && a.bytes == b.bytes &&
           a.act_bytes == b.act_bytes && a.h_bytes == b.h_bytes && a.tail_off == b.tail_off &&
           a.had_block == b.had_block && a.had_gu == b.had_gu && a.had_d == b.had_d && a.layer == b.layer &&
           a.gu_signs == b.gu_signs && a.d_signs == b.d_signs;
}

bool rope_equal(const kernels::RopeScaling& a, const kernels::RopeScaling& b) {
    return a.type == b.type && a.freq_base == b.freq_base && a.factor == b.factor &&
           a.freq_scale_in == b.freq_scale_in && a.orig_ctx == b.orig_ctx && a.ext_factor == b.ext_factor &&
           a.attn_factor == b.attn_factor && a.beta_fast == b.beta_fast && a.beta_slow == b.beta_slow;
}

}  // namespace

bool parse_rope_scaling_type(const std::string& name, kernels::RopeScalingType& out) {
    if (name == "none") out = kernels::RopeScalingType::None;
    else if (name == "linear") out = kernels::RopeScalingType::Linear;
    else if (name == "yarn") out = kernels::RopeScalingType::YaRN;
    else return false;
    return true;
}

RopeResolve resolve_rope_scaling(const RopeFileDefaults& file, const RopeCli& cli, kernels::RopeScaling& out,
                                 std::string& err, double* trained_ctx) {
    kernels::RopeScaling cfg;
    if (!cli.scaling.empty()) {
        if (!parse_rope_scaling_type(cli.scaling, cfg.type)) {
            err = "rope scaling must be none, linear or yarn (got '" + cli.scaling + "')";
            out = cfg;
            return RopeResolve::InvalidConfig;
        }
    } else if (!file.scaling_type.empty()) {
        if (!parse_rope_scaling_type(file.scaling_type, cfg.type)) {
            err = file.scaling_type;
            out = cfg;
            return RopeResolve::UnknownFileType;
        }
    }
    if (cli.scale > 0) cfg.factor = cli.scale;
    else if (file.factor > 1.0) cfg.factor = file.factor;
    if (cli.freq_base > 0) cfg.freq_base = cli.freq_base;
    else if (file.freq_base > 1.0) cfg.freq_base = file.freq_base;
    if (cli.yarn_orig_ctx > 0) cfg.orig_ctx = cli.yarn_orig_ctx;
    else if (file.orig_ctx >= 1) cfg.orig_ctx = file.orig_ctx;
    else if (file.ctx_train >= 1) cfg.orig_ctx = file.ctx_train;
    cfg.freq_scale_in = cli.freq_scale;
    cfg.ext_factor = cli.yarn_ext_factor >= 0 ? cli.yarn_ext_factor
                                              : (cfg.type == kernels::RopeScalingType::YaRN ? 1.0 : 0.0);
    cfg.attn_factor = cli.yarn_attn_factor;
    cfg.beta_fast = cli.yarn_beta_fast;
    cfg.beta_slow = cli.yarn_beta_slow;
    if (trained_ctx != nullptr) *trained_ctx = cfg.orig_ctx;
    if (cfg.type == kernels::RopeScalingType::None) {
        // none is the trained rotation exactly: the scaling knobs are inert and only the frequency base survives.
        const double base = cfg.freq_base;
        cfg = kernels::RopeScaling{};
        cfg.freq_base = base;
    }
    out = cfg;
    if (const char* why = kernels::rope_scaling_invalid(cfg)) {
        err = why;
        return RopeResolve::InvalidConfig;
    }
    return RopeResolve::Ok;
}

bool read_model_startup(const std::vector<std::string>& shards, ModelStartupFile& out, std::string& err) {
    if (shards.empty()) {
        err = "no model shard was given";
        return false;
    }
    strata::GgufFile meta(shards.front());
    out = ModelStartupFile{};
    int64_t top_k = core::kCompiledGeometry.n_expert_used;
    out.geometry = core::kCompiledGeometry;
    if (!core::geometry_from_gguf(meta, out.geometry, top_k, err)) return false;
    const std::string mismatch = core::compiled_geometry_mismatch(out.geometry);
    if (!mismatch.empty()) {
        err = mismatch;
        return false;
    }
    const std::string p = std::string(strata::model_family_arch(out.geometry.family)) + ".";
    if (const strata::MetaValue* v = meta.get(p + "rope.freq_base")) out.rope.freq_base = v->num();
    if (const strata::MetaValue* v = meta.get(p + "rope.scaling.type")) out.rope.scaling_type = v->s;
    if (const strata::MetaValue* v = meta.get(p + "rope.scaling.factor")) out.rope.factor = v->num();
    if (const strata::MetaValue* v = meta.get(p + "rope.scaling.original_context_length")) out.rope.orig_ctx = v->num();
    if (const strata::MetaValue* v = meta.get(p + "context_length")) out.rope.ctx_train = v->num();
    out.ple_consts = kernels::ple_artifact_consts();
    auto arr = [&](const char* key, std::vector<uint64_t>& values) {
        const strata::MetaValue* v = meta.get(p + key);
        if (v == nullptr || v->type != strata::MetaType::ARRAY) return false;
        for (const strata::MetaValue& e : v->items) values.push_back(e.u);
        return true;
    };
    std::vector<uint64_t> pm, pv, po;
    const bool a1 = arr("ple.layer_multipliers", pm), a2 = arr("ple.head_vocab_sizes", pv),
               a3 = arr("ple.head_offsets", po);
    if (a1 || a2 || a3) {
        std::string perr;
        if (!(a1 && a2 && a3) || !kernels::ple_consts_from_arrays(pm, pv, po, 0, out.ple_consts, perr)) {
            err = "the PLE hash constants in the model file are not usable: " +
                  (perr.empty() ? std::string("one of the three arrays is missing") : perr);
            return false;
        }
    }
    return true;
}

void publish_shape_switches(const NativeSwitchOptions& o) {
    kernels::native_qsa_indexer_set_enabled(o.qsa_indexer);
    kernels::native_rope_set_enabled(o.rope);
}

void publish_arithmetic_switches(const NativeSwitchOptions& o) {
    kernels::gr_set_native_mmvf(o.gr_native_mmvf);
    core::layer_set_fused_gr(o.layer_fused_gr);
    core::layer_set_native_bf16(o.layer_native_bf16);
    kernels::ple_set_native_bf16(o.ple_native_bf16);
    kernels::ple_set_native_postops(o.ple_native_postops);
    kernels::shared_expert_set_native_bf16(o.shared_expert_native_bf16);
    kernels::native_moe_combine_set_enabled(o.moe_combine);
    kernels::native_gdn_set_enabled(o.gdn);
    kernels::native_router_set_enabled(o.router);
    kernels::native_qsa_set_enabled(o.qsa);
}

void apply_native_switches(const NativeSwitchOptions& o) {
    publish_shape_switches(o);
    publish_arithmetic_switches(o);
}

NativeSwitchSnapshot snapshot_native_switches() {
    NativeSwitchSnapshot s;
    s.rope = kernels::rope_scaling();
    s.rope_enabled = kernels::native_rope_enabled();
    s.qsa_indexer_enabled = kernels::native_qsa_indexer_enabled();
    s.qsa_enabled = kernels::native_qsa_enabled();
    s.router_enabled = kernels::native_router_enabled();
    s.gdn_enabled = kernels::native_gdn_enabled();
    s.moe_combine_enabled = kernels::native_moe_combine_enabled();
    s.gr_native_mmvf_enabled = kernels::gr_native_mmvf_enabled();
    s.ple_native_bf16_enabled = kernels::ple_native_bf16_enabled();
    s.ple_native_postops_enabled = kernels::ple_native_postops_enabled();
    s.shared_expert_native_bf16_enabled = kernels::shared_expert_native_bf16_enabled();
    s.layer_fused_gr_enabled = core::layer_fused_gr();
    s.layer_native_bf16_enabled = core::layer_native_bf16_enabled();
    return s;
}

bool native_switches_match(const NativeSwitchSnapshot& expected, std::string& diff) {
    const NativeSwitchSnapshot now = snapshot_native_switches();
    auto check = [&](const char* name, bool got, bool want) {
        if (got == want) return true;
        diff = std::string(name) + " is " + (got ? "true" : "false") + ", expected " + (want ? "true" : "false");
        return false;
    };
    if (!rope_equal(now.rope, expected.rope)) {
        diff = "rope scaling changed since installation";
        return false;
    }
    return check("native_rope_enabled", now.rope_enabled, expected.rope_enabled) &&
           check("native_qsa_indexer_enabled", now.qsa_indexer_enabled, expected.qsa_indexer_enabled) &&
           check("native_qsa_enabled", now.qsa_enabled, expected.qsa_enabled) &&
           check("native_router_enabled", now.router_enabled, expected.router_enabled) &&
           check("native_gdn_enabled", now.gdn_enabled, expected.gdn_enabled) &&
           check("native_moe_combine_enabled", now.moe_combine_enabled, expected.moe_combine_enabled) &&
           check("gr_native_mmvf_enabled", now.gr_native_mmvf_enabled, expected.gr_native_mmvf_enabled) &&
           check("ple_native_bf16_enabled", now.ple_native_bf16_enabled, expected.ple_native_bf16_enabled) &&
           check("ple_native_postops_enabled", now.ple_native_postops_enabled, expected.ple_native_postops_enabled) &&
           check("shared_expert_native_bf16_enabled", now.shared_expert_native_bf16_enabled,
                 expected.shared_expert_native_bf16_enabled) &&
           check("layer_fused_gr_enabled", now.layer_fused_gr_enabled, expected.layer_fused_gr_enabled) &&
           check("layer_native_bf16_enabled", now.layer_native_bf16_enabled, expected.layer_native_bf16_enabled);
}

bool expert_layout_match(const kernels::cpu::ExpertLayout& expected, std::string& diff) {
    const auto& now = kernels::cpu::expert_layout();
    auto scalar = [&](const char* name, auto got, auto want) {
        if (got == want) return true;
        std::ostringstream os;
        os << name << " is " << got << ", expected " << want;
        diff = os.str();
        return false;
    };
    if (!scalar("expert_layout.native", now.native, expected.native) ||
        !scalar("expert_layout.n_layers", now.n_layers, expected.n_layers) ||
        !scalar("expert_layout.n_expert", now.n_expert, expected.n_expert) ||
        !scalar("expert_layout.version", now.version, expected.version) ||
        !scalar("expert_layout.max_blob", now.max_blob, expected.max_blob) ||
        !scalar("expert_layout.total", now.total, expected.total) ||
        !scalar("expert_layout.bytes", now.bytes.size(), expected.bytes.size()))
        return false;
    if (now.offset != expected.offset || now.bytes != expected.bytes || now.gguf_off != expected.gguf_off ||
        now.gguf_file != expected.gguf_file) {
        diff = "expert_layout per-layer offsets/bytes/files differ from the installed layout";
        return false;
    }
    if (now.fmt.size() != expected.fmt.size()) {
        diff = "expert_layout format count differs from the installed layout";
        return false;
    }
    for (size_t i = 0; i < now.fmt.size(); ++i)
        if (!native_fmt_equal(now.fmt[i], expected.fmt[i])) {
            diff = "expert_layout format of layer " + std::to_string(i) + " differs from the installed layout";
            return false;
        }
#if defined(STRATA_HAVE_Q4S)
    if (!scalar("expert_layout.sk", now.sk, expected.sk) || now.ebytes != expected.ebytes || now.eoff != expected.eoff) {
        if (diff.empty()) diff = "expert_layout Q4S slabs differ from the installed layout";
        return false;
    }
    if (now.q4s_meta.size() != expected.q4s_meta.size()) {
        diff = "expert_layout Q4S metadata count differs from the installed layout";
        return false;
    }
    for (size_t i = 0; i < now.q4s_meta.size(); ++i) {
        const auto& a = now.q4s_meta[i];
        const auto& b = expected.q4s_meta[i];
        if (a.gu_code != b.gu_code || a.dn_code != b.dn_code || a.flags != b.flags || a.dn_off != b.dn_off ||
            a.body_bytes != b.body_bytes || a.sxd_off != b.sxd_off || a.gu_off != b.gu_off) {
            diff = "expert_layout Q4S metadata differs from the installed layout";
            return false;
        }
    }
#endif
    return true;
}

bool ple_io_mode(const std::string& name, kernels::PleIoOptions& io, std::string& err) {
    if (name == "direct") io.mode = kernels::PleIo::Direct;
    else if (name == "mmap") io.mode = kernels::PleIo::Mmap;
    else if (name == "ram") io.mode = kernels::PleIo::Mmap;
    else if (name == "anon") io.mode = kernels::PleIo::Anon;
    else {
        err = "PLE I/O must be direct, mmap, ram or anon (got '" + name + "')";
        return false;
    }
    io.lock = name == "ram";
    return true;
}

bool open_ple_table(kernels::PleTable& table, const std::string& gguf_path, const kernels::PleIoOptions& io,
                    std::string& err) {
    return table.open(gguf_path, err, io);
}

bool load_native_embed(const std::vector<std::string>& shards, const core::ModelGeometry& g,
                       core::NativeEmbed& embed, std::string& err) {
    if (!embed.load(shards, g.n_embd, g.n_vocab, err)) return false;
    core::set_native_embed(&embed);
    return true;
}

bool wire_ple_weights(const core::WeightTable& weights, core::SessionState& ss, const PleSessionOptions& opts,
                      std::string& err) {
    const core::WeightRef* wk = weights.find("blk.1.ple_key.weight");
    const core::WeightRef* wv = weights.find("blk.1.ple_value.weight");
    const core::WeightRef* wnk = weights.find("blk.1.ple_norm_key.weight");
    const core::WeightRef* wnq = weights.find("blk.1.ple_norm_query.weight");
    const core::WeightRef* wnc = weights.find("blk.1.ple_norm_conv.weight");
    const core::WeightRef* wc = weights.find("blk.1.ple_conv1d.weight");
    if (!wk || !wv || !wnk || !wnq || !wnc || !wc) {
        err = "the pack has no blk.1.ple_* tensors, so the PLE cannot be wired";
        return false;
    }
    if (!wk->quantized()) {
        ss.ple.w.key_bf16 = (const uint16_t*) wk->data;
    } else if (wk->data != nullptr) {
        ss.ple.w.key_codes = (const uint8_t*) wk->data;
        ss.ple.w.key_scales = (const float*) ((const uint8_t*) wk->data + wk->codes_bytes);
    }
    if (opts.native_ple_key && wk->quantized()) {
        if (!wk->native_data || (wk->native_type != 42 && wk->native_type != 18 && wk->native_type != 23 &&
                                 wk->native_type != 8) || !wk->native_q8_1) {
            err = "native PLE key is absent or incompatible";
            return false;
        }
        ss.ple.w.key_native_data = wk->native_data;
        ss.ple.w.key_native_type = wk->native_type;
        ss.ple.w.key_native_q8_1 = wk->native_q8_1;
    }
    ss.ple.w.value_bf16 = (const uint16_t*) wv->data;
    ss.ple.w.norm_key = (const float*) wnk->data;
    ss.ple.w.norm_query = (const float*) wnq->data;
    ss.ple.w.norm_conv = (const float*) wnc->data;
    const bool f16 = wc->kind == core::WeightKind::F16InF32 ||
                     (wc->kind == core::WeightKind::Verbatim && wc->code_bits == 0);
    if (!f16 || wc->bytes != (uint64_t) wc->elements * 2) {
        err = "blk.1.ple_conv1d.weight is not stored as F16 (pack index kind " + std::to_string((int) wc->kind) +
              ", " + std::to_string((unsigned long long) wc->bytes) + " B for " +
              std::to_string((long long) wc->elements) + " values); the PLE conv1d kernel reads F16 - repack with tools/iq_pack.py";
        return false;
    }
    ss.ple.w.conv1d_f16 = (const uint16_t*) wc->data;
    return true;
}

bool wire_ple_session(core::WeightTable& weights, core::SessionState& ss, kernels::PleTable& table,
                      const kernels::PleConsts& consts, const PleSessionOptions& opts,
                      std::vector<float>& emb_host, float*& emb_dev, float*& scratch, std::string& err) {
    if (!wire_ple_weights(weights, ss, opts, err)) return false;
    ss.ple.consts = consts;
    for (int h = 0; h < (int) kernels::PLE_N_HEADS; ++h)
        if (consts.offset[h] + consts.vocab[h] > table.rows()) {
            err = "a PLE head reaches past the PLE table rows";
            return false;
        }
    if (opts.injected_delay_us > 0) table.set_injected_delay_us(opts.injected_delay_us);
    ss.ple.table = &table;
    ss.ple.token = &ss.ple_token;
    ss.ple.prev = ss.ple_prev;
    if (emb_host.size() < (size_t) kernels::NG_N_EMBD) emb_host.assign((size_t) kernels::NG_N_EMBD, 0.f);
    ss.ple.emb_host = emb_host.data();
    if (emb_dev == nullptr &&
        cudaMalloc((void**) &emb_dev, (size_t) kernels::NG_N_EMBD * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        err = "the PLE buffers failed";
        return false;
    }
    if (scratch == nullptr &&
        cudaMalloc((void**) &scratch, (size_t) core::ple_run_scratch_bytes()) != cudaSuccess) {
        cudaGetLastError();
        err = "the PLE buffers failed";
        return false;
    }
    ss.ple.emb_dev = emb_dev;
    ss.ple.scratch = scratch;
    return true;
}

std::string model_identity_key(const std::string& pack, const std::vector<std::string>& dense_shards,
                               const core::ModelGeometry& g) {
    std::ostringstream os;
    os << "pack=" << pack << "\ndense=";
    for (const auto& s : dense_shards) os << s << '|';
    os << "\nfamily=" << (int) g.family << " layers=" << g.n_layers << " embd=" << g.n_embd
       << " vocab=" << g.n_vocab << " heads=" << g.n_head << "/" << g.n_head_kv << " dim=" << g.head_dim
       << " rot=" << g.n_rot << " idx=" << g.idx_q_heads << "/" << g.idx_key_dim << "/" << g.idx_block << "/"
       << g.idx_top_k << " hc=" << g.hc << "/" << g.hc_lr << " expert=" << g.n_expert << "/" << g.n_expert_used
       << " ff=" << g.n_ff << "/" << g.n_ff_shexp << " ssm=" << g.ssm_state_size << "/" << g.ssm_k_heads << "/"
       << g.ssm_v_heads << "/" << g.ssm_d_conv << "/" << g.ssm_value_dim << "/" << g.ssm_conv_channels
       << " qsa=" << g.qsa_interval << " mtp=" << g.n_mtp_layers;
    return os.str();
}

bool acquire_model(const std::string& key, const std::string& label, bool& first, std::string& err) {
    std::lock_guard<std::mutex> lock(registration_mutex());
    Registration& r = registration();
    if (r.has_model && r.key != key) {
        err = "the process already owns model '" + r.label + "'; one model per process (a different pack or "
              "geometry needs a new process)";
        return false;
    }
    if (!r.has_model) {
        r.has_model = true;
        r.committed = false;
        r.refs = 0;
        r.key = key;
        r.label = label;
    }
    first = r.refs == 0;
    ++r.refs;
    return true;
}

void commit_model_state(const ModelState& state) {
    std::lock_guard<std::mutex> lock(registration_mutex());
    Registration& r = registration();
    r.state = state;
    r.committed = true;
}

void release_model() {
    std::lock_guard<std::mutex> lock(registration_mutex());
    Registration& r = registration();
    if (r.refs <= 0) return;
    --r.refs;
    if (r.refs == 0 && !r.committed) {
        // An open that failed before any segment owned the model must not reserve the process for it.
        r.has_model = false;
        r.key.clear();
        r.label.clear();
    }
}

bool installed_model_state(ModelState& out, std::string& err) {
    std::lock_guard<std::mutex> lock(registration_mutex());
    const Registration& r = registration();
    if (!r.has_model || !r.committed) {
        err = "no model startup state has been installed";
        return false;
    }
    out = r.state;
    return true;
}

ModelState capture_model_state() {
    ModelState s;
    s.switches = snapshot_native_switches();
    s.layout = kernels::cpu::expert_layout();
    return s;
}

bool model_state_matches(const ModelState& expected, std::string& err) {
    std::string diff;
    if (!native_switches_match(expected.switches, diff)) {
        err = diff;
        return false;
    }
    if (!expert_layout_match(expected.layout, diff)) {
        err = diff;
        return false;
    }
    return true;
}

#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
bool read_provider_startup(cuda_provider::StartupPolicy& start, std::string& err) {
    start = cuda_provider::read_startup();
    if (start.malformed) {
        err = "invalid STRATA_EXP_MODE, expected an integer from 0 through 8";
        return false;
    }
    return true;
}

cuda_provider::DefaultsTable provider_defaults(int major, int minor, uint64_t vram, bool sm75_tensor_core,
                                               int sms) {
    return core::nv_default_env(major, minor, qwen_defaults_026(), vram, CUDART_VERSION, sm75_tensor_core, sms);
}

bool initialize_device_providers(cuda_provider::DeviceProviders& providers, int count, bool homogeneous,
                                 const cuda_provider::StartupPolicy& start,
                                 const cuda_provider::ExpertDefaults& experts, std::string& err) {
    if (!providers.initialize(count, homogeneous, start, experts, CUDART_VERSION)) {
        err = "CUDA provider initialization failed";
        return false;
    }
    return true;
}

bool initialize_standalone_providers(cuda_provider::DeviceProviders& providers, int device, std::string& err) {
    int count = 0;
    cudaDeviceProp card{};
    if (cudaGetDeviceCount(&count) != cudaSuccess || cudaGetDeviceProperties(&card, device) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "cannot query CUDA devices";
        return false;
    }
    cuda_provider::StartupPolicy start;
    if (!read_provider_startup(start, err)) return false;
    const auto defaults = count == 1 ? provider_defaults(card.major, card.minor, card.totalGlobalMem,
                                                        core::sm75_tensor_core_card(card.name),
                                                        card.multiProcessorCount)
                                    : cuda_provider::DefaultsTable{};
    return initialize_device_providers(providers, count, count == 1, start,
                                       cuda_provider::read_expert_defaults(start, defaults), err);
}
#endif

}  // namespace strata::program::startup
