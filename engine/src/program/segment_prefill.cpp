// K-Strata P1.2. Default: dump one ordinary prefill. --check: compare whole,
// native split and external handoff in sequence. --windows checks linear commits.
#include "segment_probe.hpp"
#include "segment_checkpoint_pin.hpp"
#include "../core/conversation_copy.hpp"
#include "segment_layer_major.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/device.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/prefill/prefill_diag.hpp"
#include "strata/prefill/prefill.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace {
namespace core = strata::core;
namespace parity = strata::program::parity;
using strata::prefill::Prefill;
using strata::prefill::PrefillDiag;
using strata::program::LayerSegment;
using strata::program::ExpertDma;
using strata::program::SegmentOptions;
using parity::fail;
using parity::Result;
using parity::Path;
namespace service = strata::program::service;
using service::number;

using parity::CacheStats;
using parity::Ranking;
using parity::StaticExperts;

struct Options {
    SegmentOptions base;
    int64_t cut = -1, chunk = 512;
    std::vector<int64_t> ids;
    std::string dump;
    bool check = false;
    bool windows = false;
    bool serve = false;
    service::Options service;
    parity::ServiceFault service_fault = parity::ServiceFault::None;
    parity::LayerCheck layer;
    int64_t slots = 0;
    Ranking ranked;
    parity::HostPlan host;
    parity::LayerCheck staged;
    CacheStats baseline, head, tail;
    uint64_t control_ns = 0, cached_ns = 0;
    parity::FragmentOptions fragments;
    std::string session, scenario;
    int port = -1;
};

void usage() {
    std::fprintf(stderr, "usage: segment_prefill_probe --pack DIR --native-dense-gguf FILE --ple-gguf FILE "
                         "--cut K [--chunk N] [--tokens a,b,c] [--n N] [--dump FILE] [--device N] "
                         "[--check [--expert-slots N --expert-profile PATH | "
                         "--super N [--tail-super N] [--expert-prefetch | [--allow-fallback] [--fail-tail-pin tables|rows]]] "
                         "| --windows [--expert-slots N --expert-profile PATH [[--expert-ram-mib N] [--expert-loan] "
                         "| --expert-pcie (--trace-experts | --repeat-experts | --expert-ram-mib N [--time-experts [--pin-experts]]) "
                         "| [--expert-pcie [--time-experts]] [--expert-swaps N [--calibrated-profile PATH]] | --expert-parity]] "
                         "| --loopback PORT --session HEX32 [--recover SCENARIO | "
                         "--super N [--tail-super N] [--frame-bytes N] [--fragment-fault duplicate|missing|cancel|retry "
                         "| --recover clean|reconnect|cancel-first|cancel] | "
                         "--serve [--super N [--tail-super N] [--frame-bytes N] | "
                         "--expert-pcie [--coalesce-expert-dma | --pipeline-expert-dma | --pipeline-expert-dma-query] "
                         "[--expert-slots N --expert-profile PATH "
                         "[--expert-swaps N [--expert-swap-retain-heat] [--expert-swap-multi]]]] [--eos-ids IDS] "
                         "[--measure-prefill] [--measure-snapshot] [--time-service [--measure-first-token] [--measure-verify-layers [--measure-verify-dma]]] [--defer-state-checks] [--fast-snapshot-crc] "
                         "[--reuse-checkpoint [--pin-checkpoint-gdn]] [--snapshot-views] [--overlap-snapshot-check [--async-checkpoint-gdn]] [--service-fault retry|closed]]] "
                         "(PORT 0 listens as head)\n");
}

void parse_arguments(int argc, char** argv, Options& o, std::string& profile, std::string& calibrated, int64_t& n) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (key == "--help" || key == "-h") { usage(); std::exit(0); }
        if (key == "--check") { o.check = true; continue; }
        if (key == "--expert-prefetch") {
            o.layer.prefetch = {{strata::prefill::LmPrefetch::Demand}};
            continue;
        }
        if (key == "--allow-fallback") { o.layer.fallback = true; continue; }
        if (key == "--windows") { o.windows = true; continue; }
        if (key == "--expert-loan") { o.host.loan = true; continue; }
        if (key == "--expert-parity") { o.host.parity = true; continue; }
        if (key == "--expert-pcie") { o.host.pcie = true; continue; }
        if (key == "--time-experts") { o.host.time_experts = true; continue; }
        if (key == "--trace-experts") { o.host.trace_experts = true; continue; }
        if (key == "--repeat-experts") { o.host.repeat_experts = true; continue; }
        if (key == "--pin-experts") { o.host.pin_experts = true; continue; }
        if (key == "--serve") { o.serve = true; continue; }
        if (key == "--expert-swap-retain-heat") { o.service.swap_retain_heat = true; continue; }
        if (key == "--expert-swap-multi") { o.service.swap_multi = true; continue; }
        if (key == "--measure-prefill") { o.service.measure_prefill = true; continue; }
        if (key == "--measure-snapshot") { o.service.measure_snapshot = true; continue; }
        if (key == "--time-service") { o.service.time_service = true; continue; }
        if (key == "--measure-first-token") { o.service.measure_first_token = true; continue; }
        if (key == "--measure-verify-layers") { o.service.measure_verify_layers = true; continue; }
        if (key == "--measure-verify-dma") { o.service.measure_verify_dma = true; continue; }
        if (key == "--coalesce-expert-dma" || key == "--pipeline-expert-dma" || key == "--pipeline-expert-dma-query") {
            if (o.service.expert_dma != ExpertDma::Blobs) throw std::invalid_argument("choose one expert DMA mode");
            if (key == "--coalesce-expert-dma") o.service.expert_dma = ExpertDma::Coalesced;
            else if (key == "--pipeline-expert-dma") o.service.expert_dma = ExpertDma::Pipelined;
            else o.service.expert_dma = ExpertDma::PipelinedQuery;
            continue;
        }
        if (key == "--defer-state-checks") { o.service.defer_checks = true; continue; }
        if (key == "--fast-snapshot-crc") { o.service.fast_snapshot_crc = true; continue; }
        if (key == "--reuse-checkpoint") { o.service.reuse_checkpoint = true; continue; }
        if (key == "--pin-checkpoint-gdn") { o.service.pin_checkpoint_gdn = true; continue; }
        if (key == "--snapshot-views") { o.service.snapshot_views = true; continue; }
        if (key == "--overlap-snapshot-check") { o.service.overlap_snapshot_check = true; continue; }
        if (key == "--async-checkpoint-gdn") { o.service.async_checkpoint_gdn = true; continue; }
        if (++i == argc) throw std::invalid_argument("missing option value");
        const char* value = argv[i];
        if (key == "--pack") o.base.pack = value;
        else if (key == "--native-dense-gguf") o.base.native_dense_gguf = value;
        else if (key == "--ple-gguf") o.base.ple_gguf = value;
        else if (key == "--device") o.base.device = number<int>(value);
        else if (key == "--chunk") o.chunk = number<int64_t>(value);
        else if (key == "--expert-slots") {
            o.slots = number<int64_t>(value);
            if (!o.slots) throw std::invalid_argument("expected positive slots per segment");
        } else if (key == "--expert-swaps") {
            o.host.swaps = number<int>(value);
            if (!o.host.swaps) throw std::invalid_argument("expected positive swaps per round");
        } else if (key == "--expert-ram-mib") {
            const auto mib = number<uint64_t>(value);
            if (!mib || mib > (UINT64_MAX >> 20)) throw std::invalid_argument("invalid per-segment RAM budget");
            o.host.budget = mib << 20;
        } else if (key == "--expert-profile") {
            profile = value;
            if (profile.empty()) throw std::invalid_argument("empty expert profile");
        } else if (key == "--calibrated-profile") {
            if (!calibrated.empty() || !*value) throw std::invalid_argument("expected one calibrated profile");
            calibrated = value;
        } else if (key == "--super" || key == "--tail-super") {
            auto& cap = key == "--super" ? o.layer.head_cap : o.layer.tail_cap;
            cap = number<int64_t>(value);
            if (!cap) throw std::invalid_argument("empty super-chunk");
        } else if (key == "--frame-bytes") {
            o.fragments.frame = number<uint32_t>(value);
            if (!o.fragments.frame || o.fragments.frame > strata::program::wire::Plan::cap)
                throw std::invalid_argument("invalid frame size");
        } else if (key == "--fragment-fault") {
            o.fragments.fault = value;
            if (o.fragments.fault != "duplicate" && o.fragments.fault != "missing" &&
                o.fragments.fault != "cancel" && o.fragments.fault != "retry")
                throw std::invalid_argument("unknown fragment fault");
        } else if (key == "--fail-tail-pin") {
            if (std::string_view(value) == "tables") o.layer.fault = strata::prefill::PinFault::Tables;
            else if (std::string_view(value) == "rows") o.layer.fault = strata::prefill::PinFault::Rows;
            else throw std::invalid_argument("unknown pinned allocation fault");
        } else if (key == "--cut") o.cut = number<int64_t>(value);
        else if (key == "--loopback") o.port = number<uint16_t>(value);
        else if (key == "--session") o.session = value;
        else if (key == "--recover") o.scenario = value;
        else if (key == "--n") n = number<int64_t>(value);
        else if (key == "--dump") o.dump = value;
        else if (key == "--service-fault") {
            if (std::string_view(value) == "retry") o.service_fault = parity::ServiceFault::Retry;
            else if (std::string_view(value) == "closed") o.service_fault = parity::ServiceFault::Closed;
            else throw std::invalid_argument("unknown service fault");
        } else if (key == "--tokens" || key == "--eos-ids") {
            const auto ids = service::tokens(value, core::kCompiledGeometry.n_vocab);
            auto& dest = key == "--tokens" ? o.ids : o.service.eos;
            dest.insert(dest.end(), ids.begin(), ids.end());
        } else throw std::invalid_argument("unknown argument " + std::string(key));
    }
}

void validate_check(Options& o) {
    const bool network = o.port >= 0 && o.layer.head_cap;
    if (!o.layer.prefetch.empty() && (!o.check || !o.layer.head_cap || o.layer.fallback ||
        o.layer.fault != strata::prefill::PinFault::None || o.slots || network || o.windows))
        throw std::invalid_argument("--expert-prefetch requires --check --super without slots, fallback or faults");
    if (o.layer.head_cap || o.layer.tail_cap || o.layer.fallback || o.layer.fault != strata::prefill::PinFault::None) {
        if (!o.layer.tail_cap) o.layer.tail_cap = o.layer.head_cap;
        for (auto cap : {o.layer.head_cap, o.layer.tail_cap})
            if ((!o.check && !network) || !cap || o.chunk <= 0 || cap > o.base.max_context || cap % o.chunk)
                throw std::invalid_argument("layer check needs --check or --loopback, --super and whole chunks within context");
    }
}

void validate_serve(Options& o, int64_t n, const std::string& profile) {
    const bool network = o.port >= 0 && o.layer.head_cap;
    const bool layer_session = network && !o.scenario.empty();
    if (layer_session && (!o.fragments.fault.empty() || (o.scenario != "clean" && o.scenario != "reconnect" &&
                          o.scenario != "cancel-first" && o.scenario != "cancel")))
        throw std::invalid_argument("invalid layer-major recovery scenario");
    if ((o.serve && !o.fragments.fault.empty()) || (!network && (!o.fragments.fault.empty() || o.fragments.frame)) ||
        (network && (o.layer.fallback || o.layer.fault != strata::prefill::PinFault::None)))
        throw std::invalid_argument("fragment options require layer-major loopback without fallback");
    if (o.service.overlap_snapshot_check && (!o.serve || !o.service.reuse_checkpoint || !o.service.snapshot_views))
        throw std::invalid_argument("--overlap-snapshot-check requires --serve --reuse-checkpoint --snapshot-views");
    if (o.service.async_checkpoint_gdn && (!o.service.pin_checkpoint_gdn || !o.service.overlap_snapshot_check))
        throw std::invalid_argument("--async-checkpoint-gdn requires --pin-checkpoint-gdn --overlap-snapshot-check");
    if (o.service.measure_first_token && (!o.serve || !o.service.time_service))
        throw std::invalid_argument("--measure-first-token requires --serve --time-service");
    if (!o.serve && (!o.service.eos.empty() || o.service.defer_checks || o.service.fast_snapshot_crc ||
                     o.service.reuse_checkpoint || o.service.pin_checkpoint_gdn || o.service.snapshot_views || o.service.measure_prefill ||
                     o.service.measure_snapshot || o.service.time_service || o.service.measure_first_token ||
                     o.service.measure_verify_layers ||
                     o.service.overlap_snapshot_check || o.service_fault != parity::ServiceFault::None))
        throw std::invalid_argument("service options require --serve");
    if (o.service.pin_checkpoint_gdn && !o.service.reuse_checkpoint)
        throw std::invalid_argument("--pin-checkpoint-gdn requires --reuse-checkpoint");
    if (o.service.measure_verify_layers && !o.service.time_service)
        throw std::invalid_argument("--measure-verify-layers requires --time-service");
    if (o.serve && (o.port < 0 || n >= 0 || !o.ids.empty() || !o.scenario.empty()))
        throw std::invalid_argument("--serve needs --loopback and reads GEN requests instead of probe cases");
    const auto* dump = std::getenv("STRATA_ROUTE_DUMP");
    const bool gpu_service = o.serve && o.host.pcie;
    if (o.service.measure_verify_dma && (!gpu_service || !o.service.measure_verify_layers))
        throw std::invalid_argument("--measure-verify-dma requires --serve --expert-pcie --measure-verify-layers");
    if (o.service.expert_dma != ExpertDma::Blobs && !gpu_service)
        throw std::invalid_argument("expert DMA mode requires --serve --expert-pcie");
    if (gpu_service && (network || dump || o.host.time_experts || o.host.trace_experts || o.host.repeat_experts))
        throw std::invalid_argument("GPU expert service requires ordinary chunks without window diagnostics");
    if (o.host.pcie && !gpu_service && (!o.windows || !o.slots || o.host.loan || o.host.parity))
        throw std::invalid_argument("expert PCIe needs ordinary --serve or cached --windows without loan or parity");
    if (o.service.swap_retain_heat && (!o.serve || !o.host.swaps))
        throw std::invalid_argument("--expert-swap-retain-heat requires --serve with --expert-swaps");
    if (o.service.swap_multi && (!o.serve || !o.host.swaps))
        throw std::invalid_argument("--expert-swap-multi requires --serve with --expert-swaps");
    if (o.serve && o.host.swaps &&
        (!o.host.pcie || !o.slots || profile.empty() || o.host.loan || o.host.budget || o.host.swaps > o.slots))
        throw std::invalid_argument("service swaps require --expert-pcie with --expert-slots, --expert-profile and "
                                    "a limit within the slots, without RAM or loan");
}

void validate_windows(Options& o, int64_t n) {
    if (o.windows && (o.check || !o.cut || !o.dump.empty() || o.chunk != 512))
        throw std::invalid_argument("--windows needs a split and the default chunk, without --dump or --check");
    if ((o.host.budget || o.host.loan) && (!o.windows || !o.slots))
        throw std::invalid_argument("expert RAM and loans require cached --windows");
    if (o.host.swaps && !o.serve && (!o.windows || o.host.swaps > o.slots || o.host.loan || o.host.budget))
        throw std::invalid_argument("swaps require cached --windows, a per-segment limit <= slots, no RAM or loan");
    if (o.host.parity && (!o.windows || !o.slots || o.host.loan || o.host.budget || o.host.swaps ||
                          (n < 0 ? o.ids.size() != 1 : n != 1)))
        throw std::invalid_argument("expert parity requires one input and static cached --windows");
    const auto* dump = std::getenv("STRATA_ROUTE_DUMP");
    if (o.host.time_experts && (!o.host.pcie || dump))
        throw std::invalid_argument("--time-experts requires --expert-pcie without STRATA_ROUTE_DUMP");
    if (o.host.pin_experts && (!o.host.time_experts || !o.host.budget))
        throw std::invalid_argument("--pin-experts requires --time-experts with --expert-ram-mib");
    if ((o.host.trace_experts || o.host.repeat_experts) &&
        (!o.host.pcie || o.host.swaps || o.host.budget || o.host.time_experts || (o.host.trace_experts && o.host.repeat_experts) ||
         !dump || !*dump || n == 1 || (n < 0 && o.ids.size() == 1)))
        throw std::invalid_argument("choose one trace or repeat with static file-backed --expert-pcie, prefill and STRATA_ROUTE_DUMP");
}

void validate_calibrated(Options& o, const std::string& calibrated) {
    if (!calibrated.empty() && (o.serve || !o.host.pcie || !o.host.swaps || o.host.time_experts))
        throw std::invalid_argument("--calibrated-profile requires strict --windows --expert-pcie with --expert-swaps");
}

void validate_common(Options& o) {
    if ((o.port < 0 && (!o.session.empty() || !o.scenario.empty())) || (o.port >= 0 && (o.session.size() != 32 || !o.cut ||
        o.check || o.windows || !o.dump.empty() || o.chunk > 512)))
        throw std::invalid_argument("loopback needs a split, 32 hex session digits and chunk <= 512");
    if (o.base.pack.empty() || o.base.native_dense_gguf.empty() || o.base.ple_gguf.empty() || (o.check && !o.cut))
        throw std::invalid_argument("model paths and a valid cut are required (--check needs a split)");
    std::vector<strata::program::SegmentRange> plan;
    std::string err;
    if (o.cut && !strata::program::plan_ranges(core::kCompiledGeometry.n_layers, {o.cut}, plan, err))
        throw std::invalid_argument(err);
}

void select_static_cache(Options& o, const std::string& profile, const std::string& calibrated) {
    const bool gpu_service = o.serve && o.host.pcie;
    if (!(o.slots || !profile.empty())) return;
    std::string err;
    const auto& geometry = core::kCompiledGeometry;
    if ((!o.check && !o.windows && !gpu_service) || o.layer.head_cap || profile.empty() || !o.slots ||
        o.slots > std::min(o.cut, geometry.n_layers - o.cut) * geometry.n_expert)
        throw std::invalid_argument("static cache requires ordinary --check, --windows or GPU service, a profile and slots that fit both ranges");
    auto select = [&](const std::string& path, Ranking& selected) {
        int64_t requested;
        Ranking ranked;
        if (!core::read_expert_profile(path, geometry.n_layers, geometry.n_expert, ranked, requested, err))
            throw std::invalid_argument(err);
        int64_t remaining[] = {o.slots, o.slots};
        for (const auto& pair : ranked) {
            auto& left = remaining[pair.first >= o.cut];
            if (!left) continue;
            selected.push_back(pair);
            --left;
        }
        if (remaining[0] || remaining[1]) throw std::invalid_argument("not enough ranked experts in segment");
        if (o.host.budget) o.host.ranked = std::move(ranked);
    };
    select(profile, o.ranked);
    if (!calibrated.empty()) {
        select(calibrated, o.host.calibrated);
        if (o.ranked == o.host.calibrated) throw std::invalid_argument("identical initial placement");
        for (size_t index = 0; index < o.ranked.size(); ++index)
            if (o.ranked[index].first != o.host.calibrated[index].first)
                throw std::invalid_argument("calibrated profile changed slot layer");
    }
    o.staged.size = o.chunk;
}

void finalize_options(Options& o, int64_t n) {
    const bool network = o.port >= 0 && o.layer.head_cap;
    const bool layer_session = network && !o.scenario.empty();
    if (network && !o.fragments.frame) o.fragments.frame = strata::program::wire::Plan::cap;
    if (o.serve) {
        if (o.chunk < 1) throw std::invalid_argument("empty service chunk");
        if (o.service.eos.empty()) o.service.eos = {248044, 248046};
        o.service.expert_swaps = o.host.swaps;
        return;
    }
    if (o.ids.empty()) o.ids = {785, 2701, 9030, 525, 504};
    const auto period = (int64_t) o.ids.size();
    if (n < 0) n = period;
    if (n <= 0 || n > o.base.max_context || o.chunk <= 0 || o.chunk > o.base.max_context)
        throw std::invalid_argument("prompt or chunk outside segment context");
    if (network) {
        const auto rows = n - int(layer_session);
        const auto size = strata::prefill::lm_even_size(rows, o.chunk, std::min(o.layer.head_cap, o.layer.tail_cap));
        const auto part = o.fragments.frame / (core::kCompiledGeometry.hc_dim() * 4);
        if (rows < o.chunk || !part || size * 4 > o.fragments.frame ||
            (!o.fragments.fault.empty() && std::min(size, rows - size) <= 2 * part) ||
            (o.scenario == "reconnect" && std::min(size, rows) <= part))
            throw std::invalid_argument("invalid layer-major prompt, frame or fault layout");
        o.layer.size = size;
    }
    o.ids.resize((size_t) n);
    for (int64_t i = period; i < n; ++i) o.ids[i] = o.ids[i % period];
}

Options parse(int argc, char** argv) {
    Options o;
    std::string profile, calibrated;
    int64_t n = -1;
    parse_arguments(argc, argv, o, profile, calibrated, n);
    validate_check(o);
    validate_serve(o, n, profile);
    validate_windows(o, n);
    validate_calibrated(o, calibrated);
    validate_common(o);
    select_static_cache(o, profile, calibrated);
    finalize_options(o, n);
    return o;
}

}  // namespace
namespace strata::program::parity {

void CacheStats::report(const char* role) const {
    std::printf(",\"%s\":{\"slots\":%lld,\"fills\":%lld,\"fill_bytes\":%llu,\"fill_ns\":%llu,"
                "\"hits\":%lld,\"misses\":%lld,\"stream_bytes\":%llu,\"staging_ms\":%.6f,\"uploads\":[",
                role, (long long) slots, (long long) fills, (unsigned long long) fill_bytes,
                (unsigned long long) fill_ns, (long long) hits, (long long) misses,
                (unsigned long long) stream_bytes, staging_ms);
    for (size_t index = 0; index < uploads.size(); ++index)
        std::printf("%s%lld", index ? "," : "", (long long) uploads[index]);
    std::printf("]}");
}

bool StaticExperts::fill(LayerSegment& seg, const Ranking& ranked, int64_t slots, CacheStats& stats, std::string& err) {
    const auto& geometry = seg.geometry();
    const auto& layout = strata::kernels::cpu::expert_layout();
#if defined(STRATA_HAVE_Q4S)
    if (layout.sk) return fail(err, "static check requires layer-sized experts");
#endif
    const strata::program::SegmentRange range{seg.layer_begin(), seg.layer_end()};
    std::vector<int64_t> sizes;
    residency.assign(geometry.n_layers * geometry.n_expert, core::kNotResident);
    for (const auto& pair : ranked) {
        if (!range.contains(pair.first)) continue;
        selected.push_back(pair);
        sizes.push_back((int64_t) layout.blob_bytes(pair.first));
    }
    if ((int64_t) selected.size() != slots) return fail(err, "wrong number of ranked experts in segment");
    if (!cache.open_sized(sizes, geometry.n_layers, geometry.n_expert, err)) return false;
    const auto start = parity::Clock::now();
    for (auto [layer, expert] : selected) {
        const auto slot = cache.admit(layer, expert);
        if (slot != cache.fills()) return fail(err, "duplicate or refused expert slot");
        if (!cache.fill_slot_blocking(slot, seg.experts()->blob(layer, expert), err, sizes[slot])) return false;
        residency[layer * geometry.n_expert + expert] = slot;
        stats.fill_bytes += sizes[slot];
    }
    stats.fill_ns = parity::elapsed_ns(start);
    stats.slots = cache.slots();
    stats.fills = cache.fills();
    return (cache.resident() == slots && stats.fills == slots) || fail(err, "incomplete static cache");
}

bool StaticExperts::verify(LayerSegment& seg, std::string& err) {
    for (auto [layer, expert] : selected) {
        const auto slot = residency[layer * seg.geometry().n_expert + expert];
        const auto* blob = seg.experts()->blob(layer, expert);
        if (!blob || cache.slot_of(layer, expert) != slot) return fail(err, "invalid static expert mapping");
        if (!cache.verify_slot(slot, blob, err, strata::kernels::cpu::expert_layout().blob_bytes(layer))) return false;
    }
    return true;
}

// Keep the original --dump checksum (including its historical offset basis).
uint64_t residual_checksum(std::span<const float> data, uint64_t hash) {
    for (auto byte : std::as_bytes(data)) hash = (hash ^ (uint8_t) byte) * 1099511628211ull;
    return hash;
}

RowObserver record(Rows& rows, int64_t base) {
    return [&rows, base](const float* r, int64_t count, int64_t pos, std::string& e) {
        return rows.append(pos - base, count, [r](float* dst, size_t bytes) {
            return cudaMemcpy(dst, r, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
        }, e);
    };
}

// The checkpoint packs by local ordinal. Re-key by actual source layer, excluding
// the spare QSA of a GDN-only range and the unused PLE allocation on the tail.
bool capture(LayerSegment& seg, const std::vector<int64_t>& ids, Result& out, std::string& err,
             SnapshotCapture* snapshot) {
    auto* detail = snapshot ? snapshot->detail : nullptr;
    auto started = detail ? Clock::now() : Clock::time_point{};
    auto lap = [&started] {
        const auto now = Clock::now();
        return elapsed_ns(std::exchange(started, now), now);
    };
    const auto& g = seg.geometry();
    const auto& ss = seg.session();
    const int64_t n = (int64_t) ids.size();
    core::ConversationStateSizes z;
    core::ConversationCheckpoint scratch;
    auto& cp = snapshot && snapshot->reuse ? snapshot->saved : scratch;
    cp.dev_tag = 0;
    cp.ids.clear();
    cp.ids.reserve(ids.size());
    for (auto id : ids) cp.ids.push_back(static_cast<int32_t>(id));
    if (!core::conversation_session_sizes(g, ss, z, err)) return false;
    auto* gdn_read = snapshot ? snapshot->gdn_read : nullptr;
    if (gdn_read && (!snapshot->gdn_pin || !snapshot->deferred || seg.layer_begin() != 0))
        return fail(err, "separate GDN read requires a pinned head snapshot with deferred hashing");
    if (snapshot && snapshot->gdn_pin) {
        if (!snapshot->reuse) return fail(err, "checkpoint GDN pin requires persistent storage");
        if (!snapshot->gdn_pin->prepare(cp.gdn, z.gdn, err)) return false;
    }
    // Stage-owned persistent K/V (windowed snapshots): one entry per QSA layer, indexed by the
    // capture loop's qi.  F02/F03 and state checks pass no snapshot and keep the local buffer.
    auto* reuse_kv = snapshot ? snapshot->reuse_kv : nullptr;
    if (reuse_kv && reuse_kv->size() != (size_t) ss.qsa_alloc) reuse_kv->resize((size_t) ss.qsa_alloc);
    if (detail) detail->prep_ns += lap();
    const bool saved = gdn_read ? gdn_read->save_remaining(cp, ss, g, err)
                                : core::conversation_checkpoint_save(cp, ss, g, err);
    if (detail) detail->save_ns += lap();
    if (!core::conversation_checkpoint_join(cp.gdn.data())) return fail(err, "checkpoint copy failed");
    if (detail) detail->join_ns += lap();
    if (!saved || !core::conversation_checkpoint_validate(cp, ss, g, err)) return false;
    if (detail) detail->validate_ns += lap();
    size_t gi = 0, qi = 0;
    for (int64_t l = seg.layer_begin(); l < seg.layer_end(); ++l) {
        auto add = [&](const char* name, const uint8_t* p, size_t len) {
            capture_field(out, snapshot, l, name, {p, len});
        };
        if (l == 1) {
            if (!ss.ple.ready() || cp.ple.empty() || ss.ple_prev[0] != (n < 2 ? -1 : ids[n - 2]) ||
                ss.ple_prev[1] != (n ? ids.back() : -1)) return fail(err, "inconsistent PLE history or previous IDs");
            add("ple", cp.ple.data(), cp.ple.size());
            add("ple_prev", reinterpret_cast<const uint8_t*>(ss.ple_prev), sizeof(ss.ple_prev));
        }
        if (!core::is_qsa_layer(g, l)) {
            if (gi >= (size_t) ss.gdn_alloc) return fail(err, "missing GDN layer");
            const size_t bytes = z.gdn / ss.gdn_alloc;
            add("gdn", cp.gdn.data() + gi * bytes, bytes);
            ++gi;
            continue;
        }
        if (qi >= (size_t) ss.qsa_alloc) return fail(err, "missing QSA layer");
        const auto& st = ss.qsa_states[ss.qsa_ord0 + qi];
        if (st.kv_mode || st.shared_kv || core::qsa_kv_format(st) != strata::kernels::kKvF16)
            return fail(err, "segment comparison requires non-streamed FP16 KV");
        core::ConversationKv local_kv;
        core::ConversationKv& kv = reuse_kv ? (*reuse_kv)[qi] : local_kv;
        if (n) {
            if (detail) started = Clock::now();
            if (!core::conversation_kv_save(kv, st, g, n, true, err)) return false;
            if (detail) detail->kv_save_ns += lap();
            // A persistent image enters reuse only after the saved layout and part sizes match the
            // geometry this window expects; a mismatch drops the entry and fails closed.
            if (reuse_kv && !core::conversation_kv_validate(kv, st, g, n, true, err)) {
                (*reuse_kv)[qi] = {};
                return false;
            }
            if (detail) {
                detail->validate_ns += lap();
                detail->kv_read_bytes += kv.k.size() + kv.v.size() + kv.pooled.size();
                detail->pooled_bytes += kv.pooled.size();
            }
            if (snapshot && snapshot->deferred) {
                if (!reuse_kv) return fail(err, "deferred snapshot hash requires persistent KV buffers");
                LiveKvSpan k_span, v_span;
                if (!live_kv_geometry(kv.k, kv, n, k_span, err) || !live_kv_geometry(kv.v, kv, n, v_span, err))
                    return false;
                SnapshotHashOp op;
                op.streamed_kv = true;
                op.layer = l;
                op.kv = &kv;
                op.n = n;
                snapshot->deferred->push_back(op);
            } else if (snapshot && snapshot->direct) {
                // snapshot-views: hash live K/V/pooled straight from the saved buffers, no host tensors.
                if (!snapshot->stream_kv(l, kv, n, err)) return false;
            } else {
                if (detail) started = Clock::now();
                for (const auto* pool : {&kv.k, &kv.v}) {
                    out.state.push_back({l, pool == &kv.k ? "K" : "V", {}});
                    if (!parity::live_kv(*pool, kv, n, out.state.back().bytes, err)) return false;
                    if (detail) detail->kv_live_bytes += out.state.back().bytes.size();
                }
                if (detail) detail->live_kv_ns += lap();
                out.state.push_back({l, "pooled", std::vector<uint8_t>(kv.pooled.size())});
                if (!kv.pooled.read(out.state.back().bytes.data(), 0, kv.pooled.size())) return fail(err, "missing pooled rows");
                if (detail) detail->pooled_ns += lap();
            }
        }
        add("tail", cp.tails.data() + qi * z.tail, z.tail);
        add("dead", cp.dead.data() + qi * z.dead, z.dead);
        add("block_pos", cp.block_pos.data() + qi * z.block_pos, z.block_pos);
        ++qi;
    }
    if (gi != (size_t) ss.gdn_alloc) return fail(err, "unexpected GDN layer count");
    if (snapshot && !snapshot->reuse) snapshot->saved = std::move(scratch);
    return true;
}

// Use the serving driver's native final mix and projection, with the last prompt row consumed once.
bool project(LayerSegment& last, Result& out, std::string& err) {
    const auto* head = last.output_head();
    const auto* wo = last.weights().find("output.weight");
    if (!head || !wo || wo->ne1 <= 0) return fail(err, "missing output head");
    const auto stream = static_cast<cudaStream_t>(last.stream());
    const auto& block = last.session().block;
    const auto& rows = out.output;
    out.logits.resize((size_t) wo->ne1);
    const auto bytes = out.logits.size() * sizeof(float);
    core::DeviceArena dev(bytes, head->device());
    if (cudaMemcpyAsync(block.R, rows.data.data() + (rows.n - 1) * rows.width, rows.width * sizeof(float),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) return fail(err, "last row upload failed");
    if (!core::lm_head_mix(last.weights(), last.geometry(), block, stream, err) ||
        !head->run(block.mixed, static_cast<float*>(dev.base()), stream, err)) return false;
    if (cudaMemcpyAsync(out.logits.data(), dev.base(), bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) return fail(err, "logits copy failed");
    return out.predict(err);
}

}  // namespace strata::program::parity
namespace {
using parity::project;

// Finish both Prefills before dropping a segment. Check the surviving mapping with
// a real copy, as a pointer comparison alone cannot detect a prematurely closed view.
bool check_close(LayerSegment& drop, LayerSegment& keep, std::string& err) {
    auto* src = keep.experts();
    const int64_t layer = keep.layer_begin();
    std::vector<uint8_t> before((size_t) strata::kernels::cpu::expert_layout().blob_bytes(layer));
    auto after = before;
    if (before.empty() || !src->copy_blob(layer, 0, before.data())) return fail(err, "expert read before close");
    const auto* embed = core::native_embed();
    drop.close();
    drop.close();
    if (drop.is_open() || drop.experts() || drop.stream() || drop.handoff().valid() || drop.output_head() ||
        !keep.is_open() || !keep.stream() || !keep.handoff().valid() || keep.experts() != src ||
        !keep.open_experts(err) || keep.experts() != src ||
        (keep.layer_begin() == 0 ? (!embed || core::native_embed() != embed) : core::native_embed() != nullptr) ||
        !src->copy_blob(layer, 0, after.data()) || before != after)
        return fail(err, "segment isolation failed after closing layer " + std::to_string(drop.layer_begin()));
    // The process-wide startup stays installed while a segment survives; closing the other one must not
    // change a native switch, the RoPE configuration or the expert layout.
    std::string state_err;
    if (!keep.check_process_startup(state_err)) return fail(err, "process startup state: " + state_err);
    return true;
}

bool run(Options& o, Path path, Result& out, std::string& err, bool control = false) {
    const int64_t n = (int64_t) o.ids.size();
    const bool split = path != Path::Whole;
    LayerSegment head, tail;
    auto open = [&](LayerSegment& seg, int64_t lo, int64_t hi) {
        SegmentOptions opts = o.base;
        opts.layer_begin = lo;
        opts.layer_end = hi;
        return seg.open(opts, err) && seg.open_experts(err);
    };
    if (!open(head, 0, split ? o.cut : -1) || (split && !open(tail, o.cut, -1))) return false;
    for (auto id : o.ids) if (id >= head.geometry().n_vocab) return fail(err, "token outside the embedding");
    if (split && (head.experts() == tail.experts() || head.experts()->blob(o.cut, 0) ||
                  tail.experts()->blob(o.cut - 1, 0))) return fail(err, "expert ownership violation");
    {
        auto& layer = o.layer;
        parity::LayerCheck::Trace trace, tail_trace;
        std::vector<std::vector<int32_t>> routes;
        std::optional<StaticExperts> head_cache, tail_cache;
        const bool cached = o.slots && split && !control;
        if (cached) {
            o.head = o.tail = {};
            if (!head_cache.emplace().fill(head, o.ranked, o.slots, o.head, err) ||
                !tail_cache.emplace().fill(tail, o.ranked, o.slots, o.tail, err)) return false;
        }
        PrefillDiag diag_first, diag_second;
        Prefill first, second;
        first.set_diag(&diag_first);
        second.set_diag(&diag_second);
        auto* sample = path == Path::External && !layer.prefetch.empty() ? &layer.prefetch.back() : nullptr;
        if (sample) diag_first.lm_prefetch = diag_second.lm_prefetch = sample->mode;
        auto& last = split ? second : first;
        first.set_stage(0, head.layer_end(), path == Path::Native ? &second : nullptr);
        if (split) second.set_stage(o.cut, -1, nullptr);
        Prefill::ExternalHandoff ordinary = [&](const float* rows, int64_t count, int64_t pos, std::string& e) {
            if (pos != out.output.next || count <= 0 || count != std::min(o.chunk, n - pos))
                return fail(e, "non-contiguous external handoff");
            second.set_external_rows(rows, n <= o.chunk);
            return second.run(o.ids.data() + pos, count, pos, e);
        };
        if (path == Path::External) first.set_external_handoff(ordinary);
        auto init = [&](Prefill& p, LayerSegment& s, const std::optional<StaticExperts>& local) {
            return p.init(s.weights(), s.geometry(), s.session(), s.experts(), local ? &local->cache : nullptr,
                          local ? local->residency.data() : nullptr, o.chunk, s.stream(), err);
        };
        // Diagnostics are installed before init so M7's incompatible combinations are refused there.
        if (o.slots) {
            diag_first.on_layer = [&](auto&& item) { trace.push_back(std::move(item)); };
            diag_first.observe |= PrefillDiag::ObserveStaged;
            if (split) {
                diag_second.on_layer = [&](auto&& item) { tail_trace.push_back(std::move(item)); };
                diag_second.observe |= PrefillDiag::ObserveStaged;
            }
        }
        if (o.check) {
            auto& last_diag = split ? diag_second : diag_first;
            last_diag.observe_before_layer = o.cut;
            last_diag.on_layer_rows = record(out.boundary);
        }
        if (!init(first, head, head_cache) || (split && !init(second, tail, tail_cache))) return false;
        if (layer.head_cap && path == Path::External) {
            first.set_external_handoff([](const float*, int64_t, int64_t, std::string& e) {
                return fail(e, "unexpected ordinary handoff during the external layer walk");
            });
            if (layer.fault != strata::prefill::PinFault::None) diag_second.set_pin_fault(layer.fault);
            if (!layer.prepare(first, second, n, o.cut, o.chunk, err) ||
                (layer.size && !layer.reject(first, second, n, o.cut, o.chunk, err))) return false;
            if (!layer.size) first.set_external_handoff(ordinary);
        }
        if (layer.size) {
            if (!diag_first.on_layer) diag_first.on_layer = [&](auto&& item) { trace.push_back(std::move(item)); };
            diag_first.observe |= PrefillDiag::ObserveLayerMajor;
            if (split) {
                if (!diag_second.on_layer) diag_second.on_layer = [&](auto&& item) { tail_trace.push_back(std::move(item)); };
                diag_second.observe |= PrefillDiag::ObserveLayerMajor;
            }
        } else if (layer.head_cap) {
            routes.resize(head.geometry().n_layers);
            first.on_routes = [&](int64_t source, const int32_t* ids, int64_t count) {
                auto& dest = routes.at(source);
                dest.insert(dest.end(), ids, ids + count);
            };
            if (split) second.on_routes = first.on_routes;
        }
        last.on_chunk = [&, copy = record(out.output)](const float* data, int64_t count, int64_t pos, std::string& e) {
            if (layer.size) {
                const bool middle = pos + count < n && (pos + count) % layer.size;
                if (middle != last.layer_major_mid()) return fail(e, "wrong layer-major checkpoint boundary");
            }
            return copy(data, count, pos, e);
        };
        // Only the external path re-enters the head at nonzero positions. Keep the
        // original single/multi-chunk property identical across all three paths.
        const bool timed = o.slots && path == Path::External;
        const auto head_before = sample ? head.expert_storage().file_bytes : 0;
        const auto tail_before = sample ? tail.expert_storage().file_bytes : 0;
        const auto start = timed || sample ? parity::Clock::now() : parity::Clock::time_point{};
        if (layer.size && path == Path::External) {
            if (!layer.walk(first, second, head, tail, o.ids, out, err)) return false;
        } else {
            const int64_t step = o.check && path == Path::External ? o.chunk : n;
            for (int64_t pos = 0; pos < n; pos += step) {
                const auto count = std::min(step, n - pos);
                if (!layer.size) first.force_chunk(o.chunk, n <= o.chunk, false);
                if (!first.run(o.ids.data() + pos, count, pos, err)) return false;
                if (out.output.next != pos + count || (o.check && out.boundary.next != pos + count))
                    return fail(err, "incomplete chunk at " + std::to_string(pos));
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) return fail(err, "prefill sync failed");
        if (timed) (control ? o.control_ns : o.cached_ns) = parity::elapsed_ns(start);
        if (sample) {
            sample->walk_ns = parity::elapsed_ns(start);
            sample->head.file_bytes = head.expert_storage().file_bytes - head_before;
            sample->tail.file_bytes = tail.expert_storage().file_bytes - tail_before;
        }
        auto actual = [&](const Prefill& p) {
            const auto& s = p.stats();
            return s.chunk_major_rows == (layer.size ? 0 : n) && s.tokens == n && s.chunks == (n + o.chunk - 1) / o.chunk &&
                   !s.experts_cpu && (cached || !s.experts_resident) && (!layer.size || !s.experts_dma);
        };
        if (!actual(first) || !actual(last)) return fail(err, "unexpected prefill mode, rows or expert placement");
        if (o.slots) {
            auto check = [&](LayerSegment& seg, Prefill& prompt, parity::LayerCheck::Trace& records,
                             std::optional<StaticExperts>& local, CacheStats& stats) {
                const auto& measured = prompt.stats();
                const auto map = local ? std::span<const int32_t>(local->residency) : std::span<const int32_t>();
                if (!o.staged.check(records, split, n, measured.experts_streamed, err, seg.layer_begin(),
                                    seg.layer_end(), map, measured.experts_resident)) return false;
                if (control) return true;
                stats.hits = measured.experts_resident;
                stats.misses = measured.experts_streamed;
                stats.staging_ms = measured.ms_experts_host;
                stats.uploads.resize(seg.layer_end() - seg.layer_begin());
                for (const auto& record : split ? records : o.staged.reference) {
                    stats.uploads[record.layer - seg.layer_begin()] += record.uploads.size();
                    for (const auto& upload : record.uploads) stats.stream_bytes += upload.second;
                }
                return !local || local->verify(seg, err);
            };
            if (!check(head, first, trace, head_cache, split ? o.head : o.baseline) ||
                (split && !check(tail, second, tail_trace, tail_cache, o.tail))) return false;
        }
        if (layer.size) {
            trace.insert(trace.end(), std::make_move_iterator(tail_trace.begin()), std::make_move_iterator(tail_trace.end()));
            const auto streamed = first.stats().experts_streamed + (split ? second.stats().experts_streamed : 0);
            const bool compare = path != Path::External || (sample && sample->mode != strata::prefill::LmPrefetch::Demand);
            if (!layer.check(trace, compare, n, streamed, err)) return false;
            if (sample && !sample->account(compare ? trace : layer.reference, o.cut, err)) return false;
        } else if (layer.head_cap) {
            for (const auto& ids : routes)
                if ((int64_t) ids.size() != n * head.geometry().n_expert_used) return fail(err, "fallback routing incomplete");
            if (path == Path::External) layer.chunk_routes = std::move(routes);
            else if (routes != layer.chunk_routes) return fail(err, "fallback routing mismatch");
        }
    }
    if (!out.complete(err)) return false;
    if (!o.check) return true;
    // In both split paths capture the survivor only AFTER closing the other stage.
    // The native chain drops its tail first, so put the head's records back in source order.
    if (path == Path::Native) {
        if (!capture(tail, o.ids, out, err) || !project(tail, out, err) || !check_close(tail, head, err)) return false;
        const auto split_at = out.state.size();
        if (!capture(head, o.ids, out, err)) return false;
        std::rotate(out.state.begin(), out.state.begin() + split_at, out.state.end());
    } else {
        if (!capture(head, o.ids, out, err)) return false;
        if (split && (!check_close(head, tail, err) || !capture(tail, o.ids, out, err))) return false;
        if (!project(split ? tail : head, out, err)) return false;
    }
    // One GDN image per recurrent layer, K/V and four indexer arrays per QSA, plus PLE and its two IDs.
    const auto& g = core::kCompiledGeometry;
    if (out.state.size() != (size_t) (g.n_gdn_layers() + 6 * g.n_qsa_layers() + 2))
        return fail(err, "incomplete source-layer state");
    return true;
}

// The probe owns one matrix case per process: these process-wide switches are deliberately set
// once and not restored, because the process exits after this case.
void fixed_settings(const parity::LayerCheck& layer, bool cache_windows) {
    auto set = [](const char* key, const char* value) {
#if defined(_WIN32)
        const int rc = _putenv_s(key, value);
#else
        const int rc = setenv(key, value, 1);
#endif
        if (rc != 0) throw std::runtime_error(std::string("cannot set ") + key);
    };
    for (auto key : {"STRATA_PREFILL_CPU_SHARE", "STRATA_PF_R16", "STRATA_CKPT_ASYNC", "STRATA_ROPE_TABLE", "STRATA_KVA"})
        set(key, "0");
    set("STRATA_PREFILL_LAYER_MAJOR", layer.head_cap ? "1" : "0");
    if (cache_windows) {
        for (auto key : {"STRATA_VERIFY_ALL_RESIDENT", "STRATA_VERIFY_LAYER_AR", "STRATA_VERIFY_DEVICE_PLAN",
                         "STRATA_VERIFY_DEVICE_HITS", "STRATA_ROUTE_TAIL_SKIP"}) set(key, "0");
    }
    if (layer.head_cap) {
        set("STRATA_PREFILL_LM_TOKENS", std::to_string(std::min(layer.head_cap, layer.tail_cap)).c_str());
        set("STRATA_PREFILL_LM_EVEN", "1");
        set("STRATA_PREFILL_LM_FORCE", "0");
        set("STRATA_LM_PREFETCH", "0");
        if (!layer.prefetch.empty()) {
            set("STRATA_STAGER_THREADS", "8");
            set("STRATA_STAGER_RING", "32");
            set("STRATA_STAGER_BATCH", "4");
            set("STRATA_MMQ_TIER_SORT", "0");
        }
    }
}
}  // namespace

int main(int argc, char** argv) try {
    auto o = parse(argc, argv);
    fixed_settings(o.layer, (o.windows && o.slots) || o.host.pcie);
    if (o.port >= 0 && (o.serve || !o.layer.head_cap || !o.scenario.empty())) {
        parity::loopback(o.base, o.cut, o.ids, o.chunk, o.session, (uint16_t) o.port, o.scenario, o.service,
                         o.service_fault, o.layer.head_cap ? &o.layer : nullptr, o.fragments.frame,
                         o.host.pcie ? &o.ranked : nullptr);
        return 0;
    }
    if (o.windows) {
        parity::check_windows(o.base, o.cut, o.ids, o.ranked, o.slots, o.host);
        return 0;
    }
    const auto& g = core::kCompiledGeometry;
    const int64_t n = (int64_t) o.ids.size();
    const auto execute = [&](Path path, const Result* ref = nullptr, bool control = false) {
        Result result(n, o.chunk, g.hc_dim(), o.check);
        std::string err;
        if (!run(o, path, result, err, control) || (ref && !parity::compare(*ref, result, err))) {
            if (control) throw std::runtime_error("uncached external: " + err);
            if (path == Path::External && !o.layer.prefetch.empty())
                throw std::runtime_error(std::string(o.layer.prefetch.back().name()) + ": " + err);
            const char* name = path == Path::Whole ? "whole" : path == Path::Native ? "native" : "external";
            throw std::runtime_error(std::string(name) + ": " + err);
        }
        return result;
    };
    if (o.port >= 0) {
        const auto session = parity::session_id(o.session);
        std::optional<Result> reference;
        if (o.port) {
            o.check = true;
            const auto planned = o.layer.size;
            reference = execute(Path::External);
            if (o.layer.size != planned) throw std::runtime_error("reference cannot admit the requested layout");
            execute(Path::Whole, &*reference);
        }
        parity::layer_loopback(o.base, o.cut, o.ids, o.chunk, session, uint16_t(o.port), o.fragments, o.layer,
                               reference ? &*reference : nullptr);
        return 0;
    }
    auto result = execute(!o.layer.head_cap && (o.check || !o.cut) ? Path::Whole : Path::External);
    if (o.check) {
        if (!o.layer.prefetch.empty()) {
            for (auto mode : {strata::prefill::LmPrefetch::All, strata::prefill::LmPrefetch::Previous}) {
                o.layer.prefetch.push_back({mode});
                execute(Path::External, &result);
            }
        }
        execute(Path::Native, &result);
        if (o.slots) execute(Path::External, &result, true);
        execute(o.layer.head_cap ? Path::Whole : Path::External, &result);
    }
    const auto& data = result.output.data;
    if (!o.dump.empty()) {
        std::ofstream file(o.dump, std::ios::binary);
        file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
        file.close();
        if (!file) throw std::runtime_error("cannot write " + o.dump);
    }
    std::printf("{\"event\":\"prefill\",\"ok\":true,\"cut\":%lld,\"chunk\":%lld,\"n\":%lld,\"hlen\":%llu,"
                "\"mode\":\"%s\",\"checked\":%s,\"chunks\":%lld,\"layers\":%lld",
                (long long) o.cut, (long long) o.chunk, (long long) n, (unsigned long long) parity::residual_checksum(data),
                o.layer.size ? "layer_major" : "chunk_major",
                o.check ? "true" : "false", (long long) ((n + o.chunk - 1) / o.chunk), (long long) g.n_layers);
    if (o.check) std::printf(",\"boundary_rows\":%lld,\"state_tensors\":%zu,\"vocab\":%zu,\"greedy\":%lld",
                             (long long) result.boundary.next, result.state.size(), result.logits.size(), (long long) result.greedy);
    if (o.layer.head_cap) o.layer.report();
    if (o.slots) {
        std::printf(",\"control_ns\":%llu,\"cached_ns\":%llu", (unsigned long long) o.control_ns,
                    (unsigned long long) o.cached_ns);
        o.baseline.report("uncached");
        o.head.report("head");
        o.tail.report("tail");
    }
    std::puts("}");
    return 0;
} catch (const std::invalid_argument& e) {
    usage();
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
} catch (const std::exception& e) {
    std::fprintf(stderr, "segment_prefill_probe: %s\n", e.what());
    std::puts("{\"ok\":false}");
    return 1;
}
