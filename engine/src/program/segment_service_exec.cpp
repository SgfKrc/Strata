#include "segment_service_exec.hpp"
#include "../core/conversation_copy.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <thread>
#include <utility>

namespace strata::program::parity {

namespace {

struct SnapshotOverlap {
    struct Result {
        uint64_t state = 0;
        uint32_t crc = 0;
        uint64_t gdn_read_ns = 0, hash_ns = 0, crc_ns = 0, crc_bytes = 0, live_kv_bytes = 0;
        bool ok = false;
        std::string err;
        Clock::time_point finished{};
    };

    std::vector<SnapshotHashOp> ops;
    // Capture-time copy of the session's two PLE history IDs: a self-committing verifier
    // may advance the live session while the worker hashes, so the worker reads this copy.
    std::array<int32_t, 2> ple_prev{};
    uint64_t seed = 0;
    uint64_t prefix_ns = 0, wait_ns = 0;
    Result result;
    std::thread worker;

    SnapshotOverlap() = default;
    SnapshotOverlap(const SnapshotOverlap&) = delete;
    SnapshotOverlap& operator=(const SnapshotOverlap&) = delete;
    ~SnapshotOverlap() {
        if (worker.joinable()) worker.join();
    }

    void launch(const core::ConversationCheckpoint& saved, decltype(&crc32c) crc_fn,
                const core::conversation_detail::CheckpointGdnRead* gdn_read) {
        worker = std::thread([this, &saved, crc_fn, gdn_read] {
            try {
                if (gdn_read) {
                    const auto reading = Clock::now();
                    if (!gdn_read->read(result.err)) {
                        result.finished = Clock::now();
                        return;
                    }
                    result.gdn_read_ns = elapsed_ns(reading);
                }
                const auto started = Clock::now();
                core::SessionIdentityBuilder state(seed);
                std::string error;
                uint64_t live = 0;
                for (const auto& op : ops) {
                    if (op.streamed_kv) {
                        if (!hash_snapshot_kv(state, op.layer, *op.kv, op.n, error, &live)) {
                            result.ok = false;
                            result.err = error;
                            result.finished = Clock::now();
                            return;
                        }
                    } else {
                        observe(state, op.layer, op.name, {op.data, op.size});
                    }
                }
                result.state = state.digest();
                const auto hashed = Clock::now();
                result.hash_ns = elapsed_ns(started, hashed);
                uint64_t bytes = 0;
                result.crc = checksum(saved, crc_fn, &bytes);
                result.crc_bytes = bytes;
                const auto done = Clock::now();
                result.crc_ns = elapsed_ns(hashed, done);
                result.live_kv_bytes = live;
                result.ok = true;
                result.finished = done;
            } catch (const std::exception& error) {
                result.ok = false;
                result.err = error.what();
                result.finished = Clock::now();
            } catch (...) {
                result.ok = false;
                result.err = "snapshot hash worker failed";
                result.finished = Clock::now();
            }
        });
    }

    void join() {
        if (!worker.joinable()) return;
        const auto started = Clock::now();
        worker.join();
        wait_ns += elapsed_ns(started);
    }
};

}  // namespace

bool GpuExperts::open(Plan& plan, LayerSegment& segment, const Ranking& ranking, const service::Options& options,
                      std::string& err) {
    swap_limit = options.expert_swaps;
    swap_multi = options.swap_multi;
    if (swap_limit < 0 || (swap_limit > 0 && ranking.empty()) || (swap_multi && !swap_limit)) {
        err = "service swaps require static slot experts";
        return false;
    }
    plan.expert_pcie = true;
    if (!ranking.empty()) {
        plan.expert_slots = uint32_t(ranking.size() / 2);
        core::SessionIdentityBuilder placement(0);
        for (const auto& [layer, expert] : ranking) {
            placement.i64("layer", layer);
            placement.i64("expert", expert);
        }
        plan.placement = placement.digest();
        if (!experts.fill(segment, ranking, plan.expert_slots, stats, err)) return false;
        if (swap_limit > stats.slots) {
            err = "service swap limit exceeds the segment slots";
            return false;
        }
    }
    initial_selected = experts.selected;
    before_prompt = segment.expert_storage().file_bytes;
    previous.uploads.resize(segment.layer_end() - segment.layer_begin());
    return true;
}

bool GpuExperts::swap_round(SegmentWindow& window, LayerSegment& segment, std::string& err) {
    // Probe contract: every false return is fatal. The queue/resolve pair, the host mirror and
    // the heat table may be partially updated, so callers must not reuse or retry this window.
    // The only cleanup here is rolling back a malformed queued batch before reporting it.
    if (!(swap_limit > 0) || !cache()) {
        err = "service swap: no static slot cache";
        return false;
    }
    const auto& geometry = segment.geometry();
    const auto count = geometry.n_expert;
    const auto layers = (size_t) geometry.n_layers;
    auto reject = [&](const std::string& why) {
        // Never let a rejected batch stay queued for the next window or request.
        std::string ignored;
        window.resolve_swaps(false, ignored);
        err = why;
        return false;
    };
    const auto before_file = segment.expert_storage().file_bytes;
    const auto started = Clock::now();
    if (!window.queue_swaps(swap_limit, err, swap_multi)) return false;
    const auto issue_ns = elapsed_ns(started);
    struct SwapRecord { int32_t layer, out_e, in_e, slot; };
    std::vector<SwapRecord> batch;
    batch.reserve(window.queued().size());
    uint64_t bytes = 0;
    for (const auto& swap : window.queued()) {
        const bool valid = swap.out_layer == swap.layer && swap.layer >= segment.layer_begin() &&
                           swap.layer < segment.layer_end() && swap.slot >= 0 &&
                           (size_t) swap.slot < experts.selected.size() && (size_t) swap.layer < layers &&
                           swap.out_e >= 0 && swap.out_e < count && swap.in_e >= 0 && swap.in_e < count &&
                           (size_t) swap.layer * count + swap.out_e < experts.residency.size() &&
                           (size_t) swap.layer * count + swap.in_e < experts.residency.size() &&
                           experts.selected[(size_t) swap.slot] == std::make_pair(swap.layer, swap.out_e) &&
                           experts.residency[(size_t) swap.layer * count + swap.in_e] == core::kNotResident;
        if (!valid) return reject("service swap: wrong replacement owner");
        batch.push_back({swap.layer, swap.out_e, swap.in_e, swap.slot});
        bytes += kernels::cpu::expert_layout().blob_bytes(swap.layer);
    }
    const auto mapping = window.swap_map_bytes();
    const auto publishing = Clock::now();
    if (!window.resolve_swaps(true, err, &swaps.wait_ns)) return false;
    swaps.publish_ns += elapsed_ns(publishing);
    for (const auto& swap : batch) {
        experts.selected[(size_t) swap.slot] = {swap.layer, swap.in_e};
        experts.residency[(size_t) swap.layer * count + swap.out_e] = core::kNotResident;
        experts.residency[(size_t) swap.layer * count + swap.in_e] = swap.slot;
    }
    const auto after_file = segment.expert_storage().file_bytes;
    if (after_file < before_file) {
        err = "service swap: source bytes moved backwards";
        return false;
    }
    ++swaps.rounds;
    swaps.fills += (int64_t) batch.size();
    swaps.bytes += bytes;
    swaps.map_bytes += mapping;
    swaps.file_bytes += after_file - before_file;
    swaps.issue_ns += issue_ns;
    stats.fills += (int64_t) batch.size();
    return true;
}

std::string GpuExperts::verify(const Plan& plan, LayerSegment& segment, const SegmentWindow& window,
                               unsigned executed) {
    windows += executed;
    std::string err;
    if (!window.check_dispatch(windows, err)) return err;
    const auto& dispatch = window.dispatch();
    const auto& current = *window.expert_dma();
    const auto after = segment.expert_storage();
    bool traffic = after.resident_bytes || after.ram_reads || before_prompt > before_decode ||
                   after.file_bytes < before_decode ||
                   after.file_bytes - before_decode != current.bytes - previous.bytes + swaps.file_bytes ||
                   (cache() && cache()->fills() != stats.fills);
    if (swap_limit > 0) {
        traffic = traffic || current.bytes < previous.bytes || current.uploads.size() != previous.uploads.size();
        if (!traffic)
            for (size_t index = 0; index < current.uploads.size(); ++index)
                traffic = traffic || current.uploads[index] < previous.uploads[index];
    }
    if (traffic) return "unexpected GPU expert traffic";
    view.placement = plan.placement;
    view.slots = stats.slots;
    view.fills = stats.fills;
    view.fill_bytes = stats.fill_bytes;
    view.fill_ns = stats.fill_ns;
    view.streamed = stats.misses;
    view.resident = stats.hits;
    view.prompt_file_bytes = before_decode - before_prompt;
    view.pcie_num = dispatch.pcie_num;
    view.gpu = dispatch.experts - entries;
    view.cpu = dispatch.multi_entries;
    view.cache_hits = dispatch.cache_hits - hits;
    view.bounce_bytes = current.pinned;
    view.gather_ns = current.gather_ns - previous.gather_ns;
    view.decode_dma_bytes = current.bytes - previous.bytes;
    view.decode_file_bytes = after.file_bytes - before_decode;
    view.decode_uploads.resize(current.uploads.size());
    for (size_t index = 0; index < current.uploads.size(); ++index)
        view.decode_uploads[index] = current.uploads[index] - previous.uploads[index];
    previous = current;
    entries = dispatch.experts;
    hits = dispatch.cache_hits;
    before_prompt = after.file_bytes;
    return {};
}

void Stage::reset() {
    check(window.restart(0, err) && segment.reset_session(err), err);
    // Request heat mode forgets only the heat table; cache slots and their residents persist.
    if (!swap_retain_heat) window.clear_heat();
    if (gpu) {
        gpu->swap_commits = 0;
        gpu->swaps = {};
        gpu->view.prompt_masks.clear();
    }
    history.clear();
    if (gdn_pin) check(gdn_pin->release(err), err);
    saved = {};
    snapshot_kv = {};
    base_state = saved_crc = 0;
    commits = chunks = cancels = timeouts = 0;
    state_checks = state_check_ns = client_ack_ns = 0;
    verify_ns = commit_ns = 0;
    first_init_prompt_ns = first_prefill_run_ns = first_begin_windows_ns = 0;
    verify_first2_ns[0] = verify_first2_ns[1] = 0;
    verify_first2_calls = 0;
    first_prefill_hello_ns = first_prefill_head_ns = first_prefill_drain_ns = 0;
    first_token_time = {};
    window.reset_verify_layer_timers();
    wait_start_ms = host_start_ms = 0;
    fit = uploads = 0;
    prefill_bytes = 0;
    layer_flow.clear();
    boundary = hlen = 0;
    head_routes = tail_routes = interrupted_pos = interrupted_rows = 0;
    trace.clear();
    snapshot = {};
    gap_epoch = 0;
    gap_role = "none";
    stop_pos.reset();
    if (hooks.on_reset) hooks.on_reset(*this);
}

void Stage::prepare_swaps() {
    if (!gpu || !gpu->swap_limit) return;
    if (!commits || commits % (unsigned) kSwapInterval != 0 || gpu->swap_commits == commits) return;
    check(gpu->swap_round(window, segment, err), err);
    gpu->swap_commits = commits;
}

uint64_t Stage::digest(bool before_window) {
    if (!state_tracking) return 0;
    const auto started = Clock::now();
    core::SessionIdentityBuilder state(prefix(history));
    SnapshotCapture target{saved, reuse_checkpoint, before_window && snapshot_views ? &state : nullptr,
                           &snapshot_kv};
    if (before_window && measure_snapshot) target.detail = &snapshot.detail;
    if (before_window && gdn_pin) target.gdn_pin = &gdn_pin.value();
    const auto reading = Clock::now();
    Result got(0, 1, 1, false);
    check(capture(segment, history, got, err, before_window ? &target : nullptr), err);
    const auto captured = Clock::now();
    if (!target.direct) {
        for (const auto& tensor : got.state) observe(state, tensor);
    }
    const auto value = state.digest();
    const auto hashed = Clock::now();
    ++state_checks;
    state_check_ns += elapsed_ns(started, hashed);
    if (before_window) {
        snapshot.read_ns += elapsed_ns(reading, captured) - target.copy_ns - target.hash_ns;
        snapshot.copy_ns += target.copy_ns;
        snapshot.hash_ns += elapsed_ns(started, reading) + target.hash_ns + elapsed_ns(captured, hashed);
        snapshot.copy_bytes += target.copy_bytes;
        snapshot.view_bytes += target.view_bytes;
        if (target.detail) {
            for (const auto* field : checkpoint_fields(saved)) target.detail->checkpoint_bytes += field->size();
        }
    }
    return value;
}

namespace {

struct GapTraceLog {
    bool enabled = false;
    bool routes = false;
    std::FILE* out = nullptr;
};

// STRATA_GAP_TRACE=1: one JSON line per service request and per saved window checkpoint.
// Read once at process start.  Default off: the log is never opened and every call below is a
// branch-only no-op.  Lines go to STRATA_GAP_TRACE_FILE (append) when set, otherwise stderr;
// each line is flushed so a crash or fatal window keeps the windows already logged.
const GapTraceLog kGapTrace = [] {
    GapTraceLog trace;
    const char* on = std::getenv("STRATA_GAP_TRACE");
    if (on == nullptr) return trace;
    trace.routes = std::strcmp(on, "routes") == 0;
    if (!trace.routes && std::strcmp(on, "1") != 0) return trace;
    trace.enabled = true;
    const char* path = std::getenv("STRATA_GAP_TRACE_FILE");
    if (path != nullptr && path[0] != '\0') {
        if (std::FILE* file = std::fopen(path, "ab")) trace.out = file;
    }
    if (trace.out == nullptr) trace.out = stderr;
    return trace;
}();

void gap_trace_routes(const Stage& stage, int64_t layer, const int32_t* ids, int64_t count) {
    constexpr char digits[] = "0123456789abcdef";
    std::string encoded;
    encoded.reserve(2 * count);
    for (int64_t index = 0; index < count; ++index) {
        const auto expert = ids[index];
        require(expert >= 0 && expert <= UINT8_MAX, "invalid routed expert");
        encoded.push_back(digits[expert >> 4]);
        encoded.push_back(digits[expert & 15]);
    }
    if (std::fprintf(kGapTrace.out,
                     "{\"tag\":\"strata-gap\",\"event\":\"routes\",\"epoch\":%llu,\"role\":\"%s\","
                     "\"pos\":%zu,\"layer\":%lld,\"ids\":\"%s\"}\n",
                     (unsigned long long) stage.gap_epoch, stage.gap_role, stage.history.size(),
                     (long long) layer, encoded.c_str()) < 0 || std::fflush(kGapTrace.out))
        throw std::runtime_error("cannot write gap route trace");
}

void gap_trace_window(const Stage& stage) {
    if (!kGapTrace.enabled || stage.gap_epoch == 0) return;
    std::fprintf(kGapTrace.out,
                 "{\"tag\":\"strata-gap\",\"event\":\"window\",\"epoch\":%llu,\"role\":\"%s\","
                 "\"snapshots\":%u,\"history\":%zu,\"state\":\"%016llx\",\"crc\":\"%08x\"}\n",
                 (unsigned long long) stage.gap_epoch, stage.gap_role, stage.snapshot.count,
                 stage.history.size(), (unsigned long long) stage.base_state, (unsigned) stage.saved_crc);
    std::fflush(kGapTrace.out);
}

}  // namespace

void gap_trace_request(Stage& stage, uint64_t epoch, const char* role) {
    if (!kGapTrace.enabled) return;
    stage.gap_epoch = epoch;
    stage.gap_role = role;
    std::fprintf(kGapTrace.out, "{\"tag\":\"strata-gap\",\"event\":\"request\",\"epoch\":%llu,\"role\":\"%s\"}\n",
                 (unsigned long long) epoch, role);
    std::fflush(kGapTrace.out);
}

void Stage::verify(const Tokens& ids, std::span<const float> input, std::span<int32_t> predictions) {
    const bool first_token_timed = measure_first_token && verify_first2_calls < 2;
    const auto first_token_started = first_token_timed ? Clock::now() : Clock::time_point{};
    auto window_verify = [&] {
        prepare_swaps();
        const auto started = time_service ? Clock::now() : Clock::time_point{};
        check(window.verify(history.size(), ids, input, predictions, err), err);
        if (time_service) verify_ns += elapsed_ns(started);
    };
    if (capture_checkpoint) {
        require(window.idle(), "pending window owns checkpoint");
        const auto previous = checkpoint_storage(saved);
        if (overlap_snapshot_check) {
            require(reuse_checkpoint && snapshot_views,
                    "--overlap-snapshot-check requires --serve --reuse-checkpoint --snapshot-views");
            require(!async_checkpoint_gdn || ids.size() == 1, "asynchronous GDN read requires T=1");
            const auto started = Clock::now();
            core::conversation_detail::CheckpointGdnRead gdn_read;
            SnapshotOverlap overlap;
            overlap.seed = prefix(history);
            overlap.prefix_ns = elapsed_ns(started);
            const auto reading = Clock::now();
            SnapshotCapture target{saved, reuse_checkpoint, nullptr, &snapshot_kv};
            target.deferred = &overlap.ops;
            if (async_checkpoint_gdn) target.gdn_read = &gdn_read;
            if (measure_snapshot) target.detail = &snapshot.detail;
            if (gdn_pin) target.gdn_pin = &gdn_pin.value();
            Result got(0, 1, 1, false);
            check(capture(segment, history, got, err, &target), err);
            const auto captured = Clock::now();
            const auto& session = segment.session();
            overlap.ple_prev = {session.ple_prev[0], session.ple_prev[1]};
            for (auto& op : overlap.ops) {
                if (!op.streamed_kv && op.data == reinterpret_cast<const uint8_t*>(session.ple_prev)) {
                    op.data = reinterpret_cast<const uint8_t*>(overlap.ple_prev.data());
                    break;
                }
            }
            overlap.launch(saved, snapshot_crc, target.gdn_read);
            // Everything the main thread does after the snapshot starts and before the
            // window runs (prefix seed, capture, worker launch and setup) delays the window.
            const auto pre_verify_ns = elapsed_ns(started);
            try {
                window_verify();
            } catch (...) {
                overlap.join();
                throw;
            }
            overlap.join();
            const auto& result = overlap.result;
            check(result.ok, result.err);
            const auto read_ns = elapsed_ns(reading, captured) - target.copy_ns - target.hash_ns + result.gdn_read_ns;
            // state_check_ns stays read + copy + hash of this digest, as in the synchronous path.
            ++state_checks;
            state_check_ns += overlap.prefix_ns + read_ns + target.copy_ns + result.hash_ns;
            snapshot.read_ns += read_ns;
            snapshot.gdn_read_ns += result.gdn_read_ns;
            snapshot.copy_ns += target.copy_ns;
            snapshot.copy_bytes += target.copy_bytes;
            snapshot.view_bytes += target.view_bytes;
            snapshot.hash_ns += overlap.prefix_ns + result.hash_ns;
            snapshot.crc_ns += result.crc_ns;
            snapshot.crc_bytes += result.crc_bytes;
            // The work chain ends when the worker finishes; window_verify overlaps it. Keep the
            // envelope at least as wide as the critical path (pre-verify + join wait), since join
            // also covers thread teardown, so critical_ns <= snapshot_ns by construction.
            const auto work_ns = elapsed_ns(started, result.finished);
            const auto critical_ns = pre_verify_ns + overlap.wait_ns;
            snapshot.total_ns += std::max(critical_ns, work_ns);
            snapshot.critical_ns += critical_ns;
            snapshot.wait_ns += overlap.wait_ns;
            base_state = result.state;
            saved_crc = result.crc;
            ++snapshot.count;
            if (previous == checkpoint_storage(saved)) ++snapshot.reuses;
            snapshot.trace.u64("state", base_state);
            snapshot.trace.u64("crc", saved_crc);
            // The overlap worker finished after window_verify: log the completed snapshot.
            gap_trace_window(*this);
            if (target.detail) {
                for (const auto* field : checkpoint_fields(saved)) target.detail->checkpoint_bytes += field->size();
                target.detail->kv_live_bytes += result.live_kv_bytes;
            }
        } else {
            const auto started = Clock::now();
            base_state = digest(true);
            const auto captured = Clock::now();
            saved_crc = checksum(saved, snapshot_crc, &snapshot.crc_bytes);
            const auto finished = Clock::now();
            snapshot.crc_ns += elapsed_ns(captured, finished);
            snapshot.total_ns += elapsed_ns(started, finished);
            ++snapshot.count;
            if (previous == checkpoint_storage(saved)) ++snapshot.reuses;
            snapshot.trace.u64("state", base_state);
            snapshot.trace.u64("crc", saved_crc);
            // The synchronous path knows its baseline before the window runs: keep the line even
            // when window_verify itself fails.
            gap_trace_window(*this);
            window_verify();
        }
    } else {
        window_verify();
    }
    if (first_token_timed) verify_first2_ns[verify_first2_calls++] = elapsed_ns(first_token_started);
}

void Stage::cancel() {
    require(std::equal(history.begin(), history.end(), saved.ids.begin(), saved.ids.end()) &&
            saved_crc == checksum(saved), "invalid base checkpoint");
    check(window.cancel(saved, err), err);
    require(window.output().empty() && digest() == base_state, "cancel changed committed state");
    ++cancels;
}

uint64_t Stage::open(SegmentOptions opts, int64_t cut, bool head) {
    snapshot_kv = {};
    if (head) opts.layer_end = cut;
    else opts.layer_begin = cut;
    check(segment.open(opts, err) && segment.open_experts(err), err);
    core::SessionInputs inputs;
    inputs.native_dense = gguf_split_paths(opts.native_dense_gguf);
    inputs.ple = opts.ple_gguf;
    inputs.pack = opts.pack;
    inputs.experts = segment.experts()->model_inputs();
    auto files = core::session_model_inputs(inputs);
    files.push_back({"pack index", opts.pack + "/index.txt"});
    files.push_back({"pack dense", opts.pack + "/dense.bin"});
    uint64_t model;
    check(core::session_model_fingerprint(files, model, err), err);
    return model;
}

void Stage::observe_rows(const Plan& plan, Result& rows, int64_t base) {
    diag.observe_before_layer = plan.cut;
    diag.on_layer_rows = record(rows.boundary, base);
    prompt->on_chunk = record(rows.output, base);
}

void Stage::init_prompt(const Plan& p, Prefill::ExternalHandoff handoff, Result* rows) {
    const auto first_token_started = measure_first_token ? Clock::now() : Clock::time_point{};
    if (!p.prefill) {
        if (measure_first_token) first_init_prompt_ns += elapsed_ns(first_token_started);
        return;
    }
    prompt = std::make_unique<Prefill>();
    diag = PrefillDiag{};
    prompt->set_diag(&diag);
    prompt->set_stage(segment.layer_begin(), segment.layer_end(), nullptr);
    if (kGapTrace.routes && gap_epoch && !p.super) {
        prompt->on_routes = [this](int64_t layer, const int32_t* ids, int64_t count) {
            gap_trace_routes(*this, layer, ids, count);
        };
    }
    if (handoff) prompt->set_external_handoff(std::move(handoff));
    if (rows) observe_rows(p, *rows);
    auto collect = [this](prefill::LmLayer&& record) { trace.push_back(std::move(record)); };
    if (p.super) {
        diag.on_layer = collect;
        diag.observe |= PrefillDiag::ObserveLayerMajor;
    } else if (measure_prefill) {
        diag.on_layer = collect;
        diag.observe |= PrefillDiag::ObserveStaged;
    }
    const auto* cache = gpu ? gpu->cache() : nullptr;
    check(prompt->init(segment.weights(), segment.geometry(), segment.session(), segment.experts(), cache,
                       cache ? gpu->experts.residency.data() : nullptr, p.chunk, segment.stream(), err), err);
    // --measure-prefill is passive observation: it installs ObserveStaged above but does not plan
    // or validate a layer walk; --super remains the verification path.
    if (p.super) {
        if (!hooks.prepare_layer) throw std::runtime_error("missing layer plan");
        if (!hooks.prepare_layer(*this, p, *prompt, err)) throw std::runtime_error(err);
    }
    if (measure_first_token) first_init_prompt_ns += elapsed_ns(first_token_started);
}

void Stage::observe_boundary(std::span<const float> rows) {
    boundary = history.empty() ? residual_checksum(rows) : residual_checksum(rows, boundary);
}

std::span<const float> Stage::chunk(const Plan& p, std::span<const int64_t> ids, std::span<const float> input) {
    if (p.super) {
        std::span<const float> output;
        const auto run_started = measure_first_token ? Clock::now() : Clock::time_point{};
        check(prompt->run_external_lm(ids, history.size(), input, output, err), err);
        if (measure_first_token) first_prefill_run_ns += elapsed_ns(run_started);
        if (p.service) observe_boundary(input.empty() ? output : input);
        history.insert(history.end(), ids.begin(), ids.end());
        const auto& stats = prompt->stats();
        require(!prompt->layer_major_mid() && stats.tokens == int64_t(history.size()) &&
                stats.chunks == (stats.tokens + p.chunk - 1) / p.chunk && !stats.chunk_major_rows &&
                !stats.experts_cpu && !stats.experts_resident && !stats.experts_dma &&
                output.size_bytes() == (input.empty() ? ids.size() * p.residual : 0), "invalid layer-major execution");
        ++chunks;
        return output;
    }
    const bool single = p.prefill <= p.chunk;
    if (!input.empty()) prompt->set_external_rows(input.data(), single);
    else prompt->force_chunk(p.chunk, single, false);
    const auto run_started = measure_first_token ? Clock::now() : Clock::time_point{};
    check(prompt->run(ids.data(), ids.size(), history.size(), err), err);
    if (measure_first_token) first_prefill_run_ns += elapsed_ns(run_started);
    if (measure_prefill && !input.empty()) observe_boundary(input);
    history.insert(history.end(), ids.begin(), ids.end());
    const auto& stats = prompt->stats();
    ++chunks;
    require(stats.chunk_major_rows == (int64_t) history.size() && stats.chunks == chunks &&
            !stats.experts_cpu && (p.expert_slots || !stats.experts_resident) &&
            (!gpu || !stats.experts_dma), "unexpected prefill path");
    return {};
}

Bytes Stage::head_block(const Plan& plan, const Frame& request, Bytes& hidden) {
    require(request.label.pos == history.size(), "head block position mismatch");
    History ids(request.label.rows);
    for (size_t row = 0; row < ids.size(); ++row) ids[row] = get<int32_t>(request.data, row * 4);
    const auto output = chunk(plan, ids);
    if (plan.super) {
        hidden.resize(output.size_bytes());
        std::memcpy(hidden.data(), output.data(), hidden.size());
    }
    return std::exchange(hidden, {});
}

void Stage::finish_layer(const Plan& plan, Result* reference) {
    if (!hooks.finish_layer) throw std::runtime_error("missing layer plan");
    if (!hooks.finish_layer(*this, plan, reference, err)) throw std::runtime_error(err);
}

void Stage::begin_windows() {
    const auto first_token_started = measure_first_token ? Clock::now() : Clock::time_point{};
    if (gpu) {
        gpu->stats.misses = prompt ? prompt->stats().experts_streamed : 0;
        gpu->stats.hits = prompt ? prompt->stats().experts_resident : 0;
        gpu->before_decode = segment.expert_storage().file_bytes;
    }
    prompt.reset();
    window.set_measure_verify_layers(measure_verify_layers);
    if (initialized) check(window.restart(history.size(), err), err);
    else {
        check(window.init(segment, pool, history.size(), err, nullptr, gpu ? gpu->cache() : nullptr), err);
        if (gpu) {
            check(window.enable_expert_dma(err, expert_dma, measure_verify_dma), err);
            if (gpu->swap_limit > 0) check(window.enable_swaps(gpu->experts.cache, err), err);
        }
        initialized = true;
    }
    if (measure_verify_layers) window.reset_verify_layer_timers();
    if (time_service) {
        wait_start_ms = window.layer_wait_ms();
        host_start_ms = window.layer_host_ms();
    }
    if (measure_first_token) first_begin_windows_ns += elapsed_ns(first_token_started);
}

void Stage::commit(const Tokens& ids, uint32_t keep, Result* got) {
    const auto started = time_service ? Clock::now() : Clock::time_point{};
    check(window.commit(history.size(), keep, err), err);
    if (time_service) commit_ns += elapsed_ns(started);
    history.insert(history.end(), ids.begin(), ids.begin() + keep);
    require(window.position() == (int64_t) history.size(), "wrong commit position");
    if (got) check(capture(segment, history, *got, err), err);
    ++commits;
}

Bytes Peer::call(Op op, uint32_t rows, Bytes data, std::span<float> block) {
    const Frame request{{session, channel.epoch, ++seq, tail.history.size(), rows, op}, std::move(data)};
    const auto answer = response(request.label);
    Frame reply;
    if (!plan.recovery) {
        Frame first;
        if (op == Op::Hello) channel.send_hello_twice(request);
        else channel.send(request);
        channel.receive(first, &answer);
        if (op != Op::Hello) channel.send(request);
        channel.receive(reply, &answer);
        require(first == reply, "retry changed response");
        ++replays;
        return std::move(reply.data);
    }
    std::optional<uint64_t> local;
    if (!plan.defer_checks) local = tail.digest();
    auto next = tail.history;
    if (op == Op::Prefill)
        for (uint32_t row = 0; row < rows; ++row) next.push_back(get<int32_t>(request.data, row * 4));
    progress.advance(plan, request);
    require(progress.executed() == next.size(), "coordinator history disagrees with decision");
    auto after = progress.status(plan, request, prefix(std::span(next).first(progress.pos)));
    bool reconnect = false;
    for (;;) {
        Fragments parts{answer};
        try {
            if (reconnect) {
                channel.connect();
                const Frame query{{session, channel.epoch, seq, tail.history.size(), 0, Op::Status}, hello(plan)};
                const auto expected = response(query.label);
                channel.send(query);
                channel.receive(reply, &expected);
                require(local && *local == tail.digest(), "tail changed while disconnected");
                if (reconcile(reply.data, status, after)) ++replays;
            }
            channel.send(request);
            if (!reconnect && stall && stall(op, rows)) channel.timeout(250);
            if (plan.super && op == Op::Prefill) {
                require(!block.empty(), "missing layer-major receive buffer");
                while (!parts.complete()) channel.receive_part(parts, reply, block);
                status = std::move(after);
                return {};
            }
            channel.receive(reply, &answer);
            if (answer.op == Op::Ack || answer.op == Op::Result) {
                const auto expected = plan.service ? prefix(tail.history) : tail.head_state.digest();
                require(get<uint64_t>(reply.data, 16) == expected, "head commit state mismatch");
            }
            status = std::move(after);
            return std::move(reply.data);
        } catch (const Disconnect& failure) {
            if (parts.received) {
                require(!parts.complete() && tail.history.size() == progress.pos && tail.prompt &&
                        tail.prompt->stats().tokens == int64_t(progress.pos), "tail consumed a partial block");
                tail.interrupted_pos = progress.pos;
                tail.interrupted_rows = parts.received;
                std::fill(block.begin(), block.end(), std::numeric_limits<float>::quiet_NaN());
            }
            if (failure.timeout) ++tail.timeouts;
            if (!local) local = tail.digest();
            reconnect = true;
        }
    }
}

void Peer::barrier(Op op) {
    Bytes data(op == Op::Resume ? 8 : 24);
    if (op != Op::Resume) {
        put(data, 0, decision);
        put(data, 8, keep);
    }
    put(data, data.size() - 8, prefix(tail.history));
    auto ack = call(op, 0, std::move(data));
    require(get<uint64_t>(ack, 0) == tail.history.size() && get<uint64_t>(ack, 8) == prefix(tail.history), "wrong ACK");
    decision = keep = 0;
}

void Peer::start(const History& prompt, Result* expected) {
    if (tail.measure_first_token) {
        auto request = hello(plan);
        const auto started = Clock::now();
        call(Op::Hello, 0, std::move(request));
        tail.first_prefill_hello_ns += elapsed_ns(started);
    } else {
        call(Op::Hello, 0, hello(plan));
    }
    if (plan.prefill) {
        Result got(expected ? plan.prefill : 0, plan.chunk, plan.residual / 4, true);
        tail.init_prompt(plan, {}, expected ? &got : nullptr);
        const bool observe = plan.service && (plan.super || tail.measure_prefill);
        for (uint32_t pos = 0; pos < plan.prefill; pos += plan.block()) {
            const auto count = std::min(plan.block(), plan.prefill - pos);
            Bytes data(count * 4);
            for (uint32_t row = 0; row < count; ++row) put<int32_t>(data, row * 4, int32_t(prompt[pos + row]));
            std::vector<float> rows(size_t(count) * plan.residual / sizeof(float));
            const auto started = tail.measure_first_token ? Clock::now() : Clock::time_point{};
            auto hidden = call(Op::Prefill, count, std::move(data), rows);
            if (tail.measure_first_token) tail.first_prefill_head_ns += elapsed_ns(started);
            if (!plan.super) std::memcpy(rows.data(), hidden.data(), hidden.size());
            if (observe) {
                got = Result(count, plan.chunk, plan.residual / 4, true);
                tail.observe_rows(plan, got, pos);
            }
            tail.chunk(plan, {prompt.data() + pos, count}, rows);
            if (observe) {
                check(got.complete(tail.err) && same(rows, got.boundary.data, "boundary at " + std::to_string(pos),
                                                     tail.err, got.boundary.width), tail.err);
                tail.hlen = pos ? residual_checksum(got.output.data, tail.hlen) : residual_checksum(got.output.data);
            }
        }
        if (expected) {
            const auto width = expected->output.width;
            check(got.complete(tail.err) && expected->complete(tail.err) &&
                  same(expected->boundary.data, got.boundary.data, "boundary", tail.err, width) &&
                  same(expected->output.data, got.output.data, "output", tail.err, width), tail.err);
        }
        if (plan.super || tail.measure_prefill) {
            tail.finish_layer(plan, expected);
            if (expected) tail.hlen = residual_checksum(got.output.data);
        }
        const auto drain_started = tail.measure_first_token ? Clock::now() : Clock::time_point{};
        barrier(Op::Drain);
        if (tail.measure_first_token) tail.first_prefill_drain_ns += elapsed_ns(drain_started);
    }
    tail.begin_windows();
}

std::vector<float> Peer::verify(const Tokens& ids) {
    const size_t offset = plan.decision_bytes();
    Bytes data(offset + ids.size() * 4);
    put(data, 0, decision); put(data, 8, keep);
    if (plan.recovery) put(data, 16, prefix(tail.history));
    std::memcpy(data.data() + offset, ids.data(), ids.size() * 4);
    auto answer = call(Op::Verify, uint32_t(ids.size()), std::move(data));
    require(get<uint64_t>(answer, 0) == decision && get<uint64_t>(answer, 8) == tail.history.size(), "wrong decision ACK");
    std::vector<float> hand((answer.size() - offset) / sizeof(float));
    std::memcpy(hand.data(), answer.data() + offset, hand.size() * sizeof(float));
    return hand;
}

void Peer::close() {
    if (!plan.recovery) return;
    require(progress.finished, "missing terminal ACK");
    Bytes data(8);
    put(data, 0, prefix(tail.history));
    Frame close{{session, channel.epoch, seq + 1, tail.history.size(), 0, Op::Close}, std::move(data)};
    channel.send(close);
    if (plan.service) {
        close.label.op = Op::Closed;
        Frame confirmation;
        try {
            channel.receive(confirmation, &close.label);
        } catch (const Disconnect&) {
            throw std::runtime_error("missing CLOSED");
        }
        require(confirmation == close, "unconfirmed service close");
    }
}

HeadResult run_head_service(Stage& a, const Plan& p, Channel& ch, const HeadHooks& hooks) {
    Progress progress;
    Exchange cache;
    Tokens pending;
    Bytes hidden;
    auto execute = [&](const Frame& f) -> Bytes {
        const auto& h = f.label;
        const auto keep = progress.advance(p, f);
        if (h.op == Op::Hello) {
            a.init_prompt(p, [&](const float* r, int64_t n, int64_t pos, std::string& e) {
                if (!hidden.empty() || pos != (int64_t) a.history.size() || pos + n != (int64_t) progress.pos)
                    return fail(e, "unexpected handoff");
                hidden.resize(n * p.residual);
                if (a.measure_prefill) a.observe_boundary({r, hidden.size() / sizeof(float)});
                std::memcpy(hidden.data(), r, hidden.size());
                return true;
            });
            if (!p.prefill) a.begin_windows();
            return f.data;
        }
        if (h.op == Op::Prefill) return a.head_block(p, f, hidden);
        if (keep) {
            if (h.op == Op::Drain || p.recovery) {
                auto next = a.history;
                next.insert(next.end(), pending.begin(), pending.begin() + keep);
                require(get<uint64_t>(f.data, 16) == prefix(next), "wrong decision prefix");
            }
            a.commit(pending, keep);
        }
        require(h.pos == a.history.size(), "head position mismatch");
        if ((p.super || a.measure_prefill) && h.op == Op::Drain && !keep) a.finish_layer(p);
        Bytes out(p.decision_bytes());
        if (p.recovery) put(out, 16, prefix(a.history));
        if (h.op == Op::Drain || h.op == Op::Cancel || h.op == Op::Resume) {
            require(get<uint64_t>(f.data, h.op == Op::Resume ? 0 : 16) == prefix(a.history), "wrong prefix");
            if (h.op == Op::Cancel) {
                a.cancel();
                pending.clear();
            } else if (h.op == Op::Drain && !keep) a.begin_windows();
            put(out, 0, h.pos); put(out, 8, prefix(a.history));
            return out;
        }
        if (p.recovery) require(get<uint64_t>(f.data, 16) == prefix(a.history), "wrong verify prefix");
        pending.resize(h.rows);
        std::memcpy(pending.data(), f.data.data() + p.decision_bytes(), h.rows * 4);
        a.verify(pending, {}, {});
        const auto hand = a.window.output();
        put(out, 0, get<uint64_t>(f.data, 0)); put(out, 8, h.pos);
        out.resize(p.decision_bytes() + hand.size_bytes());
        std::memcpy(out.data() + p.decision_bytes(), hand.data(), hand.size_bytes());
        return out;
    };
    Frame request;
    auto status = progress.status(p, {}, prefix(a.history));
    std::optional<uint64_t> state;
    if (!p.defer_checks) state = a.digest();
    bool recovering = false, opening = p.service;
    uint64_t retry_seq = 0;
    for (;;) {
        try {
            if (!ch.receive(request, nullptr, progress.finished && !p.recovery, opening)) break;
            const auto h = request.label;
            if (opening && h.op == Op::Quit && !recovering) return {true, cache.replays};
            // STRATA_GAP_TRACE: one head request boundary per request; opening is true only on
            // its first frame, and the terminal Quit returned above.
            if (opening && h.op != Op::Status) gap_trace_request(a, ch.epoch, "head");
            opening = false;
            if (recovering) {
                const auto last = get<uint64_t>(status, 0);
                require(h.op == Op::Status && (h.seq == last || h.seq == last + 1) && state && *state == a.digest(),
                        "reconnect requires matching session state");
                if (hooks.drop_state) {
                    const auto error = hooks.drop_state(ch.reconnects);
                    if (!error.empty()) throw Disconnect(error.c_str());
                }
                ch.send({response(h), status});
                retry_seq = h.seq;
                recovering = false;
                continue;
            }
            require(!retry_seq || retry_seq == h.seq, "wrong request after status");
            retry_seq = 0;
            if (h.op == Op::Close) {
                require(progress.finished && h.seq == get<uint64_t>(status, 0) + 1 && h.pos == progress.pos &&
                        get<uint64_t>(request.data, 0) == prefix(a.history), "unconfirmed close");
                break;
            }
            std::string drop_error, interrupt_error;
            const auto& reply = cache.handle(std::move(request), [&](const Frame& frame) {
                auto out = execute(frame);
                if (p.recovery) {
                    require(progress.executed() == a.history.size(), "wrong executed position");
                    status = progress.status(p, frame, prefix(std::span(a.history).first(progress.pos)));
                    if (p.defer_checks) state.reset();
                    else state = a.digest();
                    if (progress.finished && !a.stop_pos) a.stop_pos = progress.pos;
                    if (hooks.interrupt_block) interrupt_error = hooks.interrupt_block(p, frame);
                    if (hooks.drop_reply) drop_error = hooks.drop_reply({p, frame, progress, a.commits});
                }
                return out;
            });
            if (!drop_error.empty()) throw Disconnect(drop_error.c_str());
            if (p.super && h.op == Op::Prefill) {
                ch.send_block(reply, interrupt_error.empty() ? "" : "retry");
                if (!interrupt_error.empty()) {
                    a.interrupted_pos = progress.pos;
                    a.interrupted_rows = p.frame / p.residual;
                    throw Disconnect(interrupt_error.c_str());
                }
            } else ch.send(reply);
        } catch (const Disconnect&) {
            if (!state) state = a.digest();
            ch.connect();
            recovering = true;
        }
    }
    if (p.service) {
        if (hooks.closed_error) {
            const auto error = hooks.closed_error();
            if (!error.empty()) throw std::runtime_error(error);
        }
        if (a.gpu) {
            const auto error = a.gpu->verify(p, a.segment, a.window, a.commits + a.cancels);
            if (!error.empty()) throw std::runtime_error(error);
        }
        request.label.op = Op::Closed;
        ch.send(request);
    }
    return {false, cache.replays};
}

void generate(Peer& peer, const service::Request& request, const service::Options& options, const Publish& publish,
              RoundResult& round) {
    auto& tail = peer.tail;
    auto& channel = peer.channel;
    const auto& eos = options.eos;
    DecisionLog log;
    bool stop = false;
    auto deliver = [&](uint64_t seq) {
        log.confirm(seq);
        log.publish([&](size_t index, int32_t id) {
            bool stopped = false;
            if (!publish(id, channel.epoch, index, stopped)) return false;
            stop = stopped;
            return true;
        });
    };
    ServiceTiming timing;
    if (options.time_service) timing.window_ns.reserve(request.limit);
    const bool prefill_timed = options.time_service || tail.measure_prefill;
    const auto started = Clock::now();
    peer.start(request.prompt);
    auto previous = prefill_timed ? Clock::now() : started;
    if (prefill_timed) timing.prefill_ns = elapsed_ns(started, previous);
    Tokens ids{int32_t(request.prompt.back())}, pred(1);
    std::string finish = "length";
    for (;;) {
        auto hand = peer.verify(ids);
        // The head verifies (and may have swapped) this window before returning the handoff.
        // A stop then cancels the tail's window before its verify, so apply the same committed-
        // window swap here first: both peers keep the same cache layout and batch on cancel.
        tail.prepare_swaps();
        if (peer.decision) deliver(peer.decision);
        peer.decision = peer.seq;
        if (stop) {
            peer.keep = 0;
            peer.barrier(Op::Cancel);
            finish = "cancel";
            break;
        }
        tail.verify(ids, hand, pred);
        require(pred.front() >= 0 && uint32_t(pred.front()) < peer.plan.vocab, "invalid greedy prediction");
        peer.keep = log.record(peer.decision, pred, -1, request.limit - log.output().size());
        tail.commit(ids, peer.keep);
        if (options.time_service) {
            const auto committed = Clock::now();
            timing.window_ns.push_back(elapsed_ns(previous, committed));
            previous = committed;
        }
        ids.front() = pred.front();
        const bool ended = std::find(eos.begin(), eos.end(), pred.front()) != eos.end();
        if (ended || log.output().size() == request.limit) {
            const auto last = peer.decision;
            peer.barrier(Op::Drain);
            deliver(last);
            if (ended) finish = "stop";
            break;
        }
    }
    require(log.output().size() == log.cursor() && tail.history.size() == peer.plan.prefill + log.cursor(),
            "unconfirmed service output");
    if (tail.gpu) {
        const auto error = tail.gpu->verify(peer.plan, tail.segment, tail.window, tail.commits + tail.cancels);
        if (!error.empty()) throw std::runtime_error(error);
    }
    peer.close();
    if (options.time_service) {
        const auto closed = Clock::now();
        timing.close_ns = elapsed_ns(previous, closed);
        timing.service_ns = elapsed_ns(started, closed);
        require(timing.window_ns.size() == log.cursor(), "incomplete window timing");
    }
    if (options.measure_first_token) {
        timing.first_prefill_hello_ns = tail.first_prefill_hello_ns;
        timing.first_prefill_head_ns = tail.first_prefill_head_ns;
        timing.first_prefill_drain_ns = tail.first_prefill_drain_ns;
        if (tail.first_token_time != Clock::time_point{})
            timing.first_token_ns = elapsed_ns(started, tail.first_token_time);
    }
    round.finish = finish;
    round.cursor = log.cursor();
    round.timing = timing;
    round.timed = prefill_timed;
    round.replays = peer.replays;
}

}  // namespace strata::program::parity
