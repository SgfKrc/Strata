#pragma once

#include "strata/program/segment.hpp"

#include <charconv>
#include <cstdint>
#include <istream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strata::program::service {

// Session, layout and snapshot parameters of the fixed GPU service.  Probe-only fault injection
// (retry/closed) and recovery scenarios stay in segment_probe.hpp / segment_loopback.cpp.
struct Options {
    std::vector<int64_t> eos;
    bool defer_checks = false;
    bool fast_snapshot_crc = false;
    bool reuse_checkpoint = false;
    bool pin_checkpoint_gdn = false;
    bool snapshot_views = false;
    // Explicit before-window overlap: hash the read-only host snapshot and CRC on a CPU
    // worker while the main thread runs prepare_swaps/window.verify, then join before
    // Stage::verify returns. Requires --serve --reuse-checkpoint --snapshot-views; off keeps
    // the synchronous digest/CRC path and the old JSON byte-for-byte.
    bool overlap_snapshot_check = false;
    bool async_checkpoint_gdn = false;
    // Observation-only sampling: it validates nothing and only collects layer_flow/prefill_bytes
    // from the passive observer. Layer-flow verification belongs to --super / explicit checks.
    // Window timing (service_ns/close_ns/window_ns) is controlled by time_service only.
    bool measure_prefill = false;
    bool measure_snapshot = false;
    bool time_service = false;
    // Opt-in per-source-layer verifier timing (verify_layer_wait_ns / verify_layer_pool_ns;
    // pool is the ms_pool / host mapping); accepted only with --serve --time-service, off by
    // default, and absent from the report unless enabled.
    bool measure_verify_layers = false;
    bool measure_verify_dma = false;
    // Opt-in first-token timing (first_init_prompt_ns / first_prefill_run_ns /
    // first_begin_windows_ns / verify_first2_ns, plus tail-only first_prefill_* and
    // first_token_ns); accepted only with --serve --time-service, off by default, and absent
    // from the report unless enabled. Records wall clock only: no scheduling, sync, CRC,
    // snapshot, recovery or protocol change.
    bool measure_first_token = false;
    ExpertDma expert_dma = ExpertDma::Blobs;
    // Fixed-GPU service swap-in (explicit opt-in): per-round same-layer swap limit; 0 keeps the
    // static service byte-for-byte. The cache slots are a process-lifetime resource; only the
    // heat table (dispatch_.usage) is per request unless swap_retain_heat is set.
    int expert_swaps = 0;
    bool swap_retain_heat = false;
    bool swap_multi = false;
};

template<class T> T number(std::string_view text) {
    T value{};
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < 0) throw std::invalid_argument("invalid decimal argument");
    return value;
}

inline std::vector<int64_t> tokens(std::string_view list, int64_t vocab) {
    std::vector<int64_t> ids;
    for (;;) {
        const auto comma = list.find(',');
        const auto id = number<int64_t>(list.substr(0, comma));
        if (id >= vocab) throw std::invalid_argument("token outside vocabulary");
        ids.push_back(id);
        if (comma == list.npos) return ids;
        list.remove_prefix(comma + 1);
    }
}

inline std::string line(std::istream& input, size_t limit) {
    std::string text;
    char byte;
    while (input.get(byte)) {
        if (byte == '\n') return text;
        if (text.size() == limit) throw std::invalid_argument("control line too long");
        text.push_back(byte);
    }
    throw std::runtime_error("client closed before confirmation or QUIT");
}

struct Request {
    uint32_t limit;
    std::vector<int64_t> prompt;
};

inline Request parse(std::string_view command, uint32_t context, uint32_t vocab) {
    const auto split = command.find(' ', 4);
    if (!command.starts_with("GEN ") || split == command.npos) throw std::invalid_argument("expected GEN count ids");
    Request request{number<uint32_t>(command.substr(4, split - 4)), tokens(command.substr(split + 1), vocab)};
    if (!request.limit || request.prompt.size() - 1 + request.limit > context)
        throw std::invalid_argument("generation outside context");
    return request;
}

inline bool stop(const std::string& reply, uint64_t epoch, size_t cursor) {
    const auto key = std::to_string(epoch) + " " + std::to_string(cursor);
    if (reply == "STOP " + key) return true;
    if (reply != "ACK " + key) throw std::runtime_error("missing or stale client acknowledgement");
    return false;
}

}  // namespace strata::program::service
