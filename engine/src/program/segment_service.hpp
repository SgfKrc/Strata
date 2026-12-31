#pragma once

#include <charconv>
#include <cstdint>
#include <istream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strata::program::service {

enum class Fault { None, Retry, Closed };

struct Options {
    std::vector<int64_t> eos;
    bool defer_checks = false;
    bool fast_snapshot_crc = false;
    bool reuse_checkpoint = false;
    bool snapshot_views = false;
    bool measure_prefill = false;
    bool time_service = false;
    Fault fault = Fault::None;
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
