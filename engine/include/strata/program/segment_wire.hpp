// K-Strata v1. The cache bridge uses IEEE CRC32. These bounded TCP frames use
// CRC32C and must be validated before allocating a payload or advancing a stage.
#pragma once

#include "strata/kernels/window_limits.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace strata::program::wire {
using Bytes = std::vector<uint8_t>;
using Header = std::array<uint8_t, 80>;
using Session = std::array<uint8_t, 16>;
enum class Op : uint16_t { Hello = 1, Ready, Prefill, Hidden, Verify, Result, Drain, Ack };
enum class Format : uint32_t { Control, Ids, Residual, Native };
struct Plan {
    uint64_t model;
    uint32_t cut, context, chunk, prefill, vocab, residual, native;  // row sizes in bytes
    static constexpr uint32_t cap = 16u << 20;
    static constexpr uint32_t width = kernels::kVerifyNarrowT;
};
struct Label {
    Session session;
    uint64_t epoch, seq, pos;
    uint32_t rows;
    Op op;
    bool operator==(const Label&) const = default;
};
struct Frame {
    Label label;
    Bytes data;
    bool operator==(const Frame&) const = default;
};

inline void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

// Same platform contract as conversation_file.cpp. Copy individual fields,
// including unaligned words, never compiler padding or a host pointer.
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
template<class T> T get(std::span<const uint8_t> b, size_t off) {
    T v;
    require(off <= b.size() && sizeof v <= b.size() - off, "truncated field");
    std::memcpy(&v, b.data() + off, sizeof v);
    return v;
}
template<class T> void put(std::span<uint8_t> b, size_t off, T v) {
    require(off <= b.size() && sizeof v <= b.size() - off, "field exceeds frame");
    std::memcpy(b.data() + off, &v, sizeof v);
}
inline uint32_t crc32c(std::span<const uint8_t> bytes, uint32_t crc = 0) {
    static constexpr auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < t.size(); ++i) {
            auto v = i;
            for (int j = 0; j < 8; ++j) v = (v >> 1) ^ ((v & 1) ? 0x82f63b78u : 0u);
            t[i] = v;
        }
        return t;
    }();
    crc = ~crc;
    for (uint8_t v : bytes) crc = table[(crc ^ v) & 255] ^ (crc >> 8);
    return ~crc;
}

inline Bytes hello(const Plan& p) {
    // v1 capability 1: FP16 KV, ordinary FP32 chunks, native windows, no taps.
    Bytes b(48);
    put(b, 0, p.model);
    put(b, 8, p.cut); put(b, 12, p.context); put(b, 16, p.chunk); put(b, 20, p.prefill);
    put(b, 24, p.vocab); put(b, 28, p.residual); put(b, 32, p.native);
    put(b, 36, p.width); put(b, 40, p.cap); put(b, 44, 1u);
    return b;
}
struct Shape { Format format; uint64_t bytes; };
inline Shape shape(const Plan& p, const Label& h) {
    require(h.seq && h.epoch && h.pos <= p.context && h.rows <= p.context - h.pos, "invalid sequence or context");
    const uint64_t n = h.rows;
    switch (h.op) {
    case Op::Hello: case Op::Ready:
        require(h.seq == 1 && !h.pos && !n, "invalid handshake");
        return {Format::Control, 48};
    case Op::Prefill: case Op::Hidden:
        require(n && n <= p.chunk && n * p.residual <= p.cap, "invalid prefill length");
        return h.op == Op::Prefill ? Shape{Format::Ids, n * 4} : Shape{Format::Residual, n * p.residual};
    case Op::Verify: case Op::Result:
        require(n && n <= p.width && 16 + n * p.native <= p.cap, "invalid window length");
        return h.op == Op::Verify ? Shape{Format::Ids, 16 + n * 4} : Shape{Format::Native, 16 + n * p.native};
    case Op::Drain: case Op::Ack:
        require(!n, "drain carries no rows");
        return {Format::Control, h.op == Op::Drain ? 24u : 16u};
    }
    throw std::runtime_error("unsupported operation");
}
inline Label response(Label h) {
    switch (h.op) {
    case Op::Hello: h.op = Op::Ready; break;
    case Op::Prefill: h.op = Op::Hidden; break;
    case Op::Verify: h.op = Op::Result; break;
    case Op::Drain: h.op = Op::Ack; break;
    default: throw std::runtime_error("expected request");
    }
    return h;
}
inline Header encode(const Plan& p, const Frame& f) {
    const auto& h = f.label;
    const auto s = shape(p, h);
    require(f.data.size() == s.bytes, "incorrect payload size");
    Header b{'K','S','T','R'};
    put<uint16_t>(b, 4, 1); put(b, 6, h.op); put(b, 16, h.session);
    put(b, 32, h.epoch); put(b, 40, h.seq); put(b, 48, h.pos);
    put(b, 56, h.rows); put(b, 60, s.format); put(b, 64, s.bytes);
    put(b, 72, crc32c(f.data)); put(b, 12, crc32c(b));
    return b;
}
inline Label decode(const Plan& p, Header b, const Session& session, uint64_t epoch) {
    const auto crc = get<uint32_t>(b, 12);
    put(b, 12, 0u);
    require(crc32c(b) == crc && std::memcmp(b.data(), "KSTR", 4) == 0 && get<uint16_t>(b, 4) == 1,
            "bad header CRC, magic or version");
    require(!get<uint32_t>(b, 8) && !get<uint32_t>(b, 76), "unsupported flags or reserved field");
    Label h{get<Session>(b, 16), get<uint64_t>(b, 32), get<uint64_t>(b, 40), get<uint64_t>(b, 48),
            get<uint32_t>(b, 56), get<Op>(b, 6)};
    require(h.session == session && h.epoch == epoch, "wrong session or epoch");
    const auto s = shape(p, h);
    require(get<Format>(b, 60) == s.format && get<uint64_t>(b, 64) == s.bytes && s.bytes <= p.cap,
            "invalid format or payload length");
    return h;
}
inline void validate(const Plan& p, const Frame& f, uint32_t crc) {
    const auto s = shape(p, f.label);
    require(f.data.size() == s.bytes && crc32c(f.data) == crc, "payload length or CRC");
    const auto op = f.label.op;
    if (op == Op::Hello || op == Op::Ready) require(f.data == hello(p), "model or plan mismatch");
    if (op == Op::Verify || op == Op::Drain) require(!get<uint32_t>(f.data, 12), "reserved decision field");
    if (s.format == Format::Control) return;
    const size_t start = op == Op::Verify || op == Op::Result ? 16 : 0;
    for (size_t i = start; i < f.data.size(); i += 4) {
        const uint32_t word = get<uint32_t>(f.data, i);
        if (s.format == Format::Ids) require(word < p.vocab, "invalid token");
        else require((word & 0x7f800000u) != 0x7f800000u, "non-finite activation");
    }
}

// Validate the entire transition before applying even the preceding decision.
// Only the in-flight window is speculative. A prompt drain enables the first
// verify, while a drain with a pending window ends this connection's work.
struct Progress {
    uint64_t pos = 0, pending = 0;
    uint32_t rows = 0;
    bool prompt_done = false, finished = false;

    uint32_t advance(const Plan& p, const Frame& f) {
        const auto& h = f.label;
        require(!finished, "session already drained");
        if (h.op == Op::Hello) {
            prompt_done = !p.prefill;
            return 0;
        }
        if (h.op == Op::Prefill) {
            require(!prompt_done && pos == h.pos && pos < p.prefill &&
                    h.rows == std::min<uint64_t>(p.chunk, p.prefill - pos), "unexpected prompt chunk");
            pos += h.rows;
            return 0;
        }
        require(h.op == Op::Verify || h.op == Op::Drain, "unexpected request");
        const auto keep = get<uint32_t>(f.data, 8);
        require(get<uint64_t>(f.data, 0) == pending && keep <= rows && bool(keep) == bool(pending) &&
                h.pos == pos + keep, "stale decision or wrong position");
        if (h.op == Op::Drain) {
            require(pending || (!prompt_done && pos == p.prefill), "unexpected drain");
            finished = pending != 0;
            prompt_done = true;
            pending = 0;
        } else {
            require(prompt_done && (pending || h.rows == 1), "first window requires a completed prompt and T=1");
            pending = h.seq;
        }
        rows = h.rows;
        pos = h.pos;
        return keep;
    }
};

// Stop-and-wait. Compare the whole request, even on a CRC collision. The
// connection is discarded on any error, including an interrupted GPU call.
class Exchange {
    Frame last_{}, reply_{};
    bool failed_ = false;
public:
    unsigned replays = 0;
    template<class Execute> const Frame& handle(Frame request, Execute execute) {
        require(!failed_, "failed exchange");
        failed_ = true;
        const auto& h = request.label;
        if (h.seq && h.seq == last_.label.seq) {
            require(request == last_, "conflicting retry");
            ++replays;
        } else {
            require(h.seq && h.seq == last_.label.seq + 1 && (h.seq == 1) == (h.op == Op::Hello), "sequence gap");
            const auto answer = response(h);
            reply_ = {}; // release the previous block before allocating the next
            reply_ = {answer, execute(request)};
            last_ = std::move(request);
        }
        failed_ = false;
        return reply_;
    }
};
}  // namespace strata::program::wire
