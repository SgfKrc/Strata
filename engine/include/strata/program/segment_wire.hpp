// K-Strata v1. The cache bridge uses IEEE CRC32. These bounded TCP frames use
// CRC32C and must be validated before allocating a payload or advancing a stage.
#pragma once

#include "strata/kernels/window_limits.hpp"
#include "strata/prefill/lm_walk_rule.hpp"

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
enum class Op : uint16_t {
    Hello = 1, Ready, Prefill, Hidden, Verify, Result, Drain, Ack, Status, State, Cancel, Close, Resume, Quit, Closed
};
enum class Format : uint32_t { Control, Ids, Residual, Native };
struct Plan {
    uint64_t model;
    uint32_t cut, context, chunk, prefill, vocab, residual, native;  // row sizes in bytes
    bool recovery = false;
    bool service = false;
    bool defer_checks = false;
    static constexpr uint32_t cap = 16u << 20;
    static constexpr uint32_t width = kernels::kVerifyNarrowT;
    uint32_t super = 0, frame = cap, service_cap = 0;
    bool expert_pcie = false;
    uint32_t expert_slots = 0;
    uint64_t placement = 0;
    uint32_t service_size(uint32_t rows) const {
        return service_cap && rows >= chunk ? uint32_t(prefill::lm_even_size(rows, chunk, service_cap)) : 0;
    }
    void service_prompt(uint32_t rows) {
        prefill = rows;
        super = service_size(rows);
    }
    uint32_t block() const { return super ? super : chunk; }
    bool prefill_only() const { return super && !recovery; }
    uint32_t window_width() const { return prefill_only() ? 0u : service ? 1u : width; }
    bool fragmented() const { return residual && std::min(super, prefill) > frame / residual; }
    uint32_t split_position() const { return fragmented() && prefill > super && prefill - super > frame / residual ? super : 0; }
    uint32_t hello_bytes() const { return expert_pcie ? 60 : super || service_cap ? 52 : 48; }
    uint32_t capability() const {
        if (expert_pcie) return 9u + uint32_t(defer_checks);
        if (service) return (service_cap ? 7u : 3u) + uint32_t(defer_checks);
        return (super ? 5u : 1u) + uint32_t(recovery);
    }
    size_t decision_bytes() const { return recovery ? 24 : 16; }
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
    Bytes b(p.hello_bytes());
    put(b, 0, p.model);
    put(b, 8, p.cut); put(b, 12, p.context); put(b, 16, p.chunk); put(b, 20, p.prefill);
    put(b, 24, p.vocab); put(b, 28, p.residual); put(b, 32, p.native);
    require(!p.defer_checks || (p.service && p.recovery), "deferred checks require service recovery");
    if (p.expert_pcie) {
        require(p.service && p.recovery && !p.super && !p.service_cap && (p.expert_slots || !p.placement),
                "invalid GPU expert service plan");
        put(b, 48, p.expert_slots);
        put(b, 52, p.placement);
    } else require(!p.expert_slots && !p.placement, "unexpected expert placement");
    if (p.super || p.service_cap) {
        if (p.service_cap) {
            require(p.service && p.recovery && p.chunk && p.service_cap <= p.context && !(p.service_cap % p.chunk) &&
                    p.super == p.service_size(p.prefill), "invalid layer-major service layout");
            require(p.super || uint64_t(p.prefill) * p.residual <= p.frame, "short prompt exceeds frame cap");
        } else require(!p.service && p.prefill >= p.chunk, "invalid layer-major prompt");
        require(p.chunk && p.prefill <= p.context &&
                p.super <= p.context && !(p.super % p.chunk) && p.residual && !(p.residual % 4) &&
                p.frame >= p.hello_bytes() && p.frame >= p.residual && p.frame <= p.cap &&
                p.super <= p.frame / 4, "invalid layer-major plan");
        if (p.recovery) require(p.prefill < p.context && p.native &&
                                p.decision_bytes() + uint64_t(p.window_width()) * p.native <= p.frame,
                                "frame cannot hold a native verification window");
        put(b, 48, p.super);
    } else require(p.frame == p.cap, "frame override requires layer-major prefill");
    put(b, 36, p.window_width()); put(b, 40, p.frame);
    put(b, 44, p.capability());
    return b;
}
struct Shape { Format format; uint64_t bytes; };
inline Shape shape(const Plan& p, const Label& h) {
    require(h.seq && h.epoch && h.pos <= p.context && h.rows <= p.context - h.pos, "invalid sequence or context");
    const uint64_t n = h.rows;
    switch (h.op) {
    case Op::Hello: case Op::Ready:
        require(h.seq == 1 && !h.pos && !n, "invalid handshake");
        return {Format::Control, p.hello_bytes()};
    case Op::Prefill: case Op::Hidden:
        require(n && n <= p.block() && n * 4 <= p.frame &&
                ((p.super && h.op == Op::Prefill) || n * p.residual <= p.frame), "invalid prefill length");
        if (p.super) require(h.pos + n <= p.prefill, "past layer-major prompt");
        return h.op == Op::Prefill ? Shape{Format::Ids, n * 4} : Shape{Format::Residual, n * p.residual};
    case Op::Verify: case Op::Result:
        require(n && n <= p.window_width() && p.decision_bytes() + n * p.native <= p.frame,
                "invalid window length");
        return h.op == Op::Verify ? Shape{Format::Ids, p.decision_bytes() + n * 4}
                                  : Shape{Format::Native, p.decision_bytes() + n * p.native};
    case Op::Drain: case Op::Ack:
        require(!n, "drain carries no rows");
        return {Format::Control, h.op == Op::Drain ? 24u : p.decision_bytes()};
    case Op::Status: case Op::State: case Op::Cancel: case Op::Close: case Op::Resume:
        require((p.recovery || (p.super && h.op == Op::Cancel)) && !n && !(p.service && h.op == Op::Resume),
                "invalid session control");
        return {Format::Control, h.op == Op::Status ? p.hello_bytes() : h.op == Op::State ? 48u : h.op == Op::Cancel ? 24u : 8u};
    case Op::Quit:
        require(p.service && h.seq == 1 && !h.pos && !n, "invalid service shutdown");
        return {Format::Control, 0};
    case Op::Closed:
        require(p.service && !n, "invalid service close");
        return {Format::Control, 8};
    }
    throw std::runtime_error("unsupported operation");
}
inline Label response(Label h) {
    switch (h.op) {
    case Op::Hello: h.op = Op::Ready; break;
    case Op::Prefill: h.op = Op::Hidden; break;
    case Op::Verify: h.op = Op::Result; break;
    case Op::Drain: case Op::Cancel: case Op::Resume: h.op = Op::Ack; break;
    case Op::Status: h.op = Op::State; break;
    default: throw std::runtime_error("expected request");
    }
    return h;
}
struct FragmentGap : std::runtime_error {
    FragmentGap() : std::runtime_error("non-contiguous hidden fragment") {}
};
struct Fragments {
    Label block;
    uint32_t received = 0;

    bool complete() const { return received == block.rows; }
    Label next(const Plan& p) const {
        require(p.super && block.op == Op::Hidden && block.rows <= p.super && received < block.rows &&
                block.pos <= p.prefill && block.rows <= p.prefill - block.pos && p.residual && p.frame >= p.residual,
                "invalid hidden block");
        auto part = block;
        part.pos += received;
        part.rows = std::min(block.rows - received, p.frame / p.residual);
        return part;
    }
    void accept(const Plan& p, const Label& part) {
        if (part != next(p)) throw FragmentGap();
        received += part.rows;
    }
};
inline Header encode(const Plan& p, const Label& h, std::span<const uint8_t> data) {
    const auto s = shape(p, h);
    require(data.size() == s.bytes && s.bytes <= p.frame && s.bytes <= p.cap, "incorrect payload size");
    Header b{'K','S','T','R'};
    put<uint16_t>(b, 4, 1); put(b, 6, h.op); put(b, 16, h.session);
    put(b, 32, h.epoch); put(b, 40, h.seq); put(b, 48, h.pos);
    put(b, 56, h.rows); put(b, 60, s.format); put(b, 64, s.bytes);
    put(b, 72, crc32c(data)); put(b, 12, crc32c(b));
    return b;
}
inline Header encode(const Plan& p, const Frame& f) { return encode(p, f.label, f.data); }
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
    require(get<Format>(b, 60) == s.format && get<uint64_t>(b, 64) == s.bytes && s.bytes <= p.frame && s.bytes <= p.cap,
            "invalid format or payload length");
    return h;
}
inline void validate(const Plan& p, const Frame& f, uint32_t crc) {
    const auto s = shape(p, f.label);
    require(f.data.size() == s.bytes && crc32c(f.data) == crc, "payload length or CRC");
    const auto op = f.label.op;
    if (op == Op::Hello || op == Op::Ready || op == Op::Status) require(f.data == hello(p), "model or plan mismatch");
    if (op == Op::Verify || op == Op::Drain || op == Op::Cancel)
        require(!get<uint32_t>(f.data, 12), "reserved decision field");
    if (s.format == Format::Control) return;
    const size_t start = op == Op::Verify || op == Op::Result ? p.decision_bytes() : 0;
    for (size_t i = start; i < f.data.size(); i += 4) {
        const uint32_t word = get<uint32_t>(f.data, i);
        if (s.format == Format::Ids) require(word < p.vocab, "invalid token");
        else require((word & 0x7f800000u) != 0x7f800000u, "non-finite activation");
    }
}

inline void admit(Plan& plan, const Frame& frame, uint32_t crc) {
    require(plan.service && (frame.label.op == Op::Hello || frame.label.op == Op::Status), "expected service handshake");
    auto candidate = plan;
    candidate.service_prompt(get<uint32_t>(frame.data, 20));
    require(candidate.prefill < plan.context, "prompt leaves no first window");
    validate(candidate, frame, crc);
    plan = candidate;
}

// Validate the entire transition before applying even the preceding decision.
// Only the in-flight window is speculative. A prompt drain enables the first
// verify. A final drain or cancellation requires a separate resume to continue.
struct Progress {
    uint64_t pos = 0, pending = 0, committed = 0;
    uint32_t rows = 0, chunks = 0;
    bool prompt_done = false, finished = false;

    uint64_t executed() const { return prompt_done ? pos : pos + rows; }

    uint32_t advance(const Plan& p, const Frame& f) {
        const auto& h = f.label;
        if (h.op == Op::Resume) {
            require(p.recovery && finished && h.pos == pos, "unexpected resume");
            finished = false;
            return 0;
        }
        require(!finished, "session already drained");
        if (h.op == Op::Hello) {
            prompt_done = !p.prefill;
            return 0;
        }
        if (p.super && !prompt_done) {
            if (h.op == Op::Cancel && p.prefill_only()) {
                require(pending && h.pos == pos && get<uint64_t>(f.data, 0) == pending && !get<uint32_t>(f.data, 8),
                        "wrong incomplete block");
                pending = rows = 0;
                finished = true;
                return 0;
            }
            const auto next = executed();
            require(h.pos == next, "wrong layer-major position");
            if (h.op == Op::Prefill) {
                require(next < p.prefill && h.rows == std::min<uint64_t>(p.super, p.prefill - next),
                        "incomplete layer-major request");
            } else {
                require(h.op == Op::Drain && next == p.prefill && !get<uint64_t>(f.data, 0) && !get<uint32_t>(f.data, 8),
                        "invalid layer-major drain");
                prompt_done = true;
                finished = p.prefill_only();
            }
            pos = next;
            committed = pending;
            pending = prompt_done ? 0 : h.seq;
            rows = h.rows;
            if (rows) ++chunks;
            return 0;
        }
        if (h.op == Op::Prefill) {
            require(!prompt_done && pos == h.pos && pos < p.prefill &&
                    h.rows == std::min<uint64_t>(p.chunk, p.prefill - pos), "unexpected prompt chunk");
            pos += h.rows;
            committed = h.seq;
            ++chunks;
            return 0;
        }
        if (h.op == Op::Cancel) {
            require(p.recovery && pending && pending == get<uint64_t>(f.data, 0) &&
                    !get<uint32_t>(f.data, 8) && h.pos == pos, "invalid cancellation");
            pending = 0;
            rows = 0;
            finished = true;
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
        if (keep) committed = get<uint64_t>(f.data, 0);
        return keep;
    }

    Bytes status(const Plan& plan, const Frame& last, uint64_t prefix) const {
        Bytes data(48);
        put(data, 0, last.label.seq); put(data, 8, committed); put(data, 16, pos);
        put(data, 24, prefix); put(data, 32, pending); put(data, 40, chunks);
        if (last.label.seq) put(data, 44, crc32c(last.data, crc32c(encode(plan, last))));
        return data;
    }
};

inline bool reconcile(const Bytes& remote, const Bytes& before, const Bytes& after) {
    require(remote == before || remote == after, "incompatible peer progress or prefix");
    return remote == after;
}

class DecisionLog {
public:
    struct Entry { uint64_t seq; size_t end; };

    uint32_t record(uint64_t seq, std::span<const int32_t> accepted, int32_t eos, size_t remaining) {
        require(!failed_ && seq && (entries_.empty() || seq > entries_.back().seq) && confirmed_ == output_.size(),
                "out of order decision");
        accepted = accepted.first(std::min(remaining, accepted.size()));
        require(!accepted.empty(), "empty decision");
        const auto stop = std::find(accepted.begin(), accepted.end(), eos);
        const auto end = stop == accepted.end() ? stop : stop + 1;
        output_.insert(output_.end(), accepted.begin(), end);
        entries_.push_back({seq, output_.size()});
        return uint32_t(end - accepted.begin());
    }
    void confirm(uint64_t seq) {
        require(!entries_.empty() && seq == entries_.back().seq, "decision ACK mismatch");
        confirmed_ = entries_.back().end;
    }
    template<class Deliver> void publish(Deliver deliver) {
        require(!failed_, "client stream closed");
        while (cursor_ < confirmed_) {
            failed_ = true;
            require(deliver(cursor_ + 1, output_[cursor_]), "client did not acknowledge output");
            failed_ = false;
            ++cursor_;
        }
    }
    const auto& entries() const { return entries_; }
    const auto& output() const { return output_; }
    size_t cursor() const { return cursor_; }
private:
    std::vector<Entry> entries_;
    std::vector<int32_t> output_;
    size_t confirmed_ = 0, cursor_ = 0;
    bool failed_ = false;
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
