// K-Strata v1. The cache bridge uses IEEE CRC32. These bounded TCP frames use
// CRC32C and must be validated before allocating a payload or advancing a stage.
#pragma once

#include "strata/core/lm_even_rule.hpp"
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
namespace header {
// v1 frame header offsets.  encode/decode and the tests name these, never raw constants.
inline constexpr size_t size = 80;
inline constexpr size_t magic = 0;
inline constexpr size_t version = 4;
inline constexpr size_t op = 6;
inline constexpr size_t flags = 8;
inline constexpr size_t crc = 12;
inline constexpr size_t session = 16;
inline constexpr size_t epoch = 32;
inline constexpr size_t seq = 40;
inline constexpr size_t pos = 48;
inline constexpr size_t rows = 56;
inline constexpr size_t format = 60;
inline constexpr size_t bytes = 64;
inline constexpr size_t payload_crc = 72;
inline constexpr size_t reserved = 76;
}  // namespace header
using Header = std::array<uint8_t, header::size>;
using Session = std::array<uint8_t, 16>;
enum class Op : uint16_t {
    Hello = 1, Ready, Prefill, Hidden, Verify, Result, Drain, Ack, Status, State, Cancel, Close, Resume, Quit, Closed
};
enum class Format : uint32_t { Control, Ids, Residual, Native };
inline void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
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

    // v1 wire layout.  The fixed fields come first; one optional group follows at `option`:
    // the layer-major `super` (hello_bytes 52) or the GPU-expert `expert_slots` + `placement`
    // (hello_bytes 60).  The base plan is 48 bytes.  Keep these offsets in step with hello()
    // and decode(): the v1 bytes are a compatibility contract.
    struct Field {
        static constexpr size_t model = 0;
        static constexpr size_t cut = 8;
        static constexpr size_t context = 12;
        static constexpr size_t chunk = 16;
        static constexpr size_t prefill = 20;
        static constexpr size_t vocab = 24;
        static constexpr size_t residual = 28;
        static constexpr size_t native = 32;
        static constexpr size_t window_width = 36;
        static constexpr size_t frame = 40;
        static constexpr size_t capability = 44;
        static constexpr size_t option = 48;      // super, or expert_slots
        static constexpr size_t super = option;
        static constexpr size_t expert_slots = option;
        static constexpr size_t placement = 52;
    };
    static constexpr uint32_t kHelloBaseBytes = 48;
    static constexpr uint32_t kHelloLayerBytes = 52;
    static constexpr uint32_t kHelloExpertBytes = 60;
    // v1 capability codes: one per plan family and policy, not an arithmetic combination.
    enum : uint32_t {
        kCapBase = 1,
        kCapRecovery = 2,
        kCapService = 3,
        kCapServiceDeferred = 4,
        kCapLayer = 5,
        kCapLayerRecovery = 6,
        kCapServiceLayer = 7,
        kCapServiceLayerDeferred = 8,
        kCapExpert = 9,
        kCapExpertDeferred = 10,
    };

    struct HelloLayout {
        uint32_t bytes;
        bool expert;   // option group is expert_slots + placement
        bool layered;  // option group is super
    };
    HelloLayout hello_layout() const {
        if (expert_pcie) return {kHelloExpertBytes, true, false};
        if (super || service_cap) return {kHelloLayerBytes, false, true};
        return {kHelloBaseBytes, false, false};
    }
    uint32_t service_size(uint32_t rows) const {
        return service_cap && rows >= chunk
            ? uint32_t(strata::core::lm_even_size(rows, chunk, service_cap)) : 0;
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
    uint32_t hello_bytes() const { return hello_layout().bytes; }
    uint32_t capability() const {
        if (expert_pcie) return defer_checks ? kCapExpertDeferred : kCapExpert;
        if (service) return service_cap
            ? (defer_checks ? kCapServiceLayerDeferred : kCapServiceLayer)
            : (defer_checks ? kCapServiceDeferred : kCapService);
        return super ? (recovery ? kCapLayerRecovery : kCapLayer) : (recovery ? kCapRecovery : kCapBase);
    }
    size_t decision_bytes() const { return recovery ? 24 : 16; }
    /// Checks the field group and the legal combinations of the v1 plan.  Throws on an invalid
    /// plan; `hello()` calls it before writing any byte.
    void validate() const {
        require(!defer_checks || (service && recovery), "deferred checks require service recovery");
        const auto layout = hello_layout();
        if (layout.expert) {
            require(service && recovery && !super && !service_cap && (expert_slots || !placement),
                    "invalid GPU expert service plan");
        } else {
            require(!expert_slots && !placement, "unexpected expert placement");
        }
        if (layout.layered) {
            if (service_cap) {
                require(service && recovery && chunk && service_cap <= context && !(service_cap % chunk) &&
                        super == service_size(prefill), "invalid layer-major service layout");
                require(super || uint64_t(prefill) * residual <= frame, "short prompt exceeds frame cap");
            } else {
                require(!service && prefill >= chunk, "invalid layer-major prompt");
            }
            require(chunk && prefill <= context &&
                    super <= context && !(super % chunk) && residual && !(residual % 4) &&
                    frame >= layout.bytes && frame >= residual && frame <= cap &&
                    super <= frame / 4, "invalid layer-major plan");
            if (recovery)
                require(prefill < context && native &&
                        decision_bytes() + uint64_t(window_width()) * native <= frame,
                        "frame cannot hold a native verification window");
        } else {
            require(frame == cap, "frame override requires layer-major prefill");
        }
    }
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
    p.validate();
    const auto layout = p.hello_layout();
    Bytes b(layout.bytes);
    put(b, Plan::Field::model, p.model);
    put(b, Plan::Field::cut, p.cut); put(b, Plan::Field::context, p.context);
    put(b, Plan::Field::chunk, p.chunk); put(b, Plan::Field::prefill, p.prefill);
    put(b, Plan::Field::vocab, p.vocab); put(b, Plan::Field::residual, p.residual);
    put(b, Plan::Field::native, p.native);
    if (layout.expert) {
        put(b, Plan::Field::expert_slots, p.expert_slots);
        put(b, Plan::Field::placement, p.placement);
    } else if (layout.layered) {
        put(b, Plan::Field::super, p.super);
    }
    put(b, Plan::Field::window_width, p.window_width());
    put(b, Plan::Field::frame, p.frame);
    put(b, Plan::Field::capability, p.capability());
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
    put<uint16_t>(b, header::version, 1); put(b, header::op, h.op); put(b, header::session, h.session);
    put(b, header::epoch, h.epoch); put(b, header::seq, h.seq); put(b, header::pos, h.pos);
    put(b, header::rows, h.rows); put(b, header::format, s.format); put(b, header::bytes, s.bytes);
    put(b, header::payload_crc, crc32c(data)); put(b, header::crc, crc32c(b));
    return b;
}
inline Header encode(const Plan& p, const Frame& f) { return encode(p, f.label, f.data); }
inline Label decode(const Plan& p, Header b, const Session& session, uint64_t epoch) {
    const auto crc = get<uint32_t>(b, header::crc);
    put(b, header::crc, 0u);
    require(crc32c(b) == crc && std::memcmp(b.data(), "KSTR", 4) == 0 && get<uint16_t>(b, header::version) == 1,
            "bad header CRC, magic or version");
    require(!get<uint32_t>(b, header::flags) && !get<uint32_t>(b, header::reserved),
            "unsupported flags or reserved field");
    Label h{get<Session>(b, header::session), get<uint64_t>(b, header::epoch),
            get<uint64_t>(b, header::seq), get<uint64_t>(b, header::pos),
            get<uint32_t>(b, header::rows), get<Op>(b, header::op)};
    require(h.session == session && h.epoch == epoch, "wrong session or epoch");
    const auto s = shape(p, h);
    require(get<Format>(b, header::format) == s.format && get<uint64_t>(b, header::bytes) == s.bytes &&
            s.bytes <= p.frame && s.bytes <= p.cap, "invalid format or payload length");
    return h;
}
inline void validate(const Plan& p, const Frame& f, uint32_t crc) {
    const auto s = shape(p, f.label);
    require(f.data.size() == s.bytes && crc32c(f.data) == crc, "payload length or CRC");
    const auto op = f.label.op;
    if (op == Op::Hello || op == Op::Ready || op == Op::Status) require(f.data == hello(p), "model or plan mismatch");
    // Verify/Drain/Cancel requests carry [decision u64][keep u32][reserved u32][prefix u64].
    // Ack responses instead carry [position u64][prefix u64], so offset 12 is part of the prefix.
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
