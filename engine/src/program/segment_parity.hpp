// Probe-only checks. The serving path hashes a whole session, including page padding.
// F02 compares live bytes and reports the first mismatch in source-layer coordinates.
#pragma once

#include "strata/core/conversation_cache.hpp"
#include "../core/conversation_checked.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace strata::program::parity {

inline bool fail(std::string& err, const std::string& what) {
    err = what;
    return false;
}

// on_chunk and the cut observation must independently cover the planned rows once.
struct Rows {
    int64_t n, chunk, width, next = 0;
    std::vector<float> data;

    Rows(int64_t count, int64_t cap, int64_t dim)
        : n(count), chunk(cap), width(dim), data((size_t) count * dim) {}

    template<class Copy>
    bool append(int64_t pos, int64_t count, Copy copy, std::string& err) {
        if (pos != next || count <= 0 || count != std::min(chunk, n - next))
            return fail(err, "expected chunk at row " + std::to_string(next) + ", got " +
                        std::to_string(pos) + " + " + std::to_string(count));
        float* dst = data.data() + pos * width;
        if (!copy(dst, (size_t) count * width * sizeof(float))) return fail(err, "residual copy failed");
        for (int64_t i = 0; i < count * width; ++i)
            if (!std::isfinite(dst[i])) return fail(err, "non-finite residual at row " + std::to_string(pos + i / width));
        next += count;
        return true;
    }
};

// conversation_kv_save includes the last whole page. In [page, head, cell, dim]
// layout a short page has a separate unused suffix for EACH head.
// The validated extent of the live bytes: `row` bytes per (head, cell), `full` bytes of
// whole pages, then `tail` valid cells in the last page for each head.
struct LiveKvSpan {
    size_t row = 0, full = 0, tail = 0;
};
inline bool live_kv_geometry(const core::ConversationBuffer& src, const core::ConversationKv& kv, int64_t n,
                             LiveKvSpan& span, std::string& err) {
    if (n <= 0 || kv.page_size <= 0 || kv.cells < n || kv.cells - n >= kv.page_size ||
        kv.cells % kv.page_size || kv.heads <= 0 || kv.head_dim <= 0)
        return fail(err, "invalid FP16 page geometry");
    size_t extent = 0;
    if (!core::conversation_detail::product(extent, {(uint64_t) kv.cells, (uint64_t) kv.heads,
                                                   (uint64_t) kv.head_dim, sizeof(uint16_t)}) || src.size() != extent)
        return fail(err, "wrong FP16 pool extent");
    span.row = (size_t) kv.head_dim * sizeof(uint16_t);
    span.tail = (size_t) (n % kv.page_size);
    span.full = (size_t) (n - span.tail) * (size_t) kv.heads * span.row;
    return true;
}
// Deliver the live bytes in live_kv()'s order without a contiguous copy.
template<class Sink>
inline bool visit_live_kv(const core::ConversationBuffer& src, const core::ConversationKv& kv,
                          const LiveKvSpan& span, Sink&& sink, std::string& err) {
    if (!src.visit(0, span.full, [&](const uint8_t* p, size_t size, size_t) { return sink(p, size); }))
        return fail(err, "missing KV pages");
    for (int64_t h = 0; span.tail && h < kv.heads; ++h)
        if (!src.visit(span.full + (size_t) h * (size_t) kv.page_size * span.row, span.tail * span.row,
                       [&](const uint8_t* p, size_t size, size_t) { return sink(p, size); }))
            return fail(err, "missing KV tail");
    return true;
}
// Streams the same bytes as live_kv() straight to `sink` (the snapshot-views hash path).
template<class Sink>
inline bool live_kv_bytes(const core::ConversationBuffer& src, const core::ConversationKv& kv, int64_t n,
                          Sink&& sink, std::string& err) {
    LiveKvSpan span;
    return live_kv_geometry(src, kv, n, span, err) && visit_live_kv(src, kv, span, sink, err);
}
inline bool live_kv(const core::ConversationBuffer& src, const core::ConversationKv& kv, int64_t n,
                    std::vector<uint8_t>& out, std::string& err) {
    LiveKvSpan span;
    if (!live_kv_geometry(src, kv, n, span, err)) return false;
    out.resize((size_t) n * (size_t) kv.heads * span.row);
    size_t at = 0;
    const bool copied = visit_live_kv(src, kv, span, [&](const uint8_t* p, size_t size) {
        std::memcpy(out.data() + at, p, size);
        at += size;
        return true;
    }, err);
    return copied && at == out.size();
}
struct Tensor {
    int64_t layer;
    std::string name;
    std::vector<uint8_t> bytes;
};

struct Result {
    Rows boundary, output;
    std::vector<Tensor> state;
    std::vector<float> logits;
    int64_t greedy = -1;

    Result(int64_t n, int64_t chunk, int64_t width, bool check)
        : boundary(check ? n : 0, chunk, width), output(n, chunk, width) {}

    bool complete(std::string& err) const {
        if (boundary.next != boundary.n || output.next != output.n) return fail(err, "incomplete residual rows");
        return true;
    }

    bool predict(std::string& err) {
        if (logits.empty()) return fail(err, "missing logits");
        for (float v : logits) if (!std::isfinite(v)) return fail(err, "non-finite logits");
        greedy = std::max_element(logits.begin(), logits.end()) - logits.begin();
        return true;
    }
};

template<class T>
inline bool same(const std::vector<T>& a, const std::vector<T>& b, const std::string& name,
                 std::string& err, int64_t width = 0) {
    if (a.size() != b.size() || a.empty()) return fail(err, name + ": missing or unequal extent");
    const size_t bytes = a.size() * sizeof(T);
    if (std::memcmp(a.data(), b.data(), bytes) == 0) return true;
    auto first = reinterpret_cast<const uint8_t*>(a.data());
    const size_t pos = std::mismatch(first, first + bytes, reinterpret_cast<const uint8_t*>(b.data())).first - first;
    const auto row = width ? " row " + std::to_string(pos / (width * sizeof(T))) : "";
    return fail(err, name + row + " byte " + std::to_string(pos));
}

inline bool compare_state(std::span<const Tensor> ref, std::span<const Tensor> got, std::string& err) {
    if (ref.empty() || got.size() != ref.size()) return fail(err, "state tensor count");
    for (size_t i = 0; i < ref.size(); ++i) {
        const auto& a = ref[i];
        const auto& b = got[i];
        const auto name = "layer " + std::to_string(a.layer) + " " + a.name;
        if (a.layer != b.layer || a.name != b.name) return fail(err, "expected " + name);
        if (!same(a.bytes, b.bytes, name, err)) return false;
    }
    return true;
}

inline bool compare_prediction(const Result& ref, const Result& got, std::string& err) {
    if (!compare_state(ref.state, got.state, err) || !same(ref.logits, got.logits, "logits", err)) return false;
    return (ref.greedy >= 0 && ref.greedy == got.greedy) || fail(err, "greedy ID");
}

inline bool compare(const Result& ref, const Result& got, std::string& err) {
    return ref.complete(err) && got.complete(err) &&
           same(ref.boundary.data, got.boundary.data, "boundary", err, ref.boundary.width) &&
           same(ref.output.data, got.output.data, "output", err, ref.output.width) &&
           compare_prediction(ref, got, err);
}

}  // namespace strata::program::parity
