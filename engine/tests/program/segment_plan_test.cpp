// Segment planning and probe comparisons. No device, model or file I/O.
#include "strata/program/segment.hpp"
#include "../../src/program/segment_parity.hpp"

#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using strata::program::SegmentRange;
using strata::program::plan_ranges;
using strata::program::validate_ranges;
using strata::program::validate_range;
namespace parity = strata::program::parity;

static int failures = 0;
static void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

static void check_pages() {
    strata::core::ConversationKv kv;
    kv.page_size = 4;
    kv.heads = 2;
    kv.head_dim = 1;
    std::vector<uint8_t> live;
    std::string err;
    for (int n : {1, 3, 4, 5, 7, 8, 2047, 2048, 2049}) {
        kv.cells = (n + 3) / 4 * 4;
        kv.k.resize((size_t) kv.cells * 4);
        kv.k.visit(0, kv.k.size(), [](uint8_t* p, size_t size, size_t off) {
            for (size_t i = 0; i < size; ++i) p[i] = (uint8_t) (off + i);
            return true;
        });
        std::vector<uint8_t> expected;
        for (int page = 0; page < kv.cells / 4; ++page)
            for (int head = 0; head < 2; ++head)
                for (int cell = 0; cell < 4 && page * 4 + cell < n; ++cell) {
                    const int offset = page * 16 + head * 8 + cell * 2;
                    expected.push_back((uint8_t) offset);
                    expected.push_back((uint8_t) (offset + 1));
                }
        expect(parity::live_kv(kv.k, kv, n, live, err) && live == expected, "exclude padding separately per head");
    }
    kv.k.pop_back();
    expect(!parity::live_kv(kv.k, kv, 2049, live, err), "truncated KV pool");
    kv.head_dim = INT64_MAX;
    expect(!parity::live_kv(kv.k, kv, 2049, live, err), "overflowing KV pool");
}

static void check_parity() {
    std::string err;
    parity::Result ref(5, 4, 2, true);
    auto& rows = ref.boundary;
    auto zero = [](float* p, size_t bytes) { std::memset(p, 0, bytes); return true; };
    expect(!rows.append(1, 4, zero, err) && !rows.append(0, 3, zero, err), "gap or short first chunk");
    expect(!rows.append(0, 4, [](float*, size_t) { return false; }, err), "failed residual copy");
    for (float bad : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        expect(!rows.append(0, 4, [bad](float* p, size_t) { p[0] = bad; return true; }, err), "non-finite rows");
        ref.logits = {1, bad};
        expect(!ref.predict(err), "non-finite logits");
    }
    expect(rows.append(0, 4, zero, err) && !ref.complete(err), "missing tail");
    expect(!rows.append(0, 4, zero, err) && !rows.append(4, 2, zero, err), "overlap or excess rows");
    expect(rows.append(4, 1, zero, err) && !rows.append(5, 1, zero, err), "4+1 exactly once");
    ref.output = rows;
    ref.state.push_back({3, "K", {1, 2, 3}});
    ref.logits = {0, 2, 2};
    expect(ref.predict(err) && ref.greedy == 1 && parity::compare(ref, ref, err), "equal results and first max tie");
    auto mismatch = [&](auto mutate, const char* where) {
        auto got = ref;
        mutate(got);
        expect(!parity::compare(ref, got, err) && err.find(where) != std::string::npos, where);
    };
    mismatch([](auto& r) { r.output.next--; }, "incomplete residual");
    mismatch([](auto& r) { r.boundary.data[8] = -0.0f; }, "boundary row 4");
    mismatch([](auto& r) { r.output.data[3] = 1; }, "output row 1");
    mismatch([](auto& r) { r.state.clear(); }, "state tensor count");
    mismatch([](auto& r) { r.state[0].layer++; }, "expected layer 3 K");
    mismatch([](auto& r) { r.state[0].bytes[1] ^= 1; }, "layer 3 K byte 1");
    mismatch([](auto& r) { r.logits[0] = 1; }, "logits"); // greedy unchanged
    mismatch([](auto& r) { r.greedy++; }, "greedy ID");
}

static void check_windows() {
    using strata::program::WindowCursor;
    using strata::program::greedy_keep;
    std::string err;
    for (int t = 1; t <= 8; ++t) for (int k = 1; k <= t; ++k) {
        int calls = 0;
        auto ok = [&] { ++calls; return true; };
        WindowCursor c(5);
        std::vector<int32_t> tok(t, 2), pred(t, 2);
        if (k < t) tok[k] = 1;
        expect(greedy_keep(tok, pred) == k, "stop at first rejected draft");
        expect(!c.commit(5, 1, ok, err) && !c.verify(4, t, 8, 13, ok, err) &&
               !c.verify(5, 0, 8, 13, ok, err) && !c.verify(5, 9, 8, 14, ok, err) &&
               !c.verify(5, t, 8, 4 + t, ok, err), "reject before launch");
        expect(c.verify(5, t, 8, 13, ok, err) && c.pending(), "one window pending");
        expect(!c.verify(5, t, 8, 13, ok, err) && !c.commit(4, k, ok, err) &&
               !c.commit(5, 0, ok, err) && !c.commit(5, t + 1, ok, err), "protect pending graph inputs");
        expect(c.commit(5, k, ok, err) && !c.pending() && c.position() == 5 + k &&
               !c.commit(5, k, ok, err) && calls == 2, "advance only once");
    }
    auto ok = [] { return true; };
    auto bad = [] { return false; };
    WindowCursor a(0), b(0);
    expect(!a.verify(0, 1, 1, 1, bad, err) && !a.verify(0, 1, 1, 1, ok, err), "failed verification poisons cursor");
    expect(b.verify(0, 1, 1, 1, ok, err) && !b.commit(0, 1, bad, err) && !b.commit(0, 1, ok, err) &&
           !b.verify(0, 1, 1, 1, ok, err), "failed commit needs recovery");
}

int main() {
    check_windows();
    check_pages();
    check_parity();
    std::string err;
    std::vector<SegmentRange> r;

    // F01 valid cuts: 3, 19, 20, 21 (each covers [0, 40) exactly, two ranges).
    for (int64_t k : {3, 19, 20, 21}) {
        r.clear(); err.clear();
        expect(plan_ranges(40, {k}, r, err), "a valid cut plans");
        expect(r.size() == 2 && r[0].begin == 0 && r[0].end == k && r[1].begin == k && r[1].end == 40,
               "the two ranges cover [0, 40) exactly");
        expect(validate_ranges(40, r, err), "its ranges validate");
        expect(r.size() == 2 && r[0].contains(k - 1) && !r[0].contains(k) && !r[1].contains(k - 1) &&
               r[1].contains(k) && !r[1].contains(40), "each cut has exactly one owner");
    }
    // F01 invalid cuts: 1 (splits the PLE from its head), 40 (not a layer), 0, negative, descending, duplicate.
    for (int64_t k : {0, 1, 40, 41, -1}) {
        r.clear(); err.clear();
        expect(!plan_ranges(40, {k}, r, err), "an invalid cut is refused");
    }
    expect(!plan_ranges(40, {20, 20}, r, err), "equal cuts are refused");
    expect(!plan_ranges(40, {21, 20}, r, err), "descending cuts are refused");
    expect(plan_ranges(40, {10, 20, 35}, r, err), "three valid cuts plan four ranges");
    expect(r.size() == 4 && r[3].end == 40, "four ranges from three cuts");
    r.clear(); err.clear();
    expect(plan_ranges(40, {}, r, err) && r.size() == 1 && r[0].begin == 0 && r[0].end == 40,
           "no cuts is the whole model in one range");

    // Explicit lists: a gap, an overlap, a wrong model and an empty list are all refused.
    err.clear();
    expect(!validate_ranges(40, {{0, 20}, {21, 40}}, err), "a gap is refused");
    expect(!validate_ranges(40, {{0, 20}, {19, 40}}, err), "an overlap is refused");
    expect(!validate_ranges(48, {{0, 20}, {20, 40}}, err), "a plan of another model is refused");
    expect(!validate_ranges(40, {{0, 40}, {40, 40}}, err), "an empty range is refused");
    expect(!validate_ranges(40, {{1, 40}}, err), "a list that starts at 1 is refused");
    expect(!validate_ranges(40, {{0, 1}, {1, 40}}, err), "a split at layer 1 is refused (the head range lacks layer 1)");
    expect(!validate_range(40, 0, 1, err), "a head range [0,1) is refused");
    expect(!validate_range(40, 1, 40, err), "a single range that starts at 1 is refused");
    expect(validate_range(40, 0, 2, err) && validate_range(40, 2, 40, err), "head [0,2) and tail [2,40) pass");
    r.clear();
    expect(!plan_ranges(40, {1, 40}, r, err) && r.empty(), "a failed plan leaves out empty");
    expect(!validate_ranges(40, {}, err), "an empty list is refused");
    expect(validate_ranges(40, {{0, 20}, {20, 40}}, err), "an adjacent covering list is accepted");
    // A cut before the PLE lands in the same place: layer 1 is always in the first range.
    err.clear();
    expect(!plan_ranges(40, {1}, r, err), "cut 1 would put the PLE in a range without its head");

    if (failures != 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("segment_plan_test: all checks passed\n");
    return 0;
}
