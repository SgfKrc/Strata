// tests/program/segment_plan_test.cpp - P1.1 plan arithmetic: cuts and explicit ranges.
#include "strata/program/segment.hpp"

#include <cstdio>
#include <string>
#include <vector>

using strata::program::SegmentRange;
using strata::program::plan_ranges;
using strata::program::validate_ranges;
using strata::program::validate_range;

static int failures = 0;
static void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

int main() {
    std::string err;
    std::vector<SegmentRange> r;

    // F01 valid cuts: 3, 19, 20, 21 (each covers [0, 40) exactly, two ranges).
    for (int64_t k : {3, 19, 20, 21}) {
        r.clear(); err.clear();
        expect(plan_ranges(40, {k}, r, err), "a valid cut plans");
        expect(r.size() == 2 && r[0].begin == 0 && r[0].end == k && r[1].begin == k && r[1].end == 40,
               "the two ranges cover [0, 40) exactly");
        expect(validate_ranges(40, r, err), "its ranges validate");
    }
    // F01 invalid cuts: 1 (splits the PLE from its head), 40 (not a layer), 0, negative, descending, duplicate.
    for (int64_t k : {0, 1, 40, 41, -1}) {
        r.clear(); err.clear();
        expect(!plan_ranges(40, {k}, r, err), "an invalid cut is refused");
    }
    expect(!plan_ranges(40, {20, 20}, r, err), "equal cuts are refused");
    expect(!plan_ranges(40, {21, 20}, r, err), "descending cuts are refused");
    expect(!plan_ranges(40, {10, 20, 35}, r, err) == false, "three valid cuts plan three ranges");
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
