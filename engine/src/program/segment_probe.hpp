// Shared by the two GPU checks. Both must inspect the same live bytes in source-layer order.
#pragma once

#include "segment_parity.hpp"
#include "strata/program/segment.hpp"

namespace strata::program::parity {

enum class Path { Whole, Native, External };

bool capture(LayerSegment& seg, const std::vector<int64_t>& ids, Result& out, std::string& err);
void check_windows(const SegmentOptions& base, int64_t cut, const std::vector<int64_t>& prompt);

}  // namespace strata::program::parity
