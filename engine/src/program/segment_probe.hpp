// Shared by the two GPU checks. Both must inspect the same live bytes in source-layer order.
#pragma once

#include "segment_parity.hpp"
#include "segment_service.hpp"
#include "strata/program/segment.hpp"
#include <functional>

namespace strata::program::parity {

enum class Path { Whole, Native, External };

bool capture(LayerSegment& seg, const std::vector<int64_t>& ids, Result& out, std::string& err,
             core::ConversationCheckpoint* checkpoint = nullptr);
using RowObserver = std::function<bool(const float*, int64_t, int64_t, std::string&)>;
RowObserver record(Rows& rows);
std::vector<Result> serial_reference(const SegmentOptions& base, int64_t cut, const std::vector<int64_t>& prompt,
                                     int64_t chunk, Result* prefill = nullptr);
void check_windows(const SegmentOptions& base, int64_t cut, const std::vector<int64_t>& prompt);
void loopback(const SegmentOptions& base, int64_t cut, const std::vector<int64_t>& prompt, int64_t chunk,
              const std::string& session, uint16_t port, const std::string& scenario, const service::Options& options);

}  // namespace strata::program::parity
