#pragma once

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/program/segment_wire.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <nmmintrin.h>
#endif

namespace strata::program::service {

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("sse4.2")))
#endif
inline uint32_t crc32c_sse42(std::span<const uint8_t> bytes, uint32_t seed) {
    uint32_t crc = ~seed;
    while (bytes.size() >= sizeof(uint64_t)) {
        uint64_t word;
        std::memcpy(&word, bytes.data(), sizeof word);
        crc = static_cast<uint32_t>(_mm_crc32_u64(crc, word));
        bytes = bytes.subspan(sizeof word);
    }
    return wire::crc32c(bytes, ~crc);
}
#endif

inline auto snapshot_crc(bool fast) {
#if defined(__x86_64__) || defined(_M_X64)
    if (fast && kernels::cpu::cpu_sse42_ok()) return &crc32c_sse42;
#endif
    return &wire::crc32c;
}

}  // namespace strata::program::service
