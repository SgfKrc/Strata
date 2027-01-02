#pragma once

#include "strata/core/pin_budget.hpp"

#include <string>
#include <vector>

namespace strata::program::parity {

class CheckpointGdnPin {
    void* address_ = nullptr;
    size_t bytes_ = 0;

public:
    CheckpointGdnPin() = default;
    CheckpointGdnPin(const CheckpointGdnPin&) = delete;
    CheckpointGdnPin& operator=(const CheckpointGdnPin&) = delete;
    ~CheckpointGdnPin() {
        if (address_) (void) core::pin_unregister(address_);
    }

    bool prepare(std::vector<uint8_t>& storage, size_t bytes, std::string& err) {
        if (address_) {
            if (storage.data() == address_ && storage.size() == bytes_ && bytes == bytes_) return true;
            err = "pinned checkpoint GDN storage changed";
            return false;
        }
        if (!bytes) {
            err = "cannot pin empty checkpoint GDN";
            return false;
        }
        const auto old_size = storage.size();
        storage.resize(bytes);
        const auto status = core::pin_register(storage.data(), bytes, cudaHostRegisterPortable);
        if (status != cudaSuccess) {
            storage.resize(old_size);
            err = std::string("checkpoint GDN registration failed: ") + cudaGetErrorString(status);
            return false;
        }
        address_ = storage.data();
        bytes_ = bytes;
        return true;
    }

    bool release(std::string& err) {
        if (!address_) return true;
        const auto status = core::pin_unregister(address_);
        if (status != cudaSuccess) {
            err = std::string("checkpoint GDN unregistration failed: ") + cudaGetErrorString(status);
            return false;
        }
        address_ = nullptr;
        bytes_ = 0;
        return true;
    }

    size_t bytes() const { return bytes_; }
};

}
