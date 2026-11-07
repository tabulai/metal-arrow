#pragma once
#include "ma_runtime.h"
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace ma::detail {
class Error : public std::runtime_error {
public:
    ma_status status;
    Error(ma_status code, const std::string& message)
        : std::runtime_error(message), status(code) {}
};
struct RawAllocation {
    std::shared_ptr<void> owner;
    void* host = nullptr;
    void* metal = nullptr;
    uint64_t device_id = 0;
    uint64_t capacity = 0;
};
// Called only after checked capacity and budget reservation. Never called for
// CPU storage. A disabled build returns MA_ENOTSUP without driver initialization.
RawAllocation allocate_metal(uint64_t capacity);
// Only for exclusively owned, unpublished Metal storage. Cache checkout calls
// prepare after removing the raw allocation and releasing the cache mutex,
// before any host initialization. Full capacity stays charged throughout.
void prepare_cached_metal(RawAllocation&);
void discard_cached_metal(RawAllocation&);
// Wrap a verified, page-aligned span without transferring ownership of the pages.
RawAllocation wrap_metal_pages(const void* base, uint64_t capacity, std::shared_ptr<void> producer);
}
