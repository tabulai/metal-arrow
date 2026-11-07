#pragma once
#include "ma_runtime.h"
#include <cstddef>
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
// Synchronous host copy into a newly allocated, unpublished shared Metal buffer.
void copy_metal_key_values(uint8_t* destination, const void* source, std::size_t bytes);
// Each span ends at the given byte offset in the packed destination. A null
// source denotes a missing values buffer of an all-null Arrow chunk.
struct SnapshotSpan { const uint8_t* source; size_t end; };
void copy_metal_snapshot_values(uint8_t* destination, const SnapshotSpan* spans, size_t count, bool reused);
// Wrap a verified, page-aligned span without transferring ownership of the pages.
RawAllocation wrap_metal_pages(const void* base, uint64_t capacity, std::shared_ptr<void> producer);
}
