#pragma once
#include "ma_arrow.h"
#include "ma/detail/backend.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ma::detail {
enum class LayoutKind { Null, Boolean, Fixed, Binary, List, FixedList, Struct };
struct Layout {
    LayoutKind kind = LayoutKind::Null;
    uint64_t byte_width = 0;
    uint32_t offset_width = 0;
    int64_t list_size = 0;
    bool operator==(const Layout&) const = default;
};
struct Schema {
    std::string format;
    std::optional<std::string> name;
    // Exact native-endian C data metadata bytes, including its pair count and
    // length words. Absent and present-with-zero-pairs remain distinguishable.
    std::optional<std::vector<char>> metadata;
    int64_t flags = 0;
    std::vector<std::shared_ptr<const Schema>> children;
    std::shared_ptr<const Schema> dictionary;
    Layout layout;
};

inline constexpr uint64_t schema_max_depth = 64;
inline constexpr uint64_t schema_max_nodes = 65536;
inline constexpr uint64_t schema_max_string_bytes = 1 << 20;
inline constexpr uint64_t schema_max_metadata_bytes = 16 << 20;
inline constexpr uint64_t schema_max_metadata_pairs = 65536;
inline constexpr uint64_t schema_max_total_bytes = 64 << 20;

// The producer owns and keeps every input pointer readable during cloning.
// ArrowSchema contains no memory extents: these bounds constrain work and
// declared lengths; they cannot validate arbitrary foreign pointer mappings.
// Does not consume or release the input schema.
std::shared_ptr<const Schema> clone_schema(const ArrowSchema*);
bool equal_schema(const Schema&, const Schema&);
// Output must be empty (release == nullptr); unchanged on any exception.
// Each successful export owns independent relocatable release state.
void export_schema(std::shared_ptr<const Schema>, ArrowSchema*);
} // namespace ma::detail
